#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "Fixture failures must fail the test"
)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use super::{RuntimeLifecycle, RuntimeNoticeState, RuntimeStopReason};
use crate::session_manager::ManagerAccessError;

mod controller;

#[test]
fn cleanup_rejects_failed_or_incomplete_child_waits() {
    let failed = super::CleanupReport {
        reap_failed: 1,
        ..super::CleanupReport::default()
    };
    assert_eq!(
        failed.ensure_reaped().expect_err("failed wait"),
        "Native host cleanup failed: 1 child waits failed, 0 children still reaping"
    );
    let incomplete = super::CleanupReport {
        reaping_incomplete: 1,
        ..super::CleanupReport::default()
    };
    assert_eq!(
        incomplete.ensure_reaped().expect_err("incomplete wait"),
        "Native host cleanup failed: 0 child waits failed, 1 children still reaping"
    );
    super::CleanupReport {
        cancelled: 2,
        reaped: 3,
        ..super::CleanupReport::default()
    }
    .ensure_reaped()
    .expect("completed cleanup");
}

#[test]
fn synchronous_construction_does_not_require_an_executor() {
    let lifecycle = RuntimeLifecycle::new();
    assert!(lifecycle.ensure_started().is_err());
    assert!(!lifecycle.is_stopping());
    assert!(lifecycle.cleanup_report().is_none());
}

#[test]
fn stopped_runtime_rejects_readiness_publication() {
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.begin_forced(RuntimeStopReason::ManagerOwnershipInterrupted);
    let mut published = false;
    assert!(!lifecycle.publish_if_running(|| published = true));
    assert!(!published);
    assert!(lifecycle.ensure_started().is_err());
}

#[tokio::test]
async fn stopping_is_sticky_for_late_subscribers_and_cleanup_waiters() {
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.ensure_started().expect("coordinator starts");
    lifecycle.ensure_started().expect("startup is idempotent");
    lifecycle
        .terminal()
        .report("read", ManagerAccessError::CheckedOut);
    assert_eq!(
        lifecycle.last_manager_access_failure(),
        Some(("read", ManagerAccessError::CheckedOut))
    );
    assert!(!lifecycle.is_stopping());

    lifecycle
        .terminal()
        .report("setup", ManagerAccessError::OwnershipInterrupted);
    lifecycle.begin_forced(RuntimeStopReason::Requested);
    lifecycle
        .terminal()
        .report("later read", ManagerAccessError::CheckedOut);
    assert!(matches!(
        *lifecycle.terminal().subscribe().borrow(),
        RuntimeNoticeState::Stopping(RuntimeStopReason::ManagerOwnershipInterrupted)
    ));

    let super::CleanupCompletion::Completed(report) = lifecycle.finished().await else {
        panic!("cleanup interrupted");
    };
    assert_eq!(report.cancelled, 0);
    assert_eq!(report.reaped, 0);
    assert!(lifecycle.cleanup_report().is_some());
}

#[tokio::test]
async fn forced_cleanup_cancels_live_dialogs_but_not_expired_registrations() {
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.ensure_started().expect("coordinator starts");
    let calls = Arc::new(AtomicUsize::new(0));
    let cancelled = calls.clone();
    let _live = lifecycle.register_dialogs(Arc::new(move || {
        cancelled.fetch_add(1, Ordering::SeqCst);
    }));
    let expired = lifecycle.register_dialogs(Arc::new(|| panic!("expired dialog registration")));
    drop(expired);

    lifecycle.begin_forced(RuntimeStopReason::Requested);
    let super::CleanupCompletion::Completed(report) = lifecycle.finished().await else {
        panic!("cleanup interrupted");
    };
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(report.cancelled, 1);
}

#[tokio::test]
async fn last_lifecycle_owner_drop_signals_the_existing_coordinator() {
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.ensure_started().expect("coordinator starts");
    let cancelled = Arc::new(tokio::sync::Notify::new());
    let notify = cancelled.clone();
    let _registration = lifecycle.register_dialogs(Arc::new(move || notify.notify_one()));
    drop(lifecycle);
    cancelled.notified().await;
}

#[tokio::test]
async fn concurrent_last_lifecycle_owners_signal_the_existing_coordinator() {
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.ensure_started().expect("coordinator starts");
    let other = lifecycle.clone();
    let cancelled = Arc::new(tokio::sync::Notify::new());
    let notify = cancelled.clone();
    let _registration = lifecycle.register_dialogs(Arc::new(move || notify.notify_one()));
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let first_barrier = barrier.clone();
    let first = std::thread::spawn(move || {
        first_barrier.wait();
        drop(lifecycle);
    });
    let second = std::thread::spawn(move || {
        barrier.wait();
        drop(other);
    });
    first.join().expect("first owner drops");
    second.join().expect("second owner drops");
    cancelled.notified().await;
}

#[tokio::test]
async fn completion_retains_actual_report_for_multiple_and_late_observers() {
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.ensure_started().expect("coordinator starts");
    let cancelled = Arc::new(AtomicUsize::new(0));
    let calls = cancelled.clone();
    let _registration = lifecycle.register_dialogs(Arc::new(move || {
        calls.fetch_add(1, Ordering::SeqCst);
    }));
    let first = lifecycle.finished();
    let second = lifecycle.finished();
    tokio::pin!(first, second);
    assert!(futures_util::poll!(&mut first).is_pending());
    assert!(futures_util::poll!(&mut second).is_pending());
    lifecycle.begin_forced(RuntimeStopReason::Requested);
    let (first, second) = tokio::join!(first, second);
    for completion in [first, second, lifecycle.finished().await] {
        completion.ensure_reaped().expect("cleanup succeeded");
        let super::CleanupCompletion::Completed(report) = completion else {
            panic!("expected actual report");
        };
        assert_eq!(report.cancelled, cancelled.load(Ordering::SeqCst));
        assert_eq!(report.cancelled, 1);
        assert_eq!(report.reaped, 0);
        assert_eq!(report.reap_failed, 0);
        assert_eq!(report.reaping_incomplete, 0);
    }
    assert_eq!(
        lifecycle
            .cleanup_report()
            .expect("retained report")
            .cancelled,
        1
    );
}

#[tokio::test]
async fn cancelled_observer_does_not_consume_completion() {
    let cell = Arc::new(super::CleanupCompletionCell::default());
    let publisher = super::CleanupPublisher::new(cell.clone());
    {
        let cancelled = cell.wait();
        tokio::pin!(cancelled);
        assert!(futures_util::poll!(cancelled).is_pending());
    }
    drop(publisher);
    for completion in [cell.wait().await, cell.wait().await] {
        assert!(matches!(
            completion,
            super::CleanupCompletion::CoordinatorInterrupted
        ));
        assert!(
            completion
                .ensure_reaped()
                .expect_err("not reaping proof")
                .contains("unconfirmed")
        );
    }
}

#[tokio::test]
async fn producer_loss_before_first_poll_is_observable_without_a_report() {
    let lifecycle = RuntimeLifecycle::new();
    let publisher = super::CleanupPublisher::new(lifecycle.inner.finished.clone());
    let unpolled = async move {
        let _publisher = publisher;
        std::future::pending::<()>().await;
    };
    drop(unpolled);
    assert!(matches!(
        lifecycle.finished().await,
        super::CleanupCompletion::CoordinatorInterrupted
    ));
    assert!(lifecycle.cleanup_report().is_none());
}

#[tokio::test]
async fn producer_loss_during_cleanup_wakes_registered_observers() {
    let lifecycle = RuntimeLifecycle::new();
    let publisher = super::CleanupPublisher::new(lifecycle.inner.finished.clone());
    let mut producer = Box::pin(async move {
        let _publisher = publisher;
        std::future::pending::<()>().await;
    });
    assert!(futures_util::poll!(&mut producer).is_pending());
    let observer = lifecycle.finished();
    tokio::pin!(observer);
    assert!(futures_util::poll!(&mut observer).is_pending());
    drop(producer);
    assert!(observer.await.ensure_reaped().is_err());
    assert!(lifecycle.cleanup_report().is_none());
}

#[tokio::test]
async fn coordinator_panic_reports_interruption_not_success() {
    let lifecycle = RuntimeLifecycle::new();
    lifecycle.ensure_started().expect("coordinator starts");
    let _registration = lifecycle.register_dialogs(Arc::new(|| panic!("cleanup callback failed")));
    lifecycle.begin_forced(RuntimeStopReason::Requested);
    assert!(matches!(
        lifecycle.finished().await,
        super::CleanupCompletion::CoordinatorInterrupted
    ));
    assert!(lifecycle.cleanup_report().is_none());
}

#[tokio::test]
async fn notification_between_creation_and_poll_is_retained() {
    let cell = super::CleanupCompletionCell::default();
    let notified = cell.changed.notified();
    cell.publish(super::CleanupCompletion::CoordinatorInterrupted);
    notified.await;
    assert!(cell.wait().await.ensure_reaped().is_err());
}

#[tokio::test]
async fn completed_cleanup_failures_are_retained_and_rejected() {
    for report in [
        super::CleanupReport {
            reap_failed: 1,
            ..Default::default()
        },
        super::CleanupReport {
            reaping_incomplete: 1,
            ..Default::default()
        },
    ] {
        let lifecycle = RuntimeLifecycle::new();
        super::CleanupPublisher::new(lifecycle.inner.finished.clone()).complete(report.clone());
        assert!(lifecycle.finished().await.ensure_reaped().is_err());
        let retained = lifecycle.cleanup_report().expect("actual failure report");
        assert_eq!(retained.reap_failed, report.reap_failed);
        assert_eq!(retained.reaping_incomplete, report.reaping_incomplete);
    }
}

#[tokio::test]
async fn runtime_lifecycle_debug_post_stop_registration_and_cleared_access_failure() {
    let lifecycle = RuntimeLifecycle::new();
    assert!(format!("{lifecycle:?}").contains("RuntimeLifecycle"));
    lifecycle.ensure_started().expect("start coordinator");
    lifecycle
        .terminal()
        .report("before_stop", ManagerAccessError::CheckedOut);
    assert_eq!(
        lifecycle.last_manager_access_failure(),
        Some(("before_stop", ManagerAccessError::CheckedOut))
    );

    lifecycle.begin_forced(RuntimeStopReason::Requested);
    assert_eq!(lifecycle.last_manager_access_failure(), None);
    let _ = lifecycle.finished().await;

    // Registering a dialog after stop immediately spawns its cleanup on the current runtime.
    let notified = Arc::new(tokio::sync::Notify::new());
    let wake = Arc::clone(&notified);
    let _late = lifecycle.register_dialogs(Arc::new(move || wake.notify_one()));
    tokio::time::timeout(std::time::Duration::from_secs(5), notified.notified())
        .await
        .expect("late registration cleanup runs immediately");
}
