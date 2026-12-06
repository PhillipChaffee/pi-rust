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

    let report = lifecycle.finished().await;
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
    let report = lifecycle.finished().await;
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
