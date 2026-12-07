//! Tests for the context port, mirroring upstream `test/context.test.ts`.

use super::*;
use crate::test_support::some;
use std::future::poll_fn;
use std::task::Poll;

#[test]
fn provides_distinct_empty_root_contexts() {
    let key: ContextKey<String> = create_context_key("value");

    // The roots are distinct values; the port mints a fresh chain per
    // constructor call, so identity never aliases.
    assert_ne!(
        format!("{}", placeholder_context()),
        format!("{}", background_context())
    );
    assert!(placeholder_context().abort_signal().is_none());
    assert!(placeholder_context().value(&key).is_none());
    assert_eq!(
        format!("{}", background_context()),
        "[Context BACKGROUND_CONTEXT]"
    );
    assert_eq!(
        format!("{}", placeholder_context()),
        "[Context PLACEHOLDER_CONTEXT]"
    );
}

#[test]
fn layers_typed_values_without_modifying_parents() {
    let background = background_context();
    let first_key: ContextKey<String> = create_context_key("first");
    let second_key: ContextKey<f64> = create_context_key("second");
    let first = with_context_value(&first_key, "one".to_string(), &background);
    let second = with_context_value(&second_key, 2.0, &first);
    let replaced = with_context_value(&first_key, "updated".to_string(), &second);

    assert!(background.value(&first_key).is_none());
    assert_eq!(first.value(&first_key), Some(&"one".to_string()));
    assert!(first.value(&second_key).is_none());
    assert_eq!(second.value(&first_key), Some(&"one".to_string()));
    assert_eq!(second.value(&second_key), Some(&2.0));
    assert_eq!(replaced.value(&first_key), Some(&"updated".to_string()));
    assert_eq!(second.value(&first_key), Some(&"one".to_string()));
    assert_eq!(
        format!("{replaced}"),
        "[Context BACKGROUND_CONTEXT].WithValue(first).WithValue(second).WithValue(first)"
    );
}

/// Polls a wait future once, the listener-fixture analogue.
fn poll_wait(wait: &mut WaitAborted) -> Poll<AbortReason> {
    let waker = Waker::noop();
    let mut cx = TaskContext::from_waker(waker);
    std::pin::pin!(wait).poll(&mut cx)
}

#[test]
fn inherits_parent_cancellation_and_isolates_child_cancellation() {
    let parent_controller = AbortController {
        signal: AbortSignal::own(),
    };
    let parent = with_abort_signal(parent_controller.signal().clone(), &background_context());
    let (child, child_cancel) = with_cancel(&parent);
    let (sibling, _sibling_cancel) = with_cancel(&parent);

    // The listener fixture becomes the waiter future itself.
    let mut child_wait = some(child.abort_signal()).wait();
    let mut sibling_wait = some(sibling.abort_signal()).wait();

    child_cancel.abort("child");
    let child_signal = some(child.abort_signal());
    assert!(child_signal.aborted());
    assert_eq!(
        child_signal.reason(),
        Some(AbortReason::Caller("child".to_string()))
    );
    assert!(!some(sibling.abort_signal()).aborted());
    assert!(!some(parent.abort_signal()).aborted());
    // The waiter resolves exactly once, on the first abort.
    assert_eq!(
        poll_wait(&mut child_wait),
        Poll::Ready(AbortReason::Caller("child".to_string()))
    );

    parent_controller.abort("parent");
    assert!(some(sibling.abort_signal()).aborted());
    assert_eq!(
        some(sibling.abort_signal()).reason(),
        Some(AbortReason::Caller("parent".to_string()))
    );
    // The sibling waiter was pending through the child's cancellation and
    // resolves with the parent's reason.
    assert_eq!(
        poll_wait(&mut sibling_wait),
        Poll::Ready(AbortReason::Caller("parent".to_string()))
    );
}

#[test]
fn masks_caller_cancellation_for_mandatory_cleanup() {
    let controller = AbortController {
        signal: AbortSignal::own(),
    };
    let key: ContextKey<String> = create_context_key("value");
    let context = with_context_value(
        &key,
        "preserved".to_string(),
        &with_abort_signal(controller.signal().clone(), &background_context()),
    );
    let cleanup = without_abort_signal(&context);

    controller.abort_without_reason();
    assert!(some(context.abort_signal()).aborted());
    assert!(cleanup.abort_signal().is_none());
    assert_eq!(cleanup.value(&key), Some(&"preserved".to_string()));
}

#[test]
fn stops_waiting_when_the_invocation_is_cancelled() {
    let controller = AbortController {
        signal: AbortSignal::own(),
    };
    let context = with_abort_signal(controller.signal().clone(), &background_context());
    // The work runs on its own shared state; cancellation drops only the
    // waiter, not the underlying work.
    let completed = Arc::new(Mutex::new(None::<String>));
    let work = {
        let completed = Arc::clone(&completed);
        poll_fn(move |_cx| {
            let Some(mut state) = completed.lock().ok() else {
                return Poll::Pending;
            };
            if let Some(value) = state.clone() {
                return Poll::Ready(value);
            }
            *state = Some("completed later".to_string());
            Poll::Pending
        })
    };
    let waiting = await_with_context(work, &context);
    let waker = Waker::noop();
    let mut cx = TaskContext::from_waker(waker);

    controller.abort("cancelled");
    let polled = std::pin::pin!(waiting).poll(&mut cx);
    let reason = match polled {
        Poll::Ready(Err(reason)) => Some(reason),
        _ => None,
    };
    assert_eq!(
        reason,
        Some(AbortReason::Caller("cancelled".to_string())),
        "cancellation resolves the waiter with the reason"
    );
    // The underlying work's own driver ran to completion independently.
    let stored = some(completed.lock().ok()).clone();
    assert_eq!(stored, Some("completed later".to_string()));
    // Without a signal, awaiting is a plain await.
    let settled = await_with_context(
        std::future::ready("completed".to_string()),
        &background_context(),
    );
    let output = match std::pin::pin!(settled).poll(&mut cx) {
        Poll::Ready(value) => Some(value),
        Poll::Pending => None,
    };
    assert_eq!(output, Some(Ok("completed".to_string())));
}

#[test]
fn spells_abort_reasons_keys_and_signal_debug() {
    assert_eq!(AbortReason::Caller("no".to_string()).to_string(), "no");
    assert_eq!(
        AbortReason::Aborted.to_string(),
        "The operation was aborted"
    );
    let key = create_context_key::<f64>("test.description.key");
    assert_eq!(key.description(), "test.description.key");
    let controller = AbortController {
        signal: AbortSignal::own(),
    };
    assert_eq!(
        format!("{:?}", controller.signal()),
        "AbortSignal { aborted: false }"
    );
    controller.abort("x");
    assert_eq!(
        format!("{:?}", controller.signal()),
        "AbortSignal { aborted: true }"
    );
    let first_key = create_context_key::<f64>("depth");
    let context = with_context_value(&first_key, 1.0, &background_context());
    let second_key = create_context_key::<f64>("depth-two");
    let context = with_context_value(&second_key, 2.0, &context);
    assert!(format!("{context:?}").starts_with("[Context"));
}

#[test]
fn aborting_wakes_registered_waiters_exactly_once() {
    let controller = AbortController {
        signal: AbortSignal::own(),
    };
    let signal = controller.signal().clone();
    let mut wait = signal.wait();
    // The first poll registers the waker; a second poll with the same waker
    // does not register a duplicate.
    assert_eq!(poll_wait(&mut wait), Poll::Pending);
    assert_eq!(poll_wait(&mut wait), Poll::Pending);
    // The abort wakes the registered waiter, so the next poll resolves.
    controller.abort("wake");
    assert_eq!(
        poll_wait(&mut wait),
        Poll::Ready(AbortReason::Caller("wake".to_string()))
    );
    // An already-aborted signal ignores later aborts.
    controller.abort_without_reason();
    assert_eq!(
        some(signal.reason()),
        AbortReason::Caller("wake".to_string())
    );
    // A signal that derives from aborted leaves reports the first reason.
    let fan_in = AbortSignal::any(vec![signal, AbortSignal::own()]);
    assert_eq!(
        some(fan_in.reason()),
        AbortReason::Caller("wake".to_string())
    );
}

#[test]
fn a_cancelled_context_resolves_its_waiter_while_the_work_runs_on() {
    let (context, cancel) = with_cancel(&background_context());
    let (wait, controller) = with_cancel(&background_context());
    // The waiter races a never-ready future against the context's signal.
    let work: std::future::Pending<String> = std::future::pending();
    let waiting = await_with_context(work, &context);
    let waker = Waker::noop();
    let mut cx = TaskContext::from_waker(waker);
    let mut waiting = std::pin::pin!(waiting);
    // First poll arms the wait; the abort resolves the waiter with the
    // reason, and a second poll before completion stays pending on the
    // already-settled wait.
    assert!(matches!(waiting.as_mut().poll(&mut cx), Poll::Pending));
    cancel.abort("cancelled");
    assert!(matches!(
        waiting.as_mut().poll(&mut cx),
        Poll::Ready(Err(_))
    ));
    let _ = (wait, controller);
}

#[test]
fn fan_in_signals_register_wakers_on_their_leaves_and_ignore_direct_aborts() {
    let first = AbortController {
        signal: AbortSignal::own(),
    };
    let second = AbortController {
        signal: AbortSignal::own(),
    };
    let fan_in = AbortSignal::any(vec![first.signal().clone(), second.signal().clone()]);
    let fan_controller = AbortController {
        signal: fan_in.clone(),
    };
    // Aborting the fan-in signal itself does nothing: only leaves abort.
    fan_controller.abort("direct");
    assert!(!fan_in.aborted());
    assert_eq!(fan_in.reason(), None);
    // A waiter on the fan-in registers with every leaf; aborting one leaf
    // wakes the waiter with the leaf's reason.
    let mut wait = fan_in.wait();
    assert_eq!(poll_wait(&mut wait), Poll::Pending);
    second.abort_without_reason();
    assert_eq!(poll_wait(&mut wait), Poll::Ready(AbortReason::Aborted));
}

struct CountingWaker(std::sync::atomic::AtomicUsize);

impl CountingWaker {
    const fn new() -> Self {
        Self(std::sync::atomic::AtomicUsize::new(0))
    }

    fn count(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl std::task::Wake for CountingWaker {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

fn abort_between_check_and_register(
    signal: &AbortSignal,
    controller: AbortController,
    reason: &'static str,
) -> (Poll<AbortReason>, Arc<CountingWaker>) {
    let start = Arc::new(std::sync::Barrier::new(2));
    let done = Arc::new(std::sync::Barrier::new(2));
    let thread = std::thread::spawn({
        let start = Arc::clone(&start);
        let done = Arc::clone(&done);
        move || {
            start.wait();
            controller.abort(reason);
            done.wait();
        }
    });
    let tracker = Arc::new(CountingWaker::new());
    let waker = Waker::from(Arc::clone(&tracker));
    let cx = TaskContext::from_waker(&waker);
    let mut wait = signal.wait();
    let polled = wait.poll_with(&cx, || {
        start.wait();
        done.wait();
    });
    drop(waker);
    assert!(thread.join().is_ok());
    (polled, tracker)
}

#[test]
fn wait_aborted_resolves_when_cross_thread_abort_races_check_and_register() {
    let owned = AbortController::new();
    let (polled, tracker) =
        abort_between_check_and_register(owned.signal(), owned.clone(), "cross-thread");
    assert_eq!(
        polled,
        Poll::Ready(AbortReason::Caller("cross-thread".into()))
    );
    assert_eq!(Arc::strong_count(&tracker), 1);

    let first = AbortController::new();
    let second = AbortController::new();
    let fan_in = AbortSignal::any(vec![first.signal().clone(), second.signal().clone()]);
    let (fan_polled, fan_tracker) =
        abort_between_check_and_register(&fan_in, second, "fan-in-race");
    assert_eq!(
        fan_polled,
        Poll::Ready(AbortReason::Caller("fan-in-race".into()))
    );
    assert_eq!(
        Arc::strong_count(&fan_tracker),
        1,
        "fan-in unregisters sibling leaves when another leaf wins the race"
    );
    first.abort("later");
    assert_eq!(fan_tracker.count(), 0);
}

#[test]
fn wait_aborted_replaces_moved_waker_and_unregisters_on_drop() {
    let owned = AbortController::new();
    let mut wait = owned.signal().wait();
    let first_tracker = Arc::new(CountingWaker::new());
    let first_waker = Waker::from(Arc::clone(&first_tracker));
    let mut first_cx = TaskContext::from_waker(&first_waker);
    assert_eq!(std::pin::pin!(&mut wait).poll(&mut first_cx), Poll::Pending);
    drop(first_waker);
    assert_eq!(Arc::strong_count(&first_tracker), 2);

    let second_tracker = Arc::new(CountingWaker::new());
    let second_waker = Waker::from(Arc::clone(&second_tracker));
    let mut second_cx = TaskContext::from_waker(&second_waker);
    assert_eq!(
        std::pin::pin!(&mut wait).poll(&mut second_cx),
        Poll::Pending
    );
    assert_eq!(
        Arc::strong_count(&first_tracker),
        1,
        "repoll with a distinct waker releases the previous waker"
    );
    assert_eq!(
        std::pin::pin!(&mut wait).poll(&mut second_cx),
        Poll::Pending
    );
    drop(second_waker);
    assert_eq!(Arc::strong_count(&second_tracker), 2);

    owned.abort("moved");
    assert_eq!(first_tracker.count(), 0);
    assert_eq!(second_tracker.count(), 1);
    assert_eq!(Arc::strong_count(&second_tracker), 1);
    assert_eq!(
        poll_wait(&mut wait),
        Poll::Ready(AbortReason::Caller("moved".into()))
    );

    let left = AbortController::new();
    let right = AbortController::new();
    let fan_in = AbortSignal::any(vec![left.signal().clone(), right.signal().clone()]);
    let dropped_tracker = Arc::new(CountingWaker::new());
    {
        let mut pending = fan_in.wait();
        let waker = Waker::from(Arc::clone(&dropped_tracker));
        let mut cx = TaskContext::from_waker(&waker);
        assert_eq!(std::pin::pin!(&mut pending).poll(&mut cx), Poll::Pending);
        drop(waker);
        assert_eq!(Arc::strong_count(&dropped_tracker), 3);
    }
    assert_eq!(
        Arc::strong_count(&dropped_tracker),
        1,
        "dropping WaitAborted releases every leaf registration"
    );
    left.abort("after-drop");
    right.abort("after-drop");
    assert_eq!(dropped_tracker.count(), 0);
}

struct DropProbeWaker {
    signal: AbortSignal,
    dropped: Arc<std::sync::atomic::AtomicBool>,
    wakes: Arc<std::sync::atomic::AtomicUsize>,
}

impl std::task::Wake for DropProbeWaker {
    fn wake(self: Arc<Self>) {
        self.wakes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for DropProbeWaker {
    fn drop(&mut self) {
        assert_signal_mutex_unlocked(&self.signal);
        self.dropped
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

fn assert_signal_mutex_unlocked(signal: &AbortSignal) {
    let SignalInner::Own(state) = &*signal.0 else {
        unreachable!("probe expects an owning abort signal");
    };
    assert!(
        state.try_lock().is_ok(),
        "waker clone and drop must run outside the signal mutex"
    );
    assert!(!signal.aborted());
}

#[test]
fn register_waker_clones_and_drops_outside_signal_mutex() {
    let controller = AbortController::new();
    let signal = controller.signal().clone();
    let clone_probes = std::sync::atomic::AtomicUsize::new(0);
    let first_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let first_wake_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let first_waker = Waker::from(Arc::new(DropProbeWaker {
        signal: signal.clone(),
        dropped: Arc::clone(&first_dropped),
        wakes: Arc::clone(&first_wake_count),
    }));

    signal.register_waker_with(42, &first_waker, &|waker| {
        assert_signal_mutex_unlocked(&signal);
        clone_probes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        waker.clone()
    });
    drop(first_waker);
    assert_eq!(clone_probes.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(!first_dropped.load(std::sync::atomic::Ordering::SeqCst));

    let second_tracker = Arc::new(CountingWaker::new());
    let second_waker = Waker::from(Arc::clone(&second_tracker));
    signal.register_waker_with(42, &second_waker, &|waker| {
        assert_signal_mutex_unlocked(&signal);
        clone_probes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        waker.clone()
    });
    drop(second_waker);
    assert_eq!(clone_probes.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert!(
        first_dropped.load(std::sync::atomic::Ordering::SeqCst),
        "replacing a waker drops the previous one outside the signal mutex"
    );

    controller.abort("replaced");
    assert_eq!(
        first_wake_count.load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    assert_eq!(second_tracker.count(), 1);
}

#[test]
fn await_with_context_unregisters_wait_immediately_on_success() {
    let (context, cancel) = with_cancel(&background_context());
    let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let work = {
        let ready = Arc::clone(&ready);
        poll_fn(move |_cx| {
            if ready.load(std::sync::atomic::Ordering::SeqCst) {
                Poll::Ready("done")
            } else {
                Poll::Pending
            }
        })
    };
    let mut waiting = await_with_context(work, &context);
    let tracker = Arc::new(CountingWaker::new());
    let first_waker = Waker::from(Arc::clone(&tracker));
    let mut first_cx = TaskContext::from_waker(&first_waker);
    assert_eq!(Pin::new(&mut waiting).poll(&mut first_cx), Poll::Pending);
    drop(first_waker);
    assert_eq!(Arc::strong_count(&tracker), 2);

    ready.store(true, std::sync::atomic::Ordering::SeqCst);
    let second_waker = Waker::from(Arc::clone(&tracker));
    let mut second_cx = TaskContext::from_waker(&second_waker);
    assert_eq!(
        Pin::new(&mut waiting).poll(&mut second_cx),
        Poll::Ready(Ok("done"))
    );
    drop(second_waker);
    assert_eq!(
        Arc::strong_count(&tracker),
        1,
        "terminal success unregisters its cancellation wait before the future drops"
    );

    cancel.abort("after-completion");
    assert_eq!(tracker.count(), 0);
    drop(waiting);
}
