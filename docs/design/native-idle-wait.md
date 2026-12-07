# Native idle-wait dispatch

## Problem

Native commands need the same idle observation as inline commands.
This bounded part of [native lifecycle parity](https://github.com/PhillipChaffee/pi-rust/issues/225)
does not change replacement ownership or activate protocol v2.

## Usage

A child sends `LifecycleAction::WaitForIdle` inside its admitted command scope.
The host returns the correlated `LifecycleValue::Unit` after the originating
session becomes idle.
An ordinary event scope receives `command_context_required`.

The host uses the existing command interface:

```rust,ignore
command.wait_for_idle().await
```

An already-idle session completes immediately.
A busy session keeps the request pending while the transport handles other
requests, including context queries from the same child.
Cancelling the command drops the observation without cancelling an independent
model turn.

## Shape

The existing `LifecycleAction` and `ScopeCapability` enums describe the request
and its authority.
`NativeApplication::begin` adapts the admitted command action into a typed
lifecycle completion.
The command context validates activity before invoking its bound idle action.

The bound action observes the originating session through its existing weak
reference.
No new public interface, owner command, task, or cancellation registry is needed.
The observation stays inside the transport's abortable application job.
Waiting neither checks out the session manager nor advances the generation.

## Synthesis decision

Two independent source reviews compared direct command dispatch with a new
mutation-owner request.
Both selected direct dispatch.
The comparison uses source-level criteria rather than runtime results.

| Criterion | Direct command dispatch | Mutation-owner request |
| --- | --- | --- |
| Inline semantics | Reuses the existing action | Must carry the originating session explicitly |
| Command authority | Uses the admitted capability | Requires another origin check in the queue |
| Cancellation ownership | Uses the existing abortable job | Needs cancellation of queued owner work |
| Generation stability | Performs no publication | Must bypass replacement settlement |
| Interface size | Adds no interface | Adds an owner command and reply path |

No graft was needed because both candidates converged.
A cross-family judge was not run because model overrides are unavailable under
this session's tool instructions.

## Tradeoffs and rejected alternative

Idle observation does not reserve mutation ownership.
The native adapter preserves the existing command action's originating-session
semantics rather than adding stronger ordering or a second stale check.

A mutation-owner request would queue an observation behind operations that can
await callbacks.
That queue introduces an avoidable dependency cycle.
A concurrent owner-side waiter collection would duplicate the session's
watch-based observer and its cancellation ownership.

## Verification boundary

Acceptance tests use a receipt-verified executable child and real slash-command
dispatch.
Provider and child-request barriers establish a pending wait without relying on
elapsed time.
The cases cover idle completion, busy-to-idle completion, context queries while
pending, ordinary-scope denial, and cancellation with child reaping.

Runtime tests run only in CI.
This design does not establish full lifecycle parity, continuation support,
interactive ownership, or a functioning child SDK.
