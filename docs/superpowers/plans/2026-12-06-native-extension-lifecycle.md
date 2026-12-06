# Native extension lifecycle first-unit implementation plan

> **Status: blocked design investigation. No implementation before human plan review.** Tests run only in CI.

**Goal:** Specify a coherent first runtime integration unit with real exclusive setup-manager transfer, without activating production v2.

**Architecture proposal:** A checked manager cell and consuming lease, a real inactive `NativeApplication` setup path, and manager-independent terminal cleanup must land together. The application admission and cleanup contracts below still need source-grounded signatures.

**Tech stack:** Rust, Tokio, the existing CBOR framing, and GitHub Actions.

**Spec:** [The proposed integration design](../../design/native-extension-lifecycle.md), [issue 225](https://github.com/PhillipChaffee/pi-rust/issues/225), [the accepted lifecycle decision](https://github.com/PhillipChaffee/pi-rust/issues/221#issuecomment-7447394650), and [ADR 0010](../../adr/0010-extension-host-wire-protocol.md).

## Scope and checkpoint

This is not an executable implementation plan yet. The ownership-only prerequisite has no non-test checkout/adoption consumer; tests alone do not make those primitives live or justify new dead-code allowances.
The acceptance matrix below is the parent ticket's roadmap, not first-unit scope or test proof.

The bounded next task is the design investigation at the end of this document.
Review its resulting API inventory, application boundary, and cleanup ownership before implementation.

Later SDK and interactive units also need concrete contracts.

## Global constraints

- The upstream pin is `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.
- Support `waitForIdle`, `newSession`, `fork`, `navigateTree`, `switchSession`, and `reload`.
- Preserve cancellation results separately from runtime and callback errors.
- Install the replacement before setup. Keep the replacement and partial setup mutations on ordinary setup failure.
- Rebuild messages only after successful setup. Rebind and emit `session_start` before `withSession`.
- Run continuations outside the lifecycle mutation owner so nested replacement and awaited messages can finish.
- Transfer the concrete manager without cloning, replay, rollback, constructor calls, filesystem reads, or implicit flush at the transfer boundary.
- Preserve immediate child filesystem effects. Interrupted ownership cannot recover unreported child memory.
- Grant lifecycle authority only to commands and explicit command continuations.
- Preserve immutable captured contexts. A replacement does not refresh an old context.
- Retain the original child only for its admitted command and explicit callback chain.
- Keep exact-version handshake and every-spawn receipt and artifact-hash validation.
- Keep production v1 until the complete v2 path and its acceptance coverage exist.
- Do not introduce arbitrary callback-duration deadlines.
- Do not run local test suites. Local verification stops at `cargo check`, `cargo fmt --all -- --check`, and `cargo clippy --workspace --all-targets`.
- Merge requires the `test`, `doc-comments`, and `hygiene` checks and one approving review. Close issue 225 only after merge.

## Review focus

Each condition below needs a behavioral test in the unit that owns it.

- Setup fails after both an in-memory mutation and a persisted write. The replacement and both observable effects remain.
- A callback is interrupted after ownership leaves the host. The host reports interrupted ownership instead of inventing recovered state.
- A continuation sends a message, replaces again, and uses a captured earlier context. The message targets the correct replacement and the earlier context rejects access.
- Self-reload invalidates ordinary registrations while callbacks and lifecycle events still need the original child. Only the admitted request chain remains usable.
- EOF, TERM, or HUP arrives while a callback or UI dialog is pending. Shutdown remains bounded and the child is reaped.

## Grounded integration boundaries

The production command proxy currently discards the real command context. The v2 transport is prepared but has no production application or child serve loop.

| Existing file | Constraint for implementation |
| --- | --- |
| `crates/coding-agent/src/extensions/host/session/dispatch/binding.rs` | Preserve the command context supplied by actual slash-command dispatch. |
| `crates/coding-agent/src/extensions/host/v2/transport.rs` | Drive application futures concurrently with wire reads and writes. Publish applied generations only after runtime mutation. |
| `crates/coding-agent/src/extensions/host/v2/scope.rs` | Keep the existing authority, callback ownership, expiry, and allocation rules. |
| `crates/coding-agent/src/session_manager/setup.rs` | Replace snapshot-style proposals with an exclusive ownership mechanism that works across an awaited child callback. |
| `crates/coding-agent/src/core/agent_session_runtime.rs` | Preserve install, setup, message rebuild, rebind, and continuation ordering. |
| `crates/coding-agent/src/modes/session_commands.rs` | Preserve the mutation-owner and continuation split and dequeue-time stale checks. |
| `crates/coding-agent/src/extensions/host/spawn.rs` | Integrate retiring children without awaiting the initiating command from its own invalidation path. |
| `crates/coding-agent/src/modes/interactive/interactive_mode/init.rs` | Supply the missing inline lifecycle bindings rather than assuming the print and RPC owner covers the TUI. |

## Verification strategy

Use actual executable loading and native slash-command dispatch for the acceptance tests. A scripted peer connected to a fake application proves transport behavior only.

| Evidence | Required assertions |
| --- | --- |
| Six actions | Idle wait, new session, both fork positions, navigation options, switch, and reload use the real command context. |
| Setup | Reads, immediate IDs, messages, tree, header, and persisted state match inline behavior. |
| Continuation | `session_start` precedes the callback. Both message methods await delivery. Nested replacement and reload finish without deadlock. |
| Failure matrix | Cancellation differs from errors before replacement, during setup, after rebinding, and during continuation. Record the remaining session and persistence effects. |
| Authority | Events and tools cannot call lifecycle actions. Stale contexts and expired callback handles cannot acquire new authority. |
| Retirement | Self-replacement and self-reload remove ordinary registrations without terminating the admitted continuation. |
| Interruption | EOF, TERM, and HUP terminate pending callbacks and dialogs without orphan children. |
| Migration | Old wire versions and mismatched or modified receipts fail explicitly. Rebuilt and reinstalled v2 children succeed. |

Reuse the inline behavioral oracle in `crates/coding-agent/tests/non_interactive_lifecycle.rs`.
Reuse its `native_extension_runtime_factory` and the process helpers in `crates/coding-agent/tests/common/native_rpc_ui.rs`.
The final native tests must exercise the working child SDK as well as hostile wire peers.

### Acceptance test contracts

Create `crates/coding-agent/tests/native_lifecycle.rs` for runtime parity. Keep shared executable and runtime fixtures in `crates/coding-agent/tests/common/native_lifecycle.rs`.

| Proposed test | Observable assertion |
| --- | --- |
| `native_command_exercises_all_six_actions` | The inline exercise log remains `idle:ok`, `reload:stale-checked`, `setup-name:setup-persisted`, `navigate:ok`, `fork:ok`, `switch:switched-target`, `replace:done`. |
| `native_setup_matches_inline_manager_and_persisted_state` | Compare message content, header fields, tree structure, labels, immediate generated-ID references, and persisted entries. Treat independent session IDs and timestamps as identities, not fixed literals. |
| `native_setup_error_preserves_replacement_and_partial_effects` | The callback error is not cancellation. The new session remains current, partial manager mutations and filesystem writes remain, and neither success rebind nor continuation runs. |
| `native_continuation_runs_after_session_start_and_awaits_messages` | The start event precedes continuation. Both send methods complete before their following assertions inspect replacement messages. |
| `native_continuation_can_replace_again_and_reload` | Nested actions settle. Captured command and earlier replacement contexts reject access after their generation becomes stale. |
| `native_fork_positions_and_navigation_options_match_inline` | Both fork positions and omitted versus explicit navigation options produce the same outcome and state as the inline oracle. Navigation does not advance the replacement generation. |
| `native_cancellation_and_failure_states_match_inline` | Compare cancellation and failures before replacement, during setup, after rebind, and during continuation. Compare the remaining session and persistence effects at each boundary. |
| `native_ordinary_dispatch_cannot_acquire_command_authority` | Event and tool lifecycle requests report `command_context_required`, including while another command is pending. |
| `native_lifecycle_events_settle_during_the_initiating_command` | Before-switch, shutdown, and start handlers settle while the requesting command waits. Correlated event traffic does not grant command authority. |
| `native_expired_callback_and_captured_context_are_rejected` | A one-shot callback cannot run twice. An immutable old access scope cannot acquire the latest generation. |
| `native_self_replacement_retires_only_ordinary_admission` | Old ordinary declarations stop receiving dispatch. The admitted callback chain completes before its child is reaped. |
| `native_pending_callback_and_dialog_shutdown_is_bounded` | EOF, TERM, and HUP end pending work without a deadlock. Recorded child PIDs are reaped. |
| `native_v2_migration_preserves_every_spawn_receipt_checks` | Wrong wire and receipt versions, changed files, missing files, and additional files fail. Matching rebuilt artifacts succeed. |

Use both print and RPC entry paths for command and shutdown coverage. Add interactive coverage to the unit that supplies its missing lifecycle bindings.

## Required first-unit shape

This shape is not approved for implementation.

Ownership migration alone is not a mergeable unit. Couple it to a non-`cfg(test)` `NativeApplication` setup adapter under the existing inactive `extensions/host/v2/transport` boundary. Its real new-session path must invoke checkout, send the concrete manager, restore/adopt the completion, and propagate interruption to the existing runtime owner.

An explicit v2 test seam may select this inactive binding for a scripted real child and actual slash-command dispatch.
This is a real runtime adapter, not a fake application's callback echo, but it is **not production-active** and does not prove the SDK or parent acceptance matrix.

Production selection and receipts remain v1.
Do not add dummy setup traffic, unused future-action variants, or broad new dead-code suppressions.

The existing inactive transport allowance is not evidence that an ownership-only unit is live.

### Ownership and visibility contract

Proposed `session_manager/ownership.rs` signatures:

```rust,ignore
pub enum ManagerAccessError { CheckedOut, OwnershipInterrupted }
pub(crate) struct SessionManagerCell { /* private state */ }
pub(crate) struct SessionManagerLease { /* unique identity, settlement */ }
impl SessionManagerCell {
    pub(crate) fn new(manager: SessionManager) -> Self;
    pub(crate) fn with<R>(&self, read: impl FnOnce(&SessionManager) -> R)
        -> Result<R, ManagerAccessError>;
    pub(crate) fn with_mut<R>(&self, update: impl FnOnce(&mut SessionManager) -> R)
        -> Result<R, ManagerAccessError>;
    pub(crate) fn checkout(self: &Arc<Self>)
        -> Result<(SessionManagerLease, SessionManager), ManagerAccessError>;
}
impl SessionManagerLease {
    pub(crate) fn adopt(self, manager: SessionManager) -> Result<(), ManagerAccessError>;
}
```

In `session_manager/mod.rs`, register private `mod ownership;`, publicly re-export `ManagerAccessError`, and crate-re-export `SessionManagerCell` and `SessionManagerLease`.
Register `#[cfg(test)] mod tests;` in `ownership.rs` for `ownership/tests.rs`.

Any new `core/agent_session/tests.rs` and `modes/session_commands/tests.rs` require explicit `#[cfg(test)] mod tests;` in their parents.
A sibling file is not automatically compiled.

State is `Host(SessionManager)`, `Child(LeaseToken)`, or `Interrupted`, with a private reference-identity token.
Checkout moves the concrete manager without normalization, and no lock crosses await.

Unsettled lease drop interrupts only its matching cell.
Adopt authoritative returned state **before** inspecting ordinary callback failure.

A pre-handoff failure can recover only memory still locally owned.
Lost child memory cannot be reconstructed.

### Access contracts requiring human approval

Replace the installed field with `Arc<SessionManagerCell>` in `core/agent_session/{mod.rs,construct.rs}`. These are required proposals, not a complete caller inventory:

| Path / method | Proposed return contract |
| --- | --- |
| `access.rs`: `session_id` | `Result<String, ManagerAccessError>` |
| `access.rs`: `session_file`, `session_name`, `leaf_id` | `Result<Option<String>, ManagerAccessError>` |
| `access.rs`: `session_header` | `Result<Option<SessionHeader>, ManagerAccessError>` |
| `access.rs`: `reset_leaf`, `set_session_name` | `Result<(), ManagerAccessError>` |
| `session_manager/setup.rs`: `with_manager<R>` | `Result<R, ManagerAccessError>`; preserve an operation's inner error in `R` |
| `thinking.rs`: `set_thinking_level` | `Result<(), ManagerAccessError>` |
| `thinking.rs`: `cycle_thinking_level` | `Result<Option<ThinkingLevel>, ManagerAccessError>` |
| `model.rs`: `cycle_model`, private `cycle_scoped_model`, `cycle_available_model` | `Result<Option<ModelCycleResult>, ManagerAccessError>` |
| `model.rs`: `set_model` | Keep `Result<(), String>`; map availability only at this existing string boundary |
| `agent_session_runtime.rs`: private `session_manager` snapshot | `Result<SessionManager, ManagerAccessError>`; not exclusive transfer |

Keep manager-independent getters such as `model()` and `thinking_level()` unchanged.
For methods already returning `Result<_, String>`, propagate availability as an error, never as cancellation, false, `None`, or empty state.

Existing intentionally ignored persistence errors remain ignored.
Availability failures do not.

`extensions/runner.rs` action aliases also require migration, with all wrappers and callers changed together:

```rust,ignore
AppendEntryHandler = Arc<dyn Fn(String, Option<Value>) -> Result<(), String> + Send + Sync>;
SetSessionNameHandler = Arc<dyn Fn(String) -> Result<(), String> + Send + Sync>;
GetSessionNameHandler = Arc<dyn Fn() -> Result<Option<String>, String> + Send + Sync>;
SetLabelHandler = Arc<dyn Fn(String, Option<String>) -> Result<(), String> + Send + Sync>;
SetThinkingLevelHandler = Arc<dyn Fn(ThinkingLevel) -> Result<(), String> + Send + Sync>;
SetModelHandler = Arc<dyn Fn(Model) -> BoxedFuture<'static, Result<bool, String>> + Send + Sync>;
```

In `core/agent_session/extension_actions.rs`, do not discard these results.
Migrate `extensions/api.rs` and `extensions/host/context.rs` adapters so existing public `Result<_, String>` methods propagate the inner result.

Set-model false remains the existing ordinary refusal, not manager unavailability.
Inventory all action wrappers before approving this API change.

For model and thinking operations, acquire checked mutable manager access **before** changing agent state, settings, scoped models, or emitting success events.
Recheck after model auth await, then complete the synchronous mutation under one checked access.

Split internal thinking mutation to accept the already-borrowed manager so model changes do not recursively lock the cell.
Preserve host-owned persistence-error policy and event ordering.

Release the cell before invoking listeners.
`CheckedOut` and `OwnershipInterrupted` must leave model, thinking, settings, manager, and emitted success events unchanged.

`core/agent_session/state.rs::persist_message` needs `Result<(), ManagerAccessError>`.
Its event subscription cannot return an error to the emitter.

`handle_agent_event` must report availability failure through `ExtensionRunner::emit_error` using extension path `<runtime>` and event `persist_message`.
Skip persistence-dependent success notification, and never append to a placeholder.

Terminal notification must use a manager-independent owner channel.
Do not synchronously wait on the mutation owner from its event callback.

The exact channel and event handling changes remain a blocker below.

### Structured terminal path and cleanup ownership

Add `AgentSessionRuntimeError::ManagerAccess(ManagerAccessError)` with `From` and display support. Native setup interruption must arrive as this variant, not travel through the current `NewSessionSetup -> Result<(), String>` callback contract. The internal setup representation therefore needs a typed native branch while public inline setup behavior is preserved.

In `modes/session_commands.rs`, retain typed runtime results through replacement settlement.
Change `settle_replacement`'s input to `Result<(T, bool), AgentSessionRuntimeError>` and classify `ManagerAccess(OwnershipInterrupted)` **before** the current `.map_err(|error| error.to_string())` sites for new, fork, and switch.

Only stringify the returned reply after classification.
A concurrent unavailable access yielding `CheckedOut` is not by itself ownership loss.

Terminal interruption publishes `Closed`, rejects further admission, and cannot take the generic non-disposed-error branch that republishes `Ready`.
Ordinary setup errors after successful adoption retain the installed usable replacement and existing partial effects.

Those ordinary errors publish ready under the existing policy and skip success rebuild, rebind, and continuation.
Keep continuation execution outside the mutation owner.

Terminal cleanup has one owner:

- Do not set `runtime_slot = None` before cleanup because that bypasses the current owner epilogue's loader invalidation.
- Retain the runtime and capture its loader plus cancellation and reaping handles independently of manager access.
- Exit dispatch and run one terminal cleanup path before dropping the slot.
- On forced interruption, invalidate contexts, abort agent and bash work, cancel pending dialogs, and shut down active and retired native connections.
- Await bounded child reaping without manager-backed lifecycle events or `runtime.dispose()`'s normal event path.
- Preserve normal shutdown events during normal disposal.
- Run cleanup when termination cancels a pending setup future.
- Retain reaping ownership in manager-independent process supervisors if the outer future drops.

Dropping a runtime or timing out disposal alone is not proof of cleanup.

### Required first-unit CI cases

Names below are proposed tests, not passing evidence. Add explicit module registrations as above.

| Location | Proposed tests and observations |
| --- | --- |
| `session_manager/ownership/tests.rs` | `host_access_is_unavailable_until_matching_lease_adopts`, `dropped_lease_marks_ownership_interrupted`, `checkout_and_adoption_preserve_unusual_partial_state`: compare exact transfer state, no normalization or implicit flush. |
| `core/agent_session/tests.rs` | `installed_session_access_reports_manager_unavailability`, `unavailable_model_and_thinking_mutations_have_no_side_effects`, `event_persistence_unavailability_reports_runtime_error`: exercise both unavailable states, action wrappers, unchanged settings/events, and diagnostic listener. |
| `modes/session_commands/tests.rs` | `interrupted_manager_closes_owner_without_reading_missing_state`, `interrupted_disposal_cancels_pending_work_without_manager_access`: no transient Ready, no skipped loader cleanup, queued requests fail, dialogs cancel, recorded children reap. |
| `tests/native_lifecycle.rs` plus `tests/common/native_lifecycle.rs` | `native_setup_adopts_returned_manager_before_ordinary_error`, `native_setup_interruption_closes_runtime`: scripted child through actual slash-command dispatch and real inactive application; success rebuild/order, ordinary error keeps memory/disk effects and usable session, EOF/drop loses no reported ownership certainty and closes/reaps. |
| Existing `tests/non_interactive_lifecycle.rs` | Retain and extend inline setup error/drop assertions; no new rollback or changed ordinary callback semantics. |

The scripted-child cases establish only this slice. Full SDK, continuation, retirement, all-six-action, and interactive coverage remain the parent roadmap.

## Bounded next task: resolve the integration design

Documentation/source investigation only; no source code before human review.

- [ ] Produce a complete installed-manager and action-wrapper inventory with exact resulting signatures for messages, state, statistics, bash, compaction, tree, bindings, lifecycle, runtime, and interactive access. Resolve any public return change rather than leaving it to the implementer.
- [ ] Specify `NativeApplication::begin`'s real new-session dispatch path and internal typed setup request end-to-end through runner, controller, and runtime. Specify application publication immediately after install, atomic scope-capability admission, and request-bound before/shutdown/start event routing. Show how the existing `Send` proxies reach the caller-polled application while the owner awaits setup.
- [ ] Specify the explicit inactive v2 loader/binding seam and lifetime owner for the scripted child: verified load, actual command dispatch, rebind/retirement, terminal cancellation, and reaping. Do not bypass receipts or activate v2 to make the fixture work.
- [ ] Name the owner terminal-notification channel, non-manager cleanup entry point, cancellation/dialog handles, and process supervisor that survive setup cancellation. Trace normal error, EOF, callback drop, and outer-owner drop; give exact signatures and owners, not a promise to “dispose”.
- [ ] Replace this blocked document with the coherent coupled implementation plan only when those contracts have no unresolved boundary. Obtain human plan review before code.

These are missing design evidence, not failed tests.
The two candidate sketches propose different ownership boundaries, and neither supplies this complete first slice or compile and runtime proof.

No implementation, tests, or parity result is claimed.

## Verification

Local commands check types and style, not runtime behavior:

```sh
cargo check --workspace --all-targets
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

CI is the sole test runner.
The existing `test`, `doc-comments`, and `hygiene` jobs must pass at the PR head.
Record the actual test and coverage evidence from CI rather than copying main's results.

## Review checkpoint

Implementation is blocked on the bounded design task above, then human review.
The proposed unit includes the inactive real native setup consumer, the complete public API migration, and terminal cleanup together; approving only seven accessors does not approve that unit.
