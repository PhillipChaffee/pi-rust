# Inactive native setup implementation plan

> **Approved to begin the inactive first slice after UX review on 2026-12-06.** Use one implementation owner for the coupled work. Tests run only in CI.

**Goal:** Prove real native new-session setup ownership and terminal cleanup through actual command dispatch, while production remains v1.

**Architecture:** Couple checked manager access, typed runtime setup, the inactive application and loader, and manager-independent cleanup. Keep the existing noninteractive mutation owner and metadata-only protocol validator.

**Tech stack:** Rust, Tokio, the existing CBOR wire, and GitHub Actions.

**Spec:** [Issue 225](https://github.com/PhillipChaffee/pi-rust/issues/225), [its accepted lifecycle decision](https://github.com/PhillipChaffee/pi-rust/issues/221#issuecomment-7447394650), and [ADR 0010](../../adr/0010-extension-host-wire-protocol.md).

## Scope and source contracts

This is the first coupled implementation slice, not the entire parent ticket.
It supports `new_session` with optional setup, without continuation, through an explicit inactive-v2 backend.

Reject other lifecycle actions and continuation offers before mutation with `unsupported_inactive_slice`.
Do not select this incomplete backend in production or change installer receipts.

The following documents define the interfaces rather than leaving them to implementation:

| Document | Contract |
| --- | --- |
| [Integration design](../../design/native-extension-lifecycle.md) | Ownership choice, rejected alternatives, and parent integration sequence. |
| [Manager access inventory](../../design/native-lifecycle-access-contracts.md) | Changed returns, unchanged snapshots, all consumer groups, mutation ordering, and error delivery. |
| [Setup and cleanup interfaces](../../design/native-lifecycle-setup-contracts.md) | Typed command path, atomic admission, event routing, constructors, lifetime owner, notification, and reaping. |

These are source-grounded proposals against `66f98fa`.
They have not been compiled, executed, or validated by a cross-model verdict.

## Global constraints

- The upstream semantic pin is `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.
- Production remains v1 until the complete parent path and its acceptance coverage exist.
- Preserve exact-version handshake and every-spawn receipt and artifact-hash verification.
- Install the replacement before setup, then publish its transport generation.
- Adopt returned manager state before inspecting an ordinary callback error.
- Preserve partial memory and immediate filesystem effects on ordinary setup error.
- Rebuild messages and rebind through `session_start` only after successful setup.
- Do not clone or replay a manager as the exclusive setup-transfer mechanism.
- Do not reconstruct unreported child memory, invent rollback, or hold a mutex across await.
- Keep runtime errors typed through owner settlement, before outward string conversion.
- Keep protocol validation metadata-only and capabilities in actor-owned pending records.
- Keep continuations outside the mutation owner in existing inline paths.
- Do not introduce callback-duration deadlines.
- Do not run local Rust test suites or lower coverage gates.
- Required checks are `test`, `doc-comments`, and `hygiene`; merge also requires one approving review.
- This slice does not close issue 225 or justify a native-parity claim.

## Review focus

Each condition below requires a behavioral test in the implementation.

- An ordinary setup error returns authoritative memory, keeps the replacement usable, and preserves writes without success callbacks.
- EOF or cancellation after checkout loses unreported memory, closes admission, and never briefly republishes ready.
- A listener or auth await separates two commits. Preserve real event order without claiming rollback of earlier effects.
- A child sends a lifecycle request immediately after dispatch. It receives only the actual admitted command authority.
- The local owner or runtime drops while setup or a dialog is pending. Independent cleanup retains kill and wait ownership.

## Throughput checkpoint

This slice has one implementation owner because the ownership cell, public API migration, actual lease consumer, and terminal cleanup must compile together.

| Dimension | Execution rule |
| --- | --- |
| Blocking first steps | Review these contracts and audit current main before source edits. |
| Independent workstreams | Read-only caller and test reviews can run separately; source writes remain with one owner. |
| Shared mutable state | One cell owns manager availability, one actor owns each pending scope, and one lifecycle bundle owns terminal cleanup. |
| Smallest safe decomposition | Do not merge an ownership-only scaffold with no native consumer. Keep the coupled first slice intact. |

## Task 1: Introduce ownership and lifetime state

Create `session_manager/ownership.rs` and `core/runtime_terminal.rs` under `crates/coding-agent/src`.
Register their modules and sibling test modules explicitly.

The proposed ownership interfaces are:

```rust,ignore
pub enum ManagerAccessError { CheckedOut, OwnershipInterrupted }

pub(crate) struct SessionManagerCell { /* private ownership state */ }
pub(crate) struct SessionManagerLease { /* private matching lease */ }

impl SessionManagerCell {
    pub(crate) fn new(manager: SessionManager, terminal: RuntimeTerminal) -> Self;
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

Use `Host(SessionManager)`, `Child(LeaseToken)`, and `Interrupted` with a private reference-identity token.
Unsettled lease drop affects only its matching cell, then notifies after releasing the lock.

- [ ] Add `host_access_is_unavailable_until_matching_lease_adopts`.
- [ ] Add `dropped_lease_marks_ownership_interrupted`.
- [ ] Add `checkout_and_adoption_preserve_unusual_partial_state`.
- [ ] Implement the synchronous lifecycle bundle and idempotent fallible coordinator startup from the setup contract.
- [ ] Publicly export the access error and opaque lifecycle bundle; crate-export the cell and lease.
- [ ] Continue into the real consumers below rather than committing unused primitives or new dead-code suppressions.

## Task 2: Migrate manager consumers

Replace only the installed session field and setup handle with `Arc<SessionManagerCell>`.
Concrete managers, captured handler snapshots, and manager-independent getters retain their existing representation.

- [ ] Apply every return change and caller rule in the manager access inventory.
- [ ] Migrate extension action aliases and literals, live context actions, footer and sharing traits, RPC, print, CLI, and interactive consumers together.
- [ ] Preserve outer availability errors separately from inner persistence errors in `SetupSessionManager::with_manager`.
- [ ] Gate synchronous mutation commits, recheck after awaits, and release the cell before listeners.
- [ ] Preserve `MessageEnd` before persistence and the existing per-message and queue-listener ordering.
- [ ] Add `installed_session_access_reports_manager_unavailability`.
- [ ] Add `unavailable_model_and_thinking_mutations_have_no_side_effects`.
- [ ] Add `event_persistence_unavailability_reports_runtime_error`.
- [ ] Extend existing inline setup error and dropped-future cases without changing their partial-effect assertions.

The consumer audit must distinguish installed cells from owned managers.

```sh
rg -n 'session_manager|SetupSessionManager|ExtensionActions|ContextActions|FooterSession|ShareSession' crates
```

## Task 3: Bind the real inactive setup path

Add application, runtime-owner, and binding modules inside `extensions/host/v2/transport`.
Use existing payload mappings and the typed invocation and route interfaces in the setup contract.

- [ ] Pass the actual `ExtensionCommandContext` from slash-command dispatch.
- [ ] Carry `NewSessionInvocation` and typed replacement replies through the existing action factory and controller.
- [ ] Keep one core new-session implementation for inline and native execution.
- [ ] Publish installation immediately after `apply`, including requests without setup.
- [ ] Check out the concrete manager, await the real transport callback, adopt returned state, then inspect its outcome.
- [ ] Attach capabilities to actor pending records before writer visibility. Do not change public `Validator` into a generic runtime-object store.
- [ ] Carry request-bound event routes explicitly through before-switch, teardown, rebind, and start.
- [ ] Reject unsupported slice operations before mutation rather than silently succeeding.
- [ ] Add `native_dispatch_uses_actual_command_context`.
- [ ] Add `native_apply_generation_precedes_setup_even_when_setup_fails`.
- [ ] Add `native_event_lifecycle_requests_remain_ordinary`.

## Task 4: Integrate loading and terminal cleanup

Select the backend on the real default loader and retain its cleanup handle.
Do not use a loading override that bypasses default loader ownership.

- [ ] Parameterize receipt verification by the selected backend's exact version.
- [ ] Propagate the same lifecycle bundle through runtime, services, SDK options, session configuration, and resource-loader construction.
- [ ] Start the cleanup coordinator before loading and register process authority before fallible child handoff.
- [ ] Run the `LocalSet` owner before initial factory loading and through replacement, retirement, and shutdown.
- [ ] Preserve `Send` proxy futures while a local application contains non-`Send` state.
- [ ] Notify sticky terminal state before synchronous error listeners.
- [ ] Classify typed interruption before `settle_replacement` can publish ready or erase its error.
- [ ] Keep the runtime slot and cleanup authority until forced cleanup reports its outcome.
- [ ] Keep normal outgoing-session teardown distinct from final owner shutdown.
- [ ] Cancel through existing manager-independent agent, bash, disposal, and RPC dialog primitives.
- [ ] Prove process ownership survives rejected attach, handshake failure, pending setup cancellation, and local-owner drop.
- [ ] Add `interrupted_manager_closes_owner_without_reading_missing_state`.
- [ ] Add `interrupted_disposal_cancels_pending_work_without_manager_access`.

## Task 5: Exercise actual native commands in CI

Create `crates/coding-agent/tests/native_lifecycle.rs` and `tests/common/native_lifecycle.rs`.
Reuse the existing native runtime factory and executable-child helpers.

Use a matching installed-package v2 receipt and a scripted executable peer.
Submit commands through actual print or RPC slash-command input, not direct application calls.

| Proposed test | Required observation |
| --- | --- |
| `native_setup_rebuilds_messages_before_rebind` | Installation and generation publication precede setup; successful adoption precedes message rebuild and start. |
| `native_setup_adopts_returned_manager_before_ordinary_error` | Returned partial memory and immediate disk writes survive; the replacement remains usable without success rebind. |
| `native_setup_interruption_closes_runtime` | EOF and cancelled setup never publish ready, queued requests fail, and cleanup retains all process ownership. |
| `native_immediate_request_uses_admitted_capability` | An immediate child request uses the actual command context, while event lifecycle calls remain denied. |
| `native_local_owner_drop_retains_reaping_ownership` | Dropping the outer future triggers cleanup while the independent supervisor still owns kill and wait. |
| `native_inactive_v2_receipts_remain_fail_closed` | Exact matching receipt succeeds; wrong version and changed, missing, or additional files fail on every spawn. |

The scripted peer validates the runtime transfer boundary, not the Rust SDK's borrowed callback implementation.
Do not present these cases as complete native parity.

## Task 6: Verify and deliver the slice

Run only the permitted local commands:

```sh
cargo check --workspace --all-targets
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

- [ ] Complete the source audit with no remaining direct installed-manager locks or swallowed outer availability errors.
- [ ] Review the coherent diff, commit it, and open a prerequisite PR linked to issue 225.
- [ ] Read exact-head CI test and coverage results and fix failures.
- [ ] Obtain the required approving review and merge before calling this slice landed.
- [ ] Keep issue 225 and its unfinished acceptance criteria open.

## Remaining parent work

The complete ticket still requires all six lifecycle actions, both fork positions, navigation options, explicit continuations, awaited sends, nested replacement and reload, stale-context rejection, and full cancellation/failure comparisons.

It also requires the working child SDK, ordinary event/tool/provider adapters, interactive lifecycle binding, self-retirement and pending-dialog signal coverage, and atomic production activation with rebuild and reinstall instructions.
The [integration design](../../design/native-extension-lifecycle.md) records their delivery sequence.

## Approval and delivery gates

The user approved the availability-return changes, typed action and constructor migration, and limited inactive setup scope after reviewing the proposed user experience.
This does not activate v2, approve a finished interactive experience, waive the required approving GitHub review, or close the parent ticket.

Tasks 1 through 5 form one coupled implementation and review unit.
Task 6 remains the delivery gate; no test or native-parity result follows from approval alone.
