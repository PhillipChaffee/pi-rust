# Native extension lifecycle binding

This proposed design supports [issue 225](https://github.com/PhillipChaffee/pi-rust/issues/225).
It does not activate v2 or claim native lifecycle parity.
The semantic target is upstream `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.

## Existing behavior

The native command proxy in `crates/coding-agent/src/extensions/host/session/dispatch/binding.rs` discards the supplied `ExtensionCommandContext`.
Production still uses v1, while `extensions/host/v2` contains the inactive transport, validator, callback contracts, and exact manager transfer.

The inline runtime is the behavior to preserve.

```mermaid
flowchart TD
    command["Actual command context"] --> before["Run cancellation hooks"]
    before -->|refused| cancelled["Return cancelled without callbacks"]
    before -->|proceed| install["Install replacement"]
    install --> publish["Publish applied generation"]
    publish --> setup["Run setup against the concrete manager"]
    setup -->|ordinary error| partial["Keep replacement and partial effects"]
    setup -->|success| messages["Rebuild messages"]
    messages --> bind["Rebind and finish session_start"]
    bind --> release["Release lifecycle mutation owner"]
    release --> continuation["Run fresh explicit continuation"]
    continuation --> nested["Await messages or nested lifecycle actions"]
```

`wait_for_idle` and in-session `navigate_tree` do not advance the replacement generation.
Setup failure does not run success rebinding or the continuation.

## Caller usage

The proposed host owner begins before initial extension loading and lasts through mode shutdown.
Proxy handlers keep returning `Send` futures and pass their actual contexts to the owner through bounded channels.

```rust,ignore
let native = NativeHostRuntime::new();
native.run(|host| async move {
    let runtime = create_runtime_with_native_host(host).await?;
    run_selected_mode(runtime).await
}).await
```

The function names in this sketch are proposed, not existing APIs.
Only the host owner polls local application futures.

Child callbacks keep the approved `v2::CommandContext` and `v2::Continuation` interfaces.
A setup callback receives a concrete `&mut SessionManager`, and a continuation receives fresh command authority with awaited messaging.

## Selected ownership arrangement

Choose an explicitly owned local-task host rather than replacing every noninteractive runtime owner with a new scoped driver.
The host owns its local tasks, shutdown, and child reaping; a loader cache owns only clients and declarations.

| Concern | Selected representation |
| --- | --- |
| Execution lifetime | `NativeHostRuntime` owns a caller-polled `LocalSet` and child task registry. |
| Proxy boundary | Bounded `Send` clients carry domain operations and actual command contexts. |
| Scope authority | Transport scope records retain the actual ordinary, command, or continuation capability before sending its invocation. |
| Runtime application | An explicit domain invocation travels through the existing action factory and mutation owner. |
| Event causality | Pass request-bound event routing explicitly. Do not infer authority from a task-local or latest global context. |
| Setup ownership | A checked manager cell moves between host-owned, child-owned, and interrupted states. |
| Continuation | Retain the actual `ReplacedSessionContext` for that invocation, outside the mutation owner. |
| Retirement | Remove ordinary admission immediately. The host retains only admitted callback chains until they settle. |
| Interactive host | Migrate runtime ownership to the shared command handle and continuously pump rebind and UI acknowledgements. |

The transport validator remains the authority for wire identities, generations, expiry, and callback ownership.
The host capability is application data attached to that validated scope, not a second independently expired registry.

The actor must install the capability before dispatch becomes visible to the child.
Adding a map entry after awaiting dispatch admission creates a race with an immediate child request.

## Coupled setup integration and manager availability

The current `Arc<Mutex<SessionManager>>` cannot represent exclusive child ownership across an await.
A placeholder manager, cloned-manager replay, blocking synchronous wait, or mutex guard held across the round trip is not an acceptable substitute.

The proposed private cell has an explicit state.

```rust,ignore
enum ManagerOwnership {
    Host(SessionManager),
    Child(LeaseToken),
    Interrupted,
}
```

A consuming lease adopts only the returned concrete manager.
Adopt that manager before observing an ordinary callback error.

If the lease ends without authoritative returned memory, mark ownership interrupted.
Do not publish the runtime as ready, reconstruct its manager, or run cleanup that assumes the manager remains available.

This changes the host access contract.
Session accessors that can encounter a transferred manager must return an availability error rather than panic or invent state.

Checked contracts cover model and thinking mutations, extension action aliases and their API adapters, event persistence, and every direct manager consumer.
Acquire manager access before changing agent or settings state because a check followed by an await is insufficient.

Synchronous event callbacks report access failure through the runtime error listener and notify the owner independently of manager access.
They do not fabricate successful persistence.

Runtime setup interruption must remain structured through controller settlement, before runtime errors are stringified.
It closes admission and cannot republish a non-disposed but interrupted session as ready.

Retain runtime and loader cleanup ownership until cancellation and reaping finish.
Clearing the runtime slot first bypasses existing loader cleanup.

Forced cleanup must not depend on manager reads or normal shutdown event handlers.
Ordinary callback errors after returned state is adopted remain nonterminal and preserve the usable replacement.

The ownership cell and lease cannot land as test-only scaffolding.
The proposed first unit couples them to a real `NativeApplication` new-session setup path under the existing inactive v2 boundary, plus the full caller and cleanup migration.

A scripted real child selected by an explicit v2 test seam must exercise actual command dispatch and that application.
It need not yet use the full SDK.

This is inactive runtime binding, not production activation or parent parity proof.
Do not add meaningless traffic or broad dead-code suppressions to hide an incomplete unit.

The initial ownership-only draft failed source review and was replaced with a coupled inactive setup slice.
The user approved the [first-unit plan](../superpowers/plans/2026-12-06-native-extension-lifecycle.md) after reviewing the proposed experience.
That approval covers the inactive setup slice, not production activation or a finished interactive experience.

The [access inventory](native-lifecycle-access-contracts.md) specifies consumer returns and listener ordering.
The [setup contract](native-lifecycle-setup-contracts.md) specifies typed setup, actor admission, routing, loading, and manager-independent cleanup.

## Design comparison

Two independent sketches examined different execution ownership arrangements.
These judgments are source-based design assessments, not compile or runtime results.

| Criterion | Owned local tasks | Whole-host scoped driver |
| --- | --- | --- |
| Exact setup state | Requires checked manager ownership. | Requires the same prerequisite. |
| Nested lifecycle and events | Reuses the existing mutation owner and passes event causes explicitly. | Replaces the existing owner startup and needs explicit routing instead of the suggested task-local shortcut. |
| Authority and expiry | Needs capabilities retained by transport scope records. | Supplies the stronger single-owner scope-capability arrangement. |
| `Send` boundary | Channels separate existing proxy futures from local tasks. Compile proof is required. | Channels also work, but the outer scope must cover every initial load, rebind, and direct host entry. |
| Mode coverage | Requires interactive ownership repair. | Requires interactive repair plus noninteractive owner migration. |
| Interface and change size | Selected base. Keeps the current noninteractive owner. | Rejected as the base because it adds an unrelated owner migration to this integration. |

Take the scope-owned capability representation and explicit interrupted-manager state from the scoped-driver sketch.
Keep explicit event routing and the existing noninteractive mutation-owner arrangement from the local-task sketch.

Reject per-command and handshake-only driver wrappers because they do not cover the live child's lifetime.
Reject separate application and transport expiry registries because they can disagree.

No cross-model verdict or executable prototype has validated these sketches.
The local-owner boundary must prove `Send` proxy compatibility and progress with a non-`Send` application before production integration.

## Integration sequence

Each unit keeps production v1 until the final activation.

| Unit | Deliverable and completion evidence |
| --- | --- |
| First-slice design review | Review the linked source-grounded contracts before code; no compile or runtime proof is claimed. |
| Coupled native setup slice | Checked ownership and all consumers, typed terminal cleanup, real inactive application and actual-command scripted-child seam. Include the scope/admission, publication/event routing, and lifetime ownership needed by this slice; prove inline preservation, returned partial state, and interruption cleanup in CI. |
| Complete application boundary | Extend actual-context binding and exact install/invalidation publication to the remaining actions and ordinary mappings; no duplicate lifecycle implementation. |
| Complete native host owner | Extend the first slice's local lifetime owner through all loading, rebind, retirement, and bounded shutdown paths. Prove proxy futures remain `Send` with a non-`Send` application. |
| Child SDK and adapters | Implement the serve loop, all ordinary declaration families, one-shot callbacks, signals, and awaited continuation sends. |
| Interactive host | Bind all six inline actions and preserve frame-specific effects without take-and-restore runtime reentrancy. |
| Native parity | Exercise the working SDK through actual executable loading and slash-command dispatch, alongside hostile wire peers. |
| Activation | Select matching v2 host and child paths, preserve receipt validation, update ADR 0010, pass required CI, and obtain approval before merge. |

The child SDK's ordinary registration API and the interactive rebind contract need their own concrete designs before those units begin.
They are not silently delegated as unspecified implementation details.

## Principles that changed the design

- Take a Step Back changed the task from a command-proxy patch to a staged lifecycle integration after grounding exposed missing host contracts.
- Model the Domain requires explicit manager ownership states instead of flags or fabricated manager values.
- Separate Before Serializing Shared State keeps one authoritative manager owner and separate sketch outputs, rather than shared writers.
- Laziness Protocol keeps the existing metadata-only validator rather than adding a public generic runtime-object validator.
- Type System Discipline keeps the public routing capability opaque and its construction crate-private.
