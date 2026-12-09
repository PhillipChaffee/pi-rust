# Selected-service ownership implementation plan

> **For agentic workers:** Ready for a human contract decision, not implementation. The public endpoint failure contract is blocked. After resolution, independent review, and authorization, use the subagent-driven-development skill for task-by-task implementation and review. Checkboxes describe future work.

**Goal:** Inspect an optional attachment and admit an original-operation state feed from the same guarded service installation.

**Architecture:** The graph chooses the producer. Register feeds at the selected installation and its ancestors. Capture subscription events at lifecycle and source commit; keep the original caller responsible for fallible delivery. Loopback admits from its captured producer; an external binding admits from its installed replica.

**Tech stack:** Rust, `Rc`, `Weak`, existing chord feeds and local futures.

**Spec:** [Selected-service ownership](../../design/selected-service-ownership.md).
Read the [publisher compatibility gate](../../design/selected-service-ownership.md#the-publisher-compatibility-gate)
and the [independent review](https://github.com/PhillipChaffee/pi-rust/issues/232#issuecomment-7561028795).
Source anchors below refer to the Rust tree at `a5a3e9d`; none of the new
interfaces has been implemented.

## Global constraints

- One generic prerequisite under [the host ticket](https://github.com/PhillipChaffee/pi-rust/issues/232).
  Keep native types, children, launchers, consent, and product adapters outside chord.
- Add no dependencies or second router. Preserve public target variants,
  `InstanceDirectoryEntry` and `ServiceSubscription` literals, existing transport
  implementations, returned ordinary method and state views, and host-dead gates.
- Preserve the upstream cases at `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`,
  incoming publication claims, original batches and sequence, overflow precedence,
  and synchronous nested provider error propagation. Do not change any native
  or service wire schema, add a public launcher, or introduce JavaScript.
- Each task ends at an all-target compiling boundary. Once implementation is
  authorized, run `cargo check --workspace --all-targets` and
  `cargo fmt --all -- --check` for each task. Before the implementation PR
  also run `cargo clippy --workspace --all-targets -- -D warnings`.
  Expected: exit 0. Never suppress a lint for a planned later caller.
  Commit the reviewed task with its cases.
- Runtime tests, coverage, and executable fixtures are CI-only. Never run
  `cargo test`, nextest, coverage, or `run-gates.sh` locally. Use exact-head
  `test`, `doc-comments`, and `hygiene` CI; retain 95% lines, 94% regions, and
  at most 1,120 uncovered functions. An approving review and merge are required.

## Review focus

| Boundary | Observation that distinguishes a fix | Task |
| --- | --- | --- |
| Scope retirement | A's wake activates B's pending feed. B's `End` already sees an aborted signal and rejected ingress. A retired consumer also stops forwarding before reverse cleanup. | 1, 3 |
| Key replacement | C wins inside a fresh opaque A hook; A alone is cleaned up. `Closed(k,7)` fences selected 6 without removing the wrong ordinary row. | 3, 6 |
| Transport custody | Reserve an endpoint ID across a flush. Drive a late open and close after the last binding handle drops; a helper receives an already-created handoff. | 4, 5 |
| Publication order | Receive C0 then C1 inside S1's nested C callback. A source listener can also publish 2 before the provider sees 1. Distinguish the two publishers' errors and the outer terminal's error. | 4, 6 |
| External ambiguity | Send invalid B followed by A's expected next sequence. Neither already-admitted A feed receives it. | 6 |

## File boundaries

Paths below are relative to `crates/chord/` unless stated otherwise.

| Files | Owns |
| --- | --- |
| `src/services/state.rs`, `src/services/state/feed.rs` | Existing feed queues, per-feed fencing, split incoming retirement. State commit also prepares the installed provider member's projected delivery in Task 4. |
| `src/handle.rs`, new `src/handle/selection.rs` | Installation ownership, slot bindings, borrowed path, access witnesses, attachment, ordinary view holds. |
| `src/facets/preparation.rs`, `src/facets/host.rs` | Scope fence, owned provisions and staged keys, candidate and graph lifetime. |
| `src/services/instances.rs`, `src/context/mod.rs` | Exact directory edits, observer custody, separating context abortion from waking waiters. |
| `src/types.rs`, new `src/types/selection.rs` | Public transport extension, plain projections, private witnesses. |
| `src/services/provider.rs`, new `src/services/provider/projection.rs`, `src/services/loopback.rs` | Instance ownership, per-recipient capture and delivery on the existing registration, endpoint ID custody. |
| `src/consumer.rs`, new `src/consumer/custody.rs` | Attempt jobs, cleanup, facade installation and quarantine. |
| Sibling `tests.rs`; `tests/preparation.rs`, `tests/services.rs`, `tests/service_wire.rs` | Private identity probes and public cross-module behavior, respectively. |

Start at `MutableReplicatedState::publish` (state capture),
`FacetScope::retire` (abort before callbacks), `InstanceDirectory::replace`
(deactivate before insert), and `RemoteServiceProvider::{replace,subscribe}`
(sequential emit and pending flush). In `consumer.rs`, compare
`RemoteFacade::{install,clear}`, `start_singleton`, `drive_start_now`, and
`settle_stored` with the keyed `start`, `reset`, and `on_empty` paths.

## Decision required before execution

The source traces in Task 4 are a design gate, not failing tests observed
locally. Tasks 1–3 can be reviewed independently. Tasks 4–6 require a settled
endpoint contract; none of the tasks is authorized. Keep the existing Rust
ports in `tests/{facets,preparation,services,service_wire}.rs` and the source,
feed, directory, and provider unit suites. A new trace supplements those
oracles; it does not replace an assertion about ordinary listeners.

## Task 1: Fence a retirement set without delivering callbacks

**Files:** `src/handle.rs`, new `src/handle/selection.rs`,
`src/services/state.rs`, `src/services/state/feed.rs`,
`src/facets/preparation.rs`, `src/facets/host.rs`, `src/context/mod.rs`.
Add cases to `src/services/state/feed/tests.rs`, `src/context/tests.rs`, and
`src/facets/preparation/tests.rs`.

**Interfaces:** Declare `mod selection;` in `handle.rs`; use crate-private
re-exports there for `ProducerOwner` and `ProducerRef`. In `state.rs` keep
`mod feed;` private and add `pub(crate) use feed::{FeedDrain, FeedFence};`.
Declare both structs `pub(crate)` in `feed.rs`; `FeedFence` holds a `Weak<Feed>`.
Keep their fields, `Feed`, and `FeedRegistry` private to state. Internal signatures:

```rust
struct ProducerOwner(Rc<ProducerCore>); // Unique owner; no Clone.
struct ProducerRef(Weak<ProducerCore>); // Cloneable identity.
ProducerOwner::new(parent: Option<ProducerRef>) -> Self
ProducerOwner::reference(&self) -> ProducerRef
ProducerOwner::fence(&self, into: &mut FeedDrain)
ProducerRef::same(&self, other: &Self) -> bool
ProducerRef::check(&self) -> Result<(), ChordError>
ProducerRef::register_all(roots: &[Self], feed: &PendingStateFeed) -> Result<(), ChordError>
PendingStateFeed::fence_handle(&self) -> FeedFence
FeedFence::fence(&self, into: &mut FeedDrain)
FeedRegistry::take_fenced(&mut self, into: &mut FeedDrain)
PublishedState::fence_incoming(&self, into: &mut FeedDrain)
ReplicatedStateReplica::clear_into(&self, into: &mut FeedDrain)
FacetScope::selected_parent(&self) -> ProducerRef
AbortController::mark_aborted(&self, reason: AbortReason) -> Vec<Waker>
context::wake_aborted(wakers: Vec<Waker>)
FacetScope::prepare_retire(&self, batch: &mut ScopeRetirements)
ScopeRetirements::finish(self)
```

- [ ] Extend the existing drain-on-drop `FeedDrain` with `Default` (empty).
  Append strong feed references to the caller's batch; do not drop a nonempty
  temporary drain. Mark the queue via `Feed::retire`, preserving any earlier
  overflow. Move the weak list out in `take_fenced` so the emptied registry's
  `Drop` cannot dispatch. `PublishedState::retire` uses the split operation;
  mutable state contributes nothing. `ReplicatedStateReplica::clear` delegates
  to `clear_into`, which clears the value/sequence and fences its old registry
  without draining. Release state locks before delivery.
- [ ] Store `live`, weak feed handles, and the weak parent in the owner core.
  `ProducerRef` uses `Weak::ptr_eq` for identity, including after death. Its
  `check` rejects a missing or dead owner **or ancestor**. First
  verify *all* owner chains, then register at every distinct ancestor and prune
  dead registrations, without callbacks. Registering the same weak feed at
  the same ancestor twice is a no-op. `fence` marks the owner dead before
  marking its feeds. Drop of a unique owner is an idempotent fallback. Use
  `"Selected service producer is retired"` for dead or missing authority.
- [ ] Split abort into marking and waking. `mark_aborted` sets the existing
  signal bit and reason under its lock and **moves** its wakers out without
  waking, cloning, or dropping them. Ordinary abort methods immediately wake
  that vector via crate-private `wake_aborted`, retaining per-waker panic containment.
- [ ] Give `ScopeInner` a selected root. Register **every** incoming
  `PublishedState::admit` at that root as well as its source registry. Put
  `ScopeRetirements` in `facets/preparation.rs`, visible to `facets::host`.
  It holds one `FeedDrain` and ordered pairs of detached wakers and weak
  `on_retire` callbacks. `prepare_retire`
  skips already marked scopes; otherwise it marks the actual signal with
  `"Facet publication scope is retired"`, takes the callbacks, and fences the
  root into the batch. `finish` wakes and invokes each scope's detached work
  outside borrows, then drops the drain. `FacetScope::retire` prepares one
  scope and finishes its batch. Late `on_retire` still runs immediately;
  reentry cannot take the outer batch. Keep the incoming retirement callback.
- [ ] In `host.rs`, prepare all `replaced` records at `cut_over`, the union of
  installed and extra records at `abort`, and all records at `KernelCore::drop`.
  Hold records and planned runtimes across the entire mark pass. Split out
  the flag writes: on abort clear service access; on graph drop also set the
  lifecycle dead. Cutover preserves ordinary service-access timing.
  No wake, drain, callback, runtime drop, or payload destructor before the last
  mark. `retire_on_drop` also uses the one-scope path before dropping its
  runtime. Keep normal `dispose_lifecycles` sequential: a provider later in the
  reverse order can still serve an ordinary observer while cleanup is parked.
- [ ] `scope_fences_siblings_before_wake_or_end`: use incoming X registered
  first and shared mutable Y. Wire selected X and both pending and active Y
  through child owners; precollect one Y batch. Publish distinct batches from
  a synchronous abort wake and X's terminal listener. Selected Y delivers
  only its prior batch then `End(Retired)`; direct Y and another root's Y see
  both new batches. Activate the pending feed after retirement. Use a safe
  same-thread test waker (a `Wake` implementation dispatching a thread-local
  test closure), not a sleep. Assert no new admission through either old child.
- [ ] `cutover_wake_activates_other_retiring_scope` makes B depend on A so A
  is first in `replaced`. Arm A's retirement waker to call `activate` on B's
  pending incoming feed **inside the wake** (`state/feed.rs:69-73`). Queue a
  valid B batch before replacing A and B. In B's terminal callback record
  both signals aborted, B `is_retired()`, its last value, rejected next-sequence
  `accept_with_status`, and rejected new admission. Assert history then one
  `End(Retired)` before the waker returns. An unaffected scope accepts its next
  batch. Keep `scope_retirement_ends_retained_active_and_pending_incoming_feeds`
  as the single-scope oracle. Use completion flags checked outside the callback
  because feed and waker panics are contained.
- [ ] `overflow_before_owner_retirement` asserts the original first missed
  sequence and no second terminal; `producer_retirement_preserves_shared_source`
  covers silent pending/active drop, pruning, parent retirement, and a new
  owner installed in an old `End`. Run the global compile checks.

## Task 2: Select an exact local installation

**Files:** `src/handle.rs`, `src/handle/selection.rs`; new `src/handle/selection/tests.rs`.

**Interfaces:** Re-export `pub use selection::SelectedService` in `handle.rs`.
Implement the three [public selection operations](../../design/selected-service-ownership.md#borrow-the-selection-own-the-feed)
and the attachment builder there. Use these internal types:

```rust
struct CapturedSelection { /* weak slot epochs, checks, exact endpoint */ }
pub struct SelectedService<'a> { captured: &'a CapturedSelection }
enum SelectionWitness { Flag(Weak<Cell<bool>>, bool), NotAborted(AbortSignal), Live(ProducerRef) }
ServiceSlot::view_checked(&self, gate: AssertAccess, witnesses: Vec<SelectionWitness>) -> ServiceView
CapturedSelection::capture(view: &ServiceView) -> Result<Self, ChordError>
CapturedSelection::check(&self) -> Result<(), ChordError>
```

`with_selected` owns the capture for the call; its higher-ranked closure's
`R` cannot borrow that capture. `with_attachment` lends `Option<&T>` only
during inspection. A feed owns its registration, not a borrowed source.
`view_checked` and `SelectionWitness` are crate-private. A flag must upgrade
and equal its expected value. A signal must not be aborted; a producer ref
must pass `check`. No variant accepts a closure. Store slot epochs separately.
Consumer witnesses are checks, **not** producer fences to register on the feed.
`ServiceSlot::view` delegates with no additional witnesses. For this task a
`Facade` target returns `ChordError::Message("Selected service installation is incomplete".into())`
before the user closure; no facade method or transport type from a later task
is referenced. Keep this fail-closed branch through Task 5. In Task 2 use
`Live` for the raw producer check; add `Flag` and `NotAborted` with their
first real host/observer callers in Task 3.

- [ ] Add a fresh `Rc<()>` epoch to each slot assignment. A raw local binding
  owns a new root. Swap target, owner, and epoch together. Move the old
  binding out, fence its raw root, and drop the drain and payload outside
  the slot borrow. Handle unbind and last slot drop. Give the implementation
  a `Debug` representation that omits its attachment.
- [ ] Capture outside-in, rejecting a repeated slot (`"Selected service view cycle"`).
  On each operation run the gates in order, then check all witnesses, owners,
  and weak slots against the captured epochs (`"Selected service binding changed"`).
  Invoke the inspector without a borrow. For a state feed use the actual
  `ServiceMember::State`, then `PublishedState::admit`; repeat checks after
  the possible flush and register at the producer. The incoming arm of `admit`
  already recorded the source scope. Do not use `member_shape` to classify
  local value members as state.
- [ ] `selected_local_metadata_and_feed` checks one marker and the matching
  snapshot, method-only inspection, absent/wrong type `None`, and replacing the
  builder association. `selected_rejects_aba_cycle_and_flush_rebind` replaces A
  with the same pointer and exercises A/B/A and a cyclic view. A flush-triggered
  rebind must return an error with no feed and no retry on B.
- [ ] `later_opaque_gate_can_revoke_earlier_pass` arms the last gate on the
  operation's **final** pass. Earlier gates passed, so metadata runs once, or
  a feed is returned; the next operation rejects. Repeat with a built-in
  `Live` witness changed by the last gate: no inspector call and no feed. Independently
  deny each gate in a three-view chain. `selected_raw_retirement` keeps a direct
  mutable feed and writer across unbind; only selected feeds end. Check that
  facade capture fails closed. Run the global compile checks.

## Task 3: Migrate host ownership and close exact keyed reservations

**Files:** `src/facets/host.rs`, `src/handle.rs`, `src/services/instances.rs`,
`src/services/provider.rs`, `src/context/mod.rs`, `src/consumer.rs`,
`src/handle/selection.rs`. Extend `src/services/instances/tests.rs`,
`src/services/provider/tests.rs`, `src/facets/host/tests.rs`,
`tests/services.rs`, and `tests/preparation.rs`.

**Interfaces:** Use the same provider installation type for public callers and
the host. These are crate-private; `CloseInstance` keeps its current signature.
`OwnedImplementation` converts to `InstallInput::Host`, never to a new root.

```rust
struct OwnedImplementation { implementation: Rc<ServiceImplementation>, producer: ProducerRef }
ServiceSlot::bind_local_owned(&self, value: OwnedImplementation)
enum InstallInput { Standalone(Rc<ServiceImplementation>), Host(OwnedImplementation) }
type DirectoryEffects = Box<dyn FnOnce()>;
type FinishClose = Box<dyn FnOnce() -> Result<(), ChordError>>;
struct ReservedInstall<F = FinishClose> { release: ExactRelease<F>, announce: FinishClose }
type ExactRelease<F> = Rc<dyn Fn(&mut FeedDrain) -> F>;
type OwnedInstaller = Rc<dyn Fn(&str, OwnedImplementation) -> Result<ReservedInstall, ChordError>>;
type OpaqueInstaller = Rc<dyn Fn(&str, Rc<ServiceImplementation>) -> Result<CloseInstance, ChordError>>;
enum ConnectedInstaller { Opaque(OpaqueInstaller), Owned(OwnedInstaller) }
StagedServiceSpawner::connect_owned(&self, installer: OwnedInstaller) -> Result<(), ChordError>
RemoteServiceProvider::provide_owned(&self, service: &Service, input: InstallInput) -> Result<(), ChordError>
RemoteServiceProvider::replace_owned(&self, service: &Service, input: InstallInput) -> Result<(), ChordError>
RemoteServiceProvider::reserve_spawn(&self, service: &Service, key: &str, input: InstallInput) -> Result<ReservedInstall, ChordError>
LocalKeyedServiceRegistry::reserve_spawn(&self, service: &Service, key: &str, input: InstallInput) -> Result<ReservedInstall<DirectoryEffects>, ChordError>
```

`ExactRelease` is a sealed internal operation: calling it detaches the exact
installed entry and appends fences without effects. Calling the returned
effect runs notifications/removers outside borrows. The public `spawn`
adapters reserve, announce, roll back that identity on error, and return their
  existing close type. Local `spawn` runs infallible `DirectoryEffects`; the
host adapter wraps those effects in `Ok(())` for its `OwnedInstaller`. Put the
shared install vocabulary in `handle/selection.rs`, re-export it crate-privately
from `handle.rs`, and use it in both installers in this task.
Keep `OpaqueInstaller` and `ConnectedInstaller` with the spawner in `host.rs`.
Store `Option<ConnectedInstaller>` for connection state and `Rc<StagedInstance>`
rows in its existing instance table. Public `connect` accepts its original
closure; clone only the chosen `Rc` before invoking it.

- [ ] Give cloned singleton provisions a shared record with the implementation
  and one owner parented by `scope.selected_parent()`. Give each staged instance
  its own such owner. Keep `publication_owner` and the keyed `claim_states`
  token as they are. Pass owned implementations through `assemble_providers`,
  `bind_services`, replacement validation, and `cut_over`. Host local singleton
  slots borrow the provision. A local keyed directory entry exposes a `View`
  over an owned binding, not an observer-specific raw `Local` owner.
- [ ] In `services/instances.rs` store a private row alongside each public
  entry: exact identity, `Reserved` or `Live`, and an optional **owning**
  producer token. Create the local keyed slot with a reference to the token,
  then move the owner into the row. Keep public `insert`, `replace`, and
  `remove` as adapters for ordinary entries. Add
  `reserve_replace(&self, entry: Rc<InstanceDirectoryEntry>, owner: Option<ProducerOwner>, into: &mut FeedDrain) -> Result<DirectoryEffects, ChordError>`,
  `publish_reserved(&self, entry: &Rc<InstanceDirectoryEntry>) -> Result<bool, ChordError>`,
  and `detach_exact(&self, entry: &Rc<InstanceDirectoryEntry>, into: &mut FeedDrain) -> DirectoryEffects`.
  Provide the insert-only counterpart `reserve_insert` with the same parameters
  and result as `reserve_replace`. `get` exposes live rows; duplicate checks
  and `matching(&self, address: &ServiceInstanceAddress) -> Option<Rc<InstanceDirectoryEntry>>`
  look at **both** phases. A reservation counts as an occupied
  key. Only the row fences its token, never the parent via a weak reference.
- [ ] In one short edit replace A by reserved B and detach A's observer tasks.
  Use Task 1's `mark_aborted` for their contexts. Return old deactivation and
  wakes as detached effects.
  Finish A's effects and drain **before** publishing B. If
  `is_reserved(&self, entry: &Rc<InstanceDirectoryEntry>) -> bool` is now
  false, skip B's hydration/announcement. `publish_reserved` starts observers
  only for the exact reservation. Snapshot observer/entry lists and recheck
  membership, task identity, and readiness before *each* start. Reset/dispose
  use `detach_all(&self, dispose: bool, into: &mut FeedDrain) -> DirectoryEffects`
  to detach their exact rows and tasks before callbacks. Unsubscribe takes tasks
  and removes the observer before waking. No handler runs under `observers.borrow()`.
- [ ] Migrate `KeyedBindingState::{spawn,update,reset,close}`. Keep
  `max_seen: HashMap<String, u64>` per subscription revision. For a snapshot
  row or spawn, first report `"Keyed service repeated a live generation"` for
  the exact live or reserved generation. Otherwise ignore `generation <= max_seen`;
  record a newer generation **before** reservation, hydration, or callbacks.
  On `Closed`, record `max(old, generation)` even without a matching row.
  Ordinary removal still needs the exact address, even below the watermark.
  State still matches the ordinary row by address. Retain the generation
  evidence until the attempt changes. Task 6 uses it to fence an older row's
  selected owner; it does not remove that ordinary row by the newer address.
- [ ] For the sealed `connect_owned` path, reserve the staged row after key,
  shape, and incoming-claim checks. Register its exact close with `lifecycle.own`
  before calling the built-in installer. Attach its `ExactRelease` before
  announcing. Close detaches both staged and underlying keys, fences both
  owners and all claimed incoming members via `fence_incoming`, then runs the
  effects. Recheck the exact entry and facet after announcement; host death
  during an observer still makes the initiating spawn fail. Roll back only
  that identity and aggregate primary and cleanup errors.
- [ ] Keep the exact-identity replay of public `connect` (`host.rs:638-672`).
  For deferred installs clone the
  installer and `Rc<StagedInstance>` out of their borrows. The invocation
  holds A, **not** a reservation after close. A's lease removes its exact
  occupied row immediately, fences its owner and incoming sources, and runs
  the effects synchronously. When the hook returns, attach its release only
  if the table still contains that `Rc`; otherwise invoke the release once,
  outside borrows, and return its error to the initiating call. Skip vanished
  entries in the replay snapshot. Do not defer an active end or prevent a
  pending A feed from activating in the hook.
- [ ] For fresh `spawn(A)` on an already connected **opaque** spawner
  (`host.rs:708-766`), keep the new owner and claims in the invocation. Clone
  the installer out of its borrow; call it with the key still vacant. After it
  returns, recheck facet/scope liveness and insert A **only if the key is still
  vacant**, with no callback between check and insert. If C occupies it, use
  `"Facet service already has a live instance with key {key}"`. Fence the
  uninserted A and its claimed incoming sources, run A's returned release
  once outside borrows, and aggregate its error with the primary failure.
  On hook error (no returned release), fence only A and return that error.
  No lookup-by-key removal, A lease, or A disposal registration on a lost insert.
  If A was inserted but `lifecycle.own` fails, roll back that exact row.
- [ ] In `services/provider.rs`, each instance owns a registration root
  (`Standalone`) or child (`Host`). `create_instance` listeners capture weak
  instance **and** registration, and subscribe/close and keyed leases use weak
  back-references. Keep implementations and remover lists alive only until
  detached effects finish. At replacement/withdrawal/disposal, move old
  payloads out; commit the new occupancy and collect the old fences before
  any remover, destructor, or notification. A failed pre-commit replacement
  validation leaves A and its feeds live. `ProviderCore::drop` fences *all*
  remaining registrations before removers or drains. Explicit `dispose` does
  that too, retaining ordinary inactive replay and reported errors. Fencing a
  source is not evidence that a plain endpoint got its terminal. Task 4 owns
  that notification. The loopback and endpoint still own real provider clones.
- [ ] Use Task 1's retirement sets for the migrated provisions. Clone
  provisions and slot lists before callback-producing operations. Share the
  facet `service_access` flag by `Rc<Cell<bool>>` for a weak flag witness;
  include the scope root for checked consumer scopes. Wire stopped flags and
  context signals in `HostServiceSlots::observe` and `RemoteServiceBinding::observe`.
  Keep consumer scope ownership of a feed distinct from the producer.
- [ ] `directory_superseded_reservation` deactivates A while reserving B;
  A's callback installs C. Assert `get(k)` and every later ready observer see
  only C, A's context is aborted, and removing A or B cannot close C.
  `staged_end_respawns_same_key` runs for built-in local and remote installers
  with incoming X: from X's `End` respawn the identical key, then call old
  close twice. C remains callable; A's context and ingress stay dead. Cover
  close during deferred announcement and an announcement failure with a
  reentrant successor. Retain the existing exact spawn failure/aggregate cases.
- [ ] `opaque_connect_releases_only_its_invocation`: stage A at `k` before
  connecting, retain its lease and a pending incoming feed. Inside A's hook
  close A, synchronously spawn C at `k`, then activate A's pending feed. Assert
  A's `End` and rejected ingress **before** A's hook returns its release. The
  late release runs once; C remains usable and only C's lease runs C's release.
  Repeat with a failing A release and assert the error comes from `connect`.
- [ ] `fresh_opaque_spawn_loses_to_same_key`: connect an empty spawner. A's
  hook synchronously spawns C at `k`; C's hook returns its exact release.
  Assert nested C succeeds **before** A's hook returns. Outer A reports the
  live-key conflict; A's incoming feed ends and its release runs once. Only C
  occupies `k`, can serve, and accepts its next ingress. Closing C twice runs
  only C's release once. Repeat with a failing A release: both errors reach
  outer A. Record outcomes in the callbacks and assert them after return.
- [ ] `closed_before_first_spawn` starts with an empty external keyed snapshot.
  Deliver `Closed(k,7)`, `Spawned(k,7)`, `Spawned(k,8)`: only 8 starts an
  observer. Repeat `Spawned(k,8)` and assert the existing error with 8 still
  live. A close for another generation must not detach 8. Preserve
  `inactive_later_subscriber_skips_obsolete_spawn_after_reentrant_replace`.
- [ ] `last_provider_handle_releases_stateful_instance`: retain a writer, an
  exact weak metadata probe and a selected feed (internal registration probe
  until Task 6). Drop one of two provider clones: metadata and updates live.
  Drop the last real holder: one terminal, `Weak::upgrade() == None`, and no
  event on a later write. Repeat with an otherwise unreferenced loopback
  transport as the last holder. `host_drop_with_retained_feed` retains only
  the writer and feed, drops the graph without dispose, and checks the marker
  is freed and the feed ends once despite a later write. Exercise the
  graph-drop case on a local provision here; Task 6
  repeats the lifetime checks on a facade. Do not capture owners or markers
  strongly in the probes.
- [ ] `candidate_owns_old_feed` uses a **test caller**, not a new chord feed
  wrapper. During activation the candidate registers `runtime.own` for one
  active and one pending old-producer feed, then registers a disposal that parks
  ahead of their release (`host.rs:308-325`).
  Its listener captures the consumer signal and sink, not the owning handle.
  Check before the baseline send and immediately before each event, including
  `End`; recheck after a callback or yield. On acknowledgement take the pending
  handle out of its cell, check the signal, and activate outside the borrow.
  If activation reenters retirement, drop the returned active handle rather
  than storing it again. Fail activation and park reverse cleanup ahead of the drop.
  Publish from the unchanged old producer and acknowledge the pending snapshot:
  the active callback runs but sends nothing, the pending feed never activates,
  and an independent live consumer gets the original batch. Release cleanup,
  assert the handles dropped silently and the old marker and feed remain live.
  A separate cleanup failure aggregates errors and aborts the affected host.
  Verify unchanged producers on partial reload and Task 1's mixed-member trace
  through host-local views. Run the global compile checks.

## Task 4: Capture projected deliveries at commit and return errors to their caller

**Files:** `src/types.rs`, new `src/types/selection.rs`, `src/services/state.rs`,
`src/services/provider.rs`, new `src/services/provider/projection.rs`,
`src/services/loopback.rs`, `src/services/provider/tests.rs`,
`src/services/state/tests.rs`, `tests/services.rs`, `tests/service_wire.rs`.

**Blocking decision:** In `state.rs:192-241` an earlier source listener for 1
can synchronously publish 2, inspect its result, **then** return `Ok` or
`Err("earlier source")`. `provider.rs:938-958` may consequently never see 1.
`state/feed/tests.rs:239-266` pins precollection and the early error. A shared
mutable writer in two public provider installations can produce this ordering
without a test-only source hook.

| Candidate | C1 before C's baseline turn | Source 2 before the provider's turn for 1 | Failure contract |
| --- | --- | --- | --- |
| Captured records on existing subscribers (proposed) | The nested turn promotes the exact committed C0, then offers C1. | Prepare original 1 and 2 at their source commits. At 2's turn, offer 1 then 2; the resumed turn cannot repeat 1. | Charge active failures to their own open call; inactive failures to activation. Promotion can reach an endpoint skipped by an earlier source error. |
| A direct producer feed per endpoint member (rejected) | Needs the lifecycle baseline and member feed installed together without a flush window. | Precollection orders 1 and 2, including on an earlier source error. | `state/feed.rs:164-188` returns from recursive drain and catches the publisher panic. Nested 2 can falsely succeed. A priority fallible fan-out also changes who can unsubscribe before delivery. |

Obtain a contract for the first candidate's extra callback **and** possible
extra error before implementing this task. The Rust loop and the pinned
[upstream source loop](https://github.com/earendil-works/pi/blob/60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759/packages/chord/src/services/state.ts#L40-L47) stop on the first source failure;
`types.rs:673-679` makes the endpoint publisher synchronous. Under unchanged
reachability there is no way to decide at 2's call whether the unreturned
listener for 1 will allow delivery. Waiting for it deadlocks the stack.
The steps below describe the exact-stream candidate, conditional on that
decision; a stamp-only filter is not a fallback.

**Interfaces:** `types.rs` declares `mod selection;` and publicly re-exports
`SelectedServiceSubscription`, `SelectedProviderUpdate`, and `SelectedProviderListener`.
The trait method takes owned arguments and has no generics:

```rust
type SelectedProviderListener = Rc<dyn Fn(&SelectedProviderUpdate, &Context)>;
RemoteServiceTransport::subscribe_selected(&self, service_id: String, mode: ServiceMode,
	listener: SelectedProviderListener, context: Context)
	-> LocalBoxFuture<Result<SelectedServiceSubscription, ChordError>>
SelectedServiceSubscription::snapshot(&self) -> &ServiceSubscriptionSnapshot
SelectedServiceSubscription::activate(&self) -> Result<(), ChordError>
SelectedServiceSubscription::close(self, context: Option<Context>) -> LocalBoxFuture<Result<(), ChordError>>
SelectedServiceSubscription::into_plain(self) -> ServiceSubscription
SelectedProviderUpdate::as_plain(&self) -> &ServiceProviderUpdate
```

Call the required `subscribe` before moving its future into a boxed async
block; never borrow `self` into the `'static` future. `From<ServiceSubscription>`
and `From<ServiceProviderUpdate>` construct external envelopes. Use the existing
`types.rs:605-610` `SubscriptionClose` alias instead of provider's duplicate.
Use these private interfaces:

```rust
struct LifecycleStamp { stream: Rc<()>, serial: u64 }
struct LocalOrigin { implementation: Weak<ServiceImplementation>, producer: ProducerRef }
struct CapturedSnapshot { plain: ServiceSubscriptionSnapshot, local: Option<SnapshotOrigins> }
struct SnapshotOrigins { singleton: Option<LifecycleStamp>, rows: Vec<LocalOrigin> }
pub struct SelectedProviderUpdate { plain: ServiceProviderUpdate, local: Option<EventOrigin> }
struct EventOrigin { singleton: Option<LifecycleStamp>, producer: Option<LocalOrigin> }
type Activate = Box<dyn Fn() -> Result<(), ChordError>>;
SelectedServiceSubscription::into_parts(self) -> (CapturedSnapshot, Activate, SubscriptionClose)
struct ProviderReceipt { initial: CapturedSnapshot, activate: Activate, unlink: Unsubscribe }
RemoteServiceProvider::open_projected(&self, id: &str, mode: ServiceMode,
	listener: SelectedProviderListener) -> Result<ProviderReceipt, ChordError>
ProviderReceipt::into_selected(self) -> SelectedServiceSubscription
PublishedState::subscribe_provider_member(&self, route: Rc<ProviderMember>) -> Unsubscribe
ProviderMember::capture(self: &Rc<Self>, batch: &StatePublication, context: &Context) -> PreparedMember
PreparedMember::deliver(&self, batch: &StatePublication, context: &Context) -> Result<(), ChordError>
PreparedMember::finish_unreported(&self) -> Result<(), ChordError>
Projection::capture(&self, notice: Rc<Notice>) -> Rc<Offer>
Projection::offer_through(&self, target: &Rc<Offer>)
```

`SelectedProviderUpdate` is public with private fields. Keep witness types
and `Activate` crate-private in `types/selection.rs`, re-exported internally by
`types.rs`. `local: None` means external, including for an empty snapshot.
For a local snapshot collect `(row, origin)` together in the existing sorted
order, then unzip. Only removal has no event producer. Local singleton State
carries its install stamp, not a new serial. Use `into_parts` for `into_plain`;
give provider and consumer crate-private constructors/readers. Omit witnesses
from public constructors, `Debug`, and wire types.

### Record an offer before the first callback

- [ ] Keep ordinary and projected entries in **one** `Registration.subscribers`
  list. Ordinary `subscribe`, ordinary buffer replay, `is_current_spawn`, and
  ordinary listener/error order stay at their existing turns. Loopback's
  `subscribe_selected` uses `open_projected(...).map(ProviderReceipt::into_selected)`.
  Wrap the provider's exact synchronous `unlink` in a ready close future only
  at the transport boundary. The endpoint uses the same receipt directly.
- [ ] After `publish_pending`, recheck live provider, exact registration, mode,
  occupancy and parent authority. Pair current published baselines with their
  weak origins, seed the projection, and insert the subscriber in one
  callback-free step (`provider.rs:439-469,752-813`). If B replaced A during
  the flush, both data and provenance identify B. Keep empty keyed snapshots.
- [ ] At the singleton occupancy edit, assign the registration's stream and
  checked increasing serial. Reserve its final serial for terminal removal;
  refuse further installations before overflow. At announced replacement, keyed
  install and each removal capture the immutable `Notice` (envelope and
  original delivery `Context`) and exact projected audience before removers,
  destructor, wake, announcement callback, or feed drain. A sealed reservation
  must have its baseline in custody before it can emit State. Never resnapshot
  a pending notice. A silent `provide` advances identity but emits nothing.
  For an old receipt after withdrawal, keep its original plain State call and
  error at delivery even though the silent installation has no announced
  baseline. It cannot grant selection. Only `replace` or resubscription
  resumes its exact stream; do not manufacture an error-free `Replaced`.
- [ ] In `state.rs`, represent a registered source listener as an ordinary
  callback or a sealed `ProviderMember` in the **existing** source list.
  `create_instance` installs one route per state member, with weak registration
  and instance, exact address, and member name. In `services/provider.rs`,
  re-export `ProviderMember` and `PreparedMember` from `mod projection` with
  visibility `pub(in crate::services)` on their definitions and re-exports.
  Use the same visibility for the cross-module member methods. Expose
  `open_projected`, `ProviderReceipt`, and `into_selected` to `services::loopback`;
  only provider needs direct access to the receipt's fields.
  Keep the raw `source_subscribe` test adapters and plain callback arm under
  `cfg(test)` if the migrated production listener has no other caller.
  At both source commits, collect all original feeds and copy the source list.
  Release the state borrow. Before any user call, `capture` all provider routes
  from that list, including both mounts of a shared writer. Retain the feed
  drain and incoming delivery guard through dispatch. Do not call `admit`,
  take a fresh snapshot, or invoke a hook under the lock.
- [ ] A prepared member keeps its original source-list position. At that turn
  run the ordinary `emit` walk, interleaving the corresponding projected
  offers at their subscriber positions. A projected subscriber admitted
  *after* source commit has no offer for that batch; its initial snapshot
  already includes it. An exact offer for an exposed producer predates its
  retirement even when the current ordinary route skips inactive instances.
  Conversely, a weak route that is dead or detached *at capture* has no
  projected offers. `deliver` still applies ordinary liveness and fan-out
  rules at its own turn, including when no projected subscribers exist.
- [ ] `Notice` holds immutable data shared by its offers. A projected
  subscriber owns **one deque**, not a service history table. An `Offer` is
  one entry for that recipient and committing frame. The frame retains its
  outcome; an offer has no owning reference back to the frame, subscriber,
  or implementation. On a normal turn, `offer_through` advances to that
  exact entry. A nested C State must first offer its
  pending C0, then C1. An exact removal **even before a successor exists**,
  or a superseding install, can cancel an unoffered baseline. Cancel just
  that identity's unseen segment for that recipient. Never skip pre-removal
  State of an exposed producer. Send the exact keyed close even when its spawn was never exposed.
  Preserve the current later-observer skip of an obsolete keyed spawn.
- [ ] For an inactive recipient, accepting an offer transfers the immutable
  item to receipt-owned replay in that deque. The originating call owes no
  subsequent listener error. Activation owns the accepted replay prefix and
  its errors; initial data and buffered history survive producer death. For
  live offers, take **only the head** and mark its identity exposed before
  entering its publisher outside borrows. Leave even a replay suffix in the
  subscriber, accessible to nested work, not in a detached iterator.
  Recheck the exact target after each callback. Never borrow across a call,
  drop a listener/context under a borrow, or use a `draining` guard to return
  success to a nested publisher.
- [ ] Catch publisher panics as `call_listener` does (`provider.rs:969-976`).
  Write the result into **that item's** outcome. The originating operation
  consumes its results exactly once, in source and subscriber position, using
  the existing per-provider aggregation. Promoting a predecessor never charges
  its error to the helper. Under the *conditional* exact-stream contract,
  call `finish_unreported` on prepared members bypassed by early failure or
  retirement. It offers any outstanding items and takes errors not yet
  returned by `deliver`, including already-promoted ones. Combine those
  failures with the originating frame's failure before returning.
  Do not run skipped ordinary source or value listeners, or change incoming
  `Accepted { sequence, delivery }` to `Rejected`. A publisher that throws
  after accepting data gets no retry or guarantee about its external effects.
  This early-exit step is precisely the blocked compatibility decision.

### Settle termination and reserve endpoint IDs

- [ ] `provider.rs:517-563,660-689`: capture disposal's actual terminal notices
  and fence every affected installation first. Then, from each projected
  subscriber's deque, finish outstanding offers through its last committed
  terminal **even if the registration is already empty**. Only then close the
  active subscriber or seal the inactive receipt for replay. Do not create a
  second terminal, clear an inactive receipt's history, or wait on an already
  entered listener. A failure of an outer `withdraw` or exact keyed close
  stays on that call's offer. `dispose` reports only its own failures. Explicit
  unsubscribe cancels unentered offers, including a pending terminal. On
  explicit unlink mark the entry cancelled before releasing detached payloads.
- [ ] In `RemoteServiceEndpoint::invoke` (`provider.rs:1032-1119`) insert
  `(id, Rc<EndpointEntry>)` in the endpoint's **existing table before** the
  provider call. Presence reserves the ID. The entry holds an optional
  synchronous `unlink`. The listener uses weak table/entry references and
  verifies exact membership and endpoint liveness before calling the plain
  publisher; release the borrow first. After `open_projected` returns, match
  the same reservation. On loss, invoke the returned unlink once and fail.
  On success deposit unlink before calling the separate `activate` action.
  Match again after activation; failure removes/unlinks only that exact entry.
  On provider open error release just the matching reservation. Never assume
  that dropping an arbitrary close future ran its cleanup.
- [ ] Unsubscribe takes the exact entry even while opening; dispose marks the
  endpoint closed and takes all entries before running unlinks. An opening
  invocation still owns its not-yet-returned receipt and must unlink it on
  return. Unsubscribe may release the ID for reuse; the obsolete opener cannot
  publish for, overwrite, or unlink its successor.

### Pin the source traces in CI after the decision

- [ ] `endpoint_projects_committed_singleton_order`: ordinary S1 precedes the
  endpoint. S1's `Replaced(B)` calls `replace(C)`; **S1's nested `Replaced(C)`**
  publishes C1. Assert C0 then C1 with original ops/contexts at publisher
  entry, before C1's `publish` returns; no trailing B or duplicate C0.
  Repeat over outer `Unavailable`. In a separate A1 interrupt, collect A1
  before replacing A: the exposed endpoint gets A1 before C0, never as C1.
  Exercise nested keyed first State inside `Spawned`; its baseline precedes it.
- [ ] `projection_errors_belong_to_original_calls`: promote C0 from C1's
  turn. Panic independently at C0 and C1 and with both markers. `replace(C)`
  gets only the C0 error; nested `publish(C1)` gets only the C1 error before
  S1 resumes. S1 records each result without rethrowing it. Also reenter from
  the endpoint publisher **after accepting C0 but before returning** and fail
  C1. Assert the nested result inside that callback. Repeat the source error
  case with incoming ingress: `Accepted` carries the failing delivery.
  Record errors outside caught callbacks. This tests attempted publisher
  entry, not successful handoff after a panic. For a receiver test, accept
  each frame before reentry; on ambiguous handoff the adapter must invalidate
  the receiver and obtain a new baseline before trusting another delta.
- [ ] `source_predecessor_precedes_nested_state`: an earlier mutable source
  listener publishes 2 while handling 1. Use distinct incremental ops and
  contexts. Verify publisher entry `[1, 2]`, exact ops, and one error per
  failing revision on its own call; record the nested result inside the
  earlier listener without propagating it. Check no value callback for a
  failed publication. For the **decision oracle**, let the earlier listener
  now return `Err("earlier source")` for 1 after recording 2. Record reachability
  and both results also when the endpoint panics on 1: legacy skips that
  endpoint turn; exact projection calls it and adds its failure to 1.
  Repeat with an ordinary value observer on a projected loopback facade and
  record when it sees 1 relative to the earlier source's return. Document
  the observable compatibility difference as well as the error. Record the
  analogous post-commit retirement of an incoming source. Keep
  `nested_state_publish_preserves_synchronous_source_barrier`,
  `nested_reentrant_spawn_failure_returns_err_synchronously_and_rolls_back_successor`,
  and `source_reentry_and_failure_preserve_collected_feed_history` unchanged.
- [ ] `replay_reentry_preserves_error_owner`: an inactive receipt has already
  accepted 1 and 2. During activation its callback for 1 publishes 3. The
  publisher enters for 2 before 3. Fail on both: only the 3 marker reaches
  nested `publish(3)` and only the 2 marker reaches `activate`. Replay never
  reports to the calls for 1 or 2, which already returned.
- [ ] `silent_provide_needs_new_baseline`: withdraw A with an active endpoint,
  then `provide(B)`. The old receipt gets no replacement. Make its publisher
  reject B1 and assert that `publish(B1)` gets that error synchronously.
  The old selection remains vacant. A new receipt sees B at 1; an announced
  replacement can hydrate the old receipt. Check selected access in Task 6.
- [ ] `nested_dispose_settles_committed_terminal`: S1 calls `provider.dispose()`
  from outer `Unavailable`, then separately from the last keyed `Closed`.
  Active S2's publisher sees exactly one terminal before nested dispose
  returns. If S2 panics, only the originating withdraw/close fails. An
  inactive projected S2 replays history then terminal on activation; its
  error belongs to activation. In a control S1 explicitly unlinks S2 first:
  no terminal callback. Task 6 checks the actual default facade and feed.
- [ ] `endpoint_id_owned_across_flush`: arrange a dirty mutable member and
  an already active listener. During A's subscribe flush, dispose *only the
  endpoint*; the provider stays live. Outer open fails, zero provider entries
  for that ID remain, and a later write never calls A's publisher. Repeat
  with a nested open for service B using A's ID: nested duplicate fails,
  only A succeeds, and B writes never publish there. Finally unsubscribe the
  opening A and open B during the flush. Only B succeeds; the late A receipt
  unlinks once, does not remove B, and sends no A update. Close B and count
  zero remaining entries. Use an internal exact-subscriber probe for unlink.
- [ ] `transport_selected_is_public` in the **integration** crate uses
  `Rc<dyn RemoteServiceTransport>` for both loopback and an implementation with
  only the original two methods. Inspect `.snapshot()`, enqueue an update,
  activate, inspect `update.as_plain()` and context, await `.close(None)`, and
  assert no later notification. Open again and exercise `.into_plain()` and
  its original activate/close fields. The existing `crates/client/src/client.rs`
  (workspace-relative path) must compile unmodified.
- [ ] `inactive_history_keeps_exact_weak_identity` captures weak A/B/C producer
  references when installed. A pending subscription receives initial A plus
  replacements B and C. Compare weak identities/stamps and captured **plain
  values** on replay. With no other implementation or marker holders, A/B
  probes do not upgrade and owner checks reject; C was not substituted.
  Do not inspect retired A/B metadata. Task 6 exercises public selection on C.
- [ ] `subscribe_flush_revoked` withdraws/disposes from a flush listener;
  assert error and no appended subscriber. Repeat with a valid replacement:
  the initial snapshot and stamp both identify B. `metadata_does_not_enter_wire`
  compares plain snapshot/catalogue JSON and the state-codec encoded update
  JSON with and without attachments, with fresh codec tables. Run the global
  compile checks, including `pi-client`.

## Task 5: Keep subscription custody across reentrant starts and closes

**Files:** `src/consumer.rs`, `src/consumer/tests.rs`, new `src/consumer/custody.rs`
and its `tests.rs`, `src/handle.rs`, `src/services/instances.rs`, and `tests/services.rs`.
Use Task 4's `into_parts` and plain projections. Facade selection stays disabled until Task 6.

**Interfaces:** Declare `mod custody;` in `consumer.rs` and remove `StoredStart`.
Keep `BindingOwner`, `OrdinaryHold`, and `begin_dispose` in `consumer.rs`.
Expose the job and attempt operations from `custody.rs` to their parent with
`pub(super)`; `Receipt` stays private there. Only `OrdinaryHold` and
`ServiceView::keeping` cross into `handle.rs`, crate-privately.

```rust
type Outcome = Result<(), ChordError>;
enum Receipt { Awaiting, Held(SubscriptionClose), Retired(Option<Context>) }
struct BindingOwner { core: Rc<BindingCore>, selected: ProducerOwner }
#[derive(Clone)]
struct OrdinaryHold(Rc<BindingCore>);
ServiceView::keeping(&self, hold: OrdinaryHold) -> Self
struct Attempt { /* selected child, receipt, optional resulting close job */ }
struct PollDomain { depth: Cell<usize> }
struct Job { /* Pending(future), Polling, or Done(Outcome); waiting wakers */ }
Job::new(domain: Rc<PollDomain>, work: LocalBoxFuture<Outcome>) -> Rc<Self>
Job::join(self: &Rc<Self>) -> LocalBoxFuture<Outcome>
Job::drive_once(self: &Rc<Self>)
Attempt::receive(&self, close: SubscriptionClose) -> Option<Rc<Job>>
Attempt::take_close(&self, context: Option<Context>) -> Option<Rc<Job>>
enum Leaf { Open, Close }
Cleanup::track(&self, attempt: &Rc<Attempt>, kind: Leaf, job: Rc<Job>)
Cleanup::join_retired(self: Rc<Self>) -> LocalBoxFuture<Outcome>
enum DisposeMode { Join, Handoff }
BindingCore::begin_dispose(&self, context: &Context, mode: DisposeMode)
```

### Keep ordinary views alive

- [ ] Make `RemoteServiceBinding(Rc<BindingOwner>)`. Create its selected root
  before the core; the core holds only its `ProducerRef`. `BindingOwner::drop`
  fences that root before releasing any fields. Keep the ordinary `bound`, `active`, and
  `disposed` gates, replica, and subscription live for a real ordinary holder.
  Public readiness/rebind futures also hold the core, not `BindingOwner`.
  Explicit disposal is still a whole-binding operation.
- [ ] Cache a singleton `ServiceView` **template** with `ordinary: None`, its
  existing identity, and a gate with `Weak<BindingCore>`. `use_service` returns
  `template.keeping(OrdinaryHold(core.clone()))`: same slot, witnesses, and
  identity, `ordinary: Some(hold)`. The core owns the strong transport. Cached
  facade and member closures use a weak transport for invocation and a weak
  core for `assert_handle_access`, including the caller's gate
  (`consumer.rs:376-394,618-646,1011-1019`). Keyed observer wrappers
  stored in the directory use a weak core and hand a held view to the
  caller; the returned stop can hold the ordinary core. Never cache a held copy.
  `ServiceView::call` clones its hold into the returned future. `ServiceView::state`
  carries the hold in `StateMemberView` (a private `Vec<OrdinaryHold>`); when
  unwrapping an inner view, keep its holds and add the outer one. Preserve
  ordinary member resolution and gate order. Retain any ordinary holds in the
  returned state unsubscribe, not in the registered listener. A feed has no ordinary hold.

### Transfer each receipt once

- [ ] The core owns one `Rc<Cleanup>` with the detached open/close list and
  one shared poll domain. Each revision holds its `Rc<Attempt>` and start
  job **side by side**; keep Task 3's keyed watermarks with that attempt.
  The open job owns its attempt and issued transport future, never its own
  job, core, or cleanup list. Stored transitions use weak core, state, and
  cleanup references, with no core upgrade across an await. Listeners use weak
  core, state, and attempt references. A close job owns just the close action,
  context, and poll domain. Jobs needing to register a late close use
  `Weak<Cleanup>`; each driver holds the cleanup owner while polling. Register
  detached jobs once by identity. The attempt may retain its close result/job
  for the initiating caller; it never owns its open job.
- [ ] `Job::join` borrows only to take a pending future for **one poll** or
  clone a settled result. Register waiters and poll, store, and wake outside
  callback-sensitive borrows. A `Polling` job registers the nested waiter and
  returns `Pending`; it is not a completed empty slot. Restore a pending future
  or outcome only in that *same* job. Poll the work with a safe std `Wake`
  relay backed by `Arc<Mutex<...>>` holding waiter wakers, not the local job.
  Relay a transport wake to all registered waiters outside the lock; defer a
  wake during polling until the job has stored its pending future or result.
  Dropping a waiter removes only its own registration. This lets a second
  waiter finish even if the first is cancelled. For **every** poll of work,
  including eager polls, enter the binding's `PollDomain` with a stack guard
  that increments `depth` and restores it on return or unwind. Cover open and
  close factories, their future polls, transition polls, and dispatch of
  detached effects. Hold no borrow across them. The domain stores no job or core.
- [ ] Publish the attempt and its job before the transport open can call out.
  On receipt, deposit its close before `yield_once`, hydration, or activation;
  keep snapshot and activate local to the start. `receive` changes `Awaiting`
  to `Held`, or returns a close job with the saved retirement context.
  `take_close` marks the receipt `Retired` on the first take and returns a
  job only for `Held`. Repeat takes neither overwrite the context nor close twice.
  Track each returned close **before** invoking its opaque factory. Even if
  the weak core is gone, transfer a retired receipt through its attempt;
  never activate it. An open job does not await a close job. At every
  return from hydration, observer delivery, activation, reporter, or await,
  check the current attempt **and** binding mode/liveness before writing.
  On startup error detach any rows/installation still owned by that attempt;
  register its close once. `ready` or the initiating transition joins that
  attempt's close separately so it can report both failures.
  Retiring the receipt is not a revision change: the start job still supplies
  the error to `ready` if its revision remains current.
- [ ] On the first poll of `rebind`/`dispose`, record the initiating transition
  and all affected new revisions, take the old attempts/jobs/closes, and
  detach old facade state and directory rows **for the whole set** before
  any callback. Clone the member list and use `clear_into` on the old replica
  slots and `detach_all` on keyed directories with one batch. Never resume
  clearing by looking up a mutable current slot. `begin_dispose` sets
  `disposed` once and tracks every issued open and obtained close before
  dispatching detached effects. In `Handoff` mode give each newly obtained
  close one eager poll outside borrows: built-in closes unlink synchronously.
  Skip a `Polling` job and never wait here. In `Join` mode the outside driver
  does the polling. A rebind stores its transition job before dispatch.
  Transitions wait on exact leaf jobs and start only registered current
  attempts; no transition owns hidden transport work. Restart only for the exact
  transition and attempt. Keep a binding transition identity separate from
  the readiness counter (acquiring another service bumps the latter).
  Wake ready waiters on a readiness change. The caller-owned `ready` and
  `rebind` futures also drive detached leaves, including closes from their
  late receipts. Keep those outcomes with the owning attempt or stop reporter.
  `ready` joins its tagged current jobs, respects cancellation and disposal,
  and retries changed readiness **before propagating old results**.
  A superseded transition still returns its own close errors to its caller.
- [ ] Split the directory stop with
  `observe_split(&self, handler: KeyedServiceHandler) -> Result<Box<dyn Fn() -> DirectoryEffects>, ChordError>`.
  The outer closure removes the observer and marks its contexts aborted;
  the inner closure wakes them. Public `observe` composes both. At last
  observer stop detach that exact keyed binding and its attempt before waking
  anyone. A nested observer gets a new binding. Eagerly drive cleanup once
  from synchronous `on_empty`. Keep pending work for `ready`, `rebind`, or
  `dispose`, even after the keyed binding leaves its map.
  Report an unawaited stop's eventual close error once via `on_error`, not as
  the next observer's startup error.

### Join from outside the binding's work

- [ ] At the **public `RemoteServiceBinding::dispose` entry**, test this
  binding's poll depth *before* constructing the returned future. An inside
  call returns a weak-core handoff future. On first poll it uses `Handoff`
  if needed and returns `Ok(())` without joining **any** same-binding job.
  This excludes both the current open or close and any dependent transition. It holds
  no strong cleanup owner that could point back to the calling job. Check the
  domain at public poll entry too, before the already-disposed branch or any
  join, so a previously constructed disposal driven inside work cannot await
  its driver. The acknowledgement is not a cleanup result. Defer even unrelated
  jobs to the outside driver rather than infer dependencies of opaque futures.
- [ ] A close that delegates its disposal acknowledgement must call
  `binding.dispose(ctx)` **inside its active poll** and pass the returned
  `LocalBoxFuture<Outcome>` to the helper. Bind `Handoff` at construction:
  polling it later at depth zero cannot turn it into `Join`. Passing a
  binding or a closure that calls `dispose` later does not carry that mode.
  A helper that first creates disposal after the close poll returns can join
  the very close waiting for it. The binding cannot detect that dependency.
  The native owner drives a separate outside `Join` that no close awaits.
- [ ] An outside call returns a `'static` future that owns `Rc<BindingCore>`
  **at construction**, independently of the public handles. On first poll
  it uses `Join` and retains that ordinary core and its `Rc<Cleanup>`
  through completion. Never store this future as a job. `join_retired`
  drives just the detached leaves outside borrows, even if disposal has
  already begun. Wake joiners when membership changes. Poll each leaf at
  most once per outer poll. Rescan for new leaves: the last open may add a
  close in that same poll. Finish only when every issued open has settled
  and every resulting close has finished. Ignore obsolete
  startup failures; count each physical close outcome once in the disposal
  result. Keep the in-progress disposal's aggregate on `Cleanup` (data, not
  a future) so cancellation or concurrent joins cannot lose or double-count
  close errors. Release settled entries after recording the outcome; initiating
  waiters retain their exact result. No stored job joins the entire list.
  Dropping one waiter does not cancel a job with a remaining owner.
- [ ] In `BindingCore::drop` detach any remaining receipts without upgrading
  the dying core. Make one bounded pass over issued work and newly available
  close actions; do not start new subscriptions. This unlinks a ready loopback
  subscriber at the last **ordinary** holder. Without an independently driven
  disposal, a connected legacy transport can leak a listener or subscription
  on a pending open **or** close. An open error has no receipt: the transport
  must release its provisional allocation. Document these limits on `dispose`;
  the future native owner must retain and drive its outside disposal through completion.

### Check the ownership boundaries

- [ ] `close_in_receipt_yield_window` polls a successful singleton open up to
  the built-in yield, then rebinds false. `close_after_late_receipt` rebinds
  while a keyed or singleton open is pending. Count opens, activations, close
  calls **and completions** in a manual external transport whose close yields.
  Expect no activation of the obsolete attempt and exactly one completed
  close per receipt. Last-observer stop then `ready`/dispose drains a yielding
  close after the keyed row was removed. Cancel one waiter and drive another.
- [ ] `disposal_owns_issued_open_after_last_handle`: model
  [pi-client's subscribe path](../../../crates/client/src/client.rs)
  at lines 593-635, 729-748, and 1027-1059. The external transport installs a
  listener and records a subscribe send, then withholds the receipt. Keep it
  connected. With no `ready` waiter, obtain `done = binding.dispose(ctx)`,
  drop the returned view and the last public binding, then poll `done`: pending.
  Release the receipt. Assert zero activations, listener removed, exactly one
  unsubscribe sent, and `done` still pending until the unsubscribe reply.
  Release that reply; assert one completed close and `Ok(())`. Also use a
  synchronous close to show that even this case needs the late open driven.
- [ ] `close_awaits_nested_dispose`: during outer disposal have J's opaque
  close future **await** `binding.dispose(ctx)`, record its handoff result,
  then yield once before completing. The first outer poll is pending; a later
  poll completes with J's result once and one physical close. Repeat with a
  failing close and a rebind transition already waiting on J: the nested call
  never joins either, and the outside caller sees the failure. Use a weak test
  hook or take-once capture so the probe does not own the binding in a cycle.
  Keep `readiness_and_disposal_settle_through_slow_subscribe_boundaries`.
- [ ] `delegated_handoff_keeps_construction_mode`: J's active poll creates
  the handoff, sends that future to a manual helper and waits for its ack.
  After the poll returns, drive the helper at depth zero: `Ready(Ok(()))`
  even though J is pending. Release J; only the independent outside `Join`
  returns J's physical failure, once. Control: pass only the binding and
  first create disposal in the helper at depth zero; one poll is `Pending`,
  not an acknowledgement. Break the artificial dependency explicitly and
  finish the outside join. No hanging test or general deadlock claim.
- [ ] `returned_views_keep_ordinary_access` uses a ready standalone loopback
  binding and a real provider. Check `same_handle` on two returned views,
  then drop the last binding handle. Call a method and publish a change: the
  retained state view reads it. Drop all service views, publish again, and
  read it through the state view alone. In `src/consumer/tests.rs` verify a
  weak core probe expires after the last hold. Wrap the loopback listener to
  count deliveries, returning its receipt unchanged: a later write must not
  call that listener. Keep
  `host_drop_with_external_binding_retires_scope_and_fences_external_access`:
  the returned handle reaches the host's original `"during dead"` gate.
  Task 6 adds the selected-feed assertions to this same trace.
- [ ] `stale_start_cannot_settle_successor` overlaps two `ready` waiters, an
  old failing start, and a live newer success. Neither pending nor settled old
  results can replace the new job. `startup_custody_at_callbacks` exercises
  singleton hydration, keyed notification, activation failure, and reentry
  from close itself: close only the initiating attempt and keep successor
  updates live. Have A's external close yield and then fail; its initiator
  gets that error, C still reports ready. If A also failed initial validation,
  assert both errors. Require the existing validation/reporting cases as well.
  Run the global compile checks.

## Task 6: Admit only from the winning facade installation

**Files:** `src/consumer.rs`, `src/handle/selection.rs`, `src/types/selection.rs`,
`src/services/instances.rs` and sibling tests; `tests/services.rs` and
`tests/preparation.rs`, plus `tests/service_wire.rs`. This task replaces Task 2's
facade rejection.

**Interfaces:** Define `FacadeSelection` in `consumer.rs` and capture the
whole facade boundary there. Its transport origin is private.

```rust
struct Installation { owner: ProducerOwner, local: Option<LocalOrigin> }
enum InstallState { Vacant, Installing(Installation), Ready(Installation), Quarantined }
struct FacadeSelection { /* exact attempt, installation ref, gates/witnesses, optional origin */ }
RemoteFacade::capture_selection(&self) -> Result<FacadeSelection, ChordError>
RemoteFacade::admit_selected_state(self: &Rc<Self>, captured: &FacadeSelection,
	member: &str, capacity: NonZeroUsize) -> Result<PendingStateFeed, ChordError>
LocalOrigin::upgrade_live(&self) -> Result<Rc<ServiceImplementation>, ChordError>
```

- [ ] Parent singleton installations by the attempt owner under Task 5's
  selected binding root. A dead root prevents all later selected access but
  must not stop ordinary replica updates, replacements, or calls. For a keyed
  service create a row owner under the attempt and parent the facade installation by
  that row; move the row owner into Task 3's reservation. Selection requires
  the exact live row. Pass actual bound, disposed, and active flags into
  facade construction alongside the binding's opaque gate. Add their
  callback-free witnesses to Task 2's path. Reject incomplete,
  quarantined, unbound, superseded, or retired installations before inspecting
  metadata or state. `Ready` with a local origin upgrades **only** that producer,
  reads its optional attachment, and admits from the exact `PublishedState`.
  `Ready` without an origin exposes `None` and admits from the described, hydrated
  `MemberSlot` replica. Never fall back from a dead `Some` to a replica.
  After tentative admission repeat checks, then register with facade and
  source owner chains, including any incoming source scope. No strong producer
  escapes in a feed or returned selected handle.
- [ ] Consume Task 4's **ordered offers**, including promoted C0 before C1.
  Seed each local singleton attempt's stream, last lifecycle serial, and
  producer from its initial snapshot. Check attempt and stream on all events.
  Record a newer lifecycle serial before fencing, validation, or callbacks;
  ignore duplicate/older lifecycle serials. State never advances lifecycle
  order. In a ready installation require its exact origin and stamp. A future
  stamp without its announced baseline is a projection failure: report it and
  deny selection rather than ignoring the first State. In `Vacant`, even
  State from silent `provide` cannot grant access. Keep its ordinary delivery
  result. Reject missing local witnesses.
  Historical A/B can hydrate without upgrading their producers. Preserve replay
  through live C or terminal unavailability. External data has only receipt
  order and the existing address/sequence checks.
- [ ] On a current replacement publish `Installing` with a fresh owner and fence
  the previous owner before **any** address/member validation, including the
  early rejection in the singleton listener. A per-facade `Rc<()>` changes
  on every install or clear, including transitions to `Vacant`. Keep it and
  the initiating attempt as the operation ticket through all returns. Check it
  before and after each hydration/clear that can deliver callbacks, before
  the next member, and before `Ready`. Validate a complete member set against
  the last complete required shape and existing kind pins; reject duplicate
  or missing members, wrong kinds/addresses and invalid base batches.
  Keep ordinary reports and partial-replica behavior. If the ticket still
  owns the install, an error fences it and leaves `Quarantined`. `State` can
  never transition to `Ready`; a complete valid snapshot is required. If C
  supersedes B inside old delivery or its reporter, B cannot clear or roll
  C back. If external State arrives while its baseline is still installing,
  preserve ordinary delivery but mark this ticket ineligible for selected
  completion. A later complete snapshot can recover. For a keyed service
  look up a matching reserved row as well as a live row for this check.
  Extend the value in Task 3's **same per-key map** to
  `KeyEvidence { lifecycle: Option<u64>, highest_addressed: u64 }`. Keep
  the lifecycle watermark for ordinary spawn/close handling. The highest
  addressed generation, including from State, is a lower bound for selection,
  not evidence of a complete baseline. When it advances, fence any strictly
  older live **or reserved** selected owner for that key before callbacks.
  `InstanceDirectory::fence_selected_before(&self, key: &str, generation: u64, into: &mut FeedDrain)`
  acts on the private row's owner only. Do not detach the ordinary row, cancel
  its observer by a different address, or abort an unrelated key. A resumed
  older reservation cannot become selectable. If an ordinary baseline below
  this lower bound arrives later, fence its row before exposing the view.
  A State-only high point does not bar a matching complete snapshot; a close
  at that generation does. An exact later close still
  performs ordinary removal once. Older or equal evidence cannot fence 8
  by mistake; an exact close of 8 still retires 8.
- [ ] `older_replace_cannot_end_nested_successor`: subscribe active S1 before
  S2's loopback binding. On outer B at S1, call `replace(C)`; **after that call
  returns, still inside S1**, use S2's stable view to inspect C and admit and
  activate its feed. Also run this with C1 published from S1's nested C
  callback: admit directly from live C at 1. Return to outer B delivery.
  Publish C again: same marker, next original batch, no `End`. Repeat for `withdraw(A)` where S1 calls
  `replace(B)` during `Unavailable`. Also prove a delayed A State cannot clear
  B at S2 even when its sequence fits.
- [ ] `endpoint_default_facade_keeps_c_feed`: put S2 behind a real
  `RemoteServiceEndpoint` and an adapter implementing **only** ordinary
  `RemoteServiceTransport::{invoke,subscribe}`. Use actual subscribe and
  unsubscribe control calls and one encoder/decoder pair per subscription.
  Stage pre-reply updates until the initial snapshot seeds the codecs,
  then replay in order on activation. Accept each frame into ordered output
  before reentry, release codec borrows before any listener, and finish one
  receiver frame before applying the next. The synchronous error being tested
  is the publisher's, not an acknowledgement from an external receiver.
  S1 handles `Replaced(B)` by replacing B with C. **Inside S1's nested
  `Replaced(C)` callback** publish C1, an incremental op on a nonempty path.
  Assert at the publisher and receiver: original C0 base, then C1 exactly
  once. After nested `replace(C)` returns, still inside outer S1, admit
  and activate S2's feed: attachment `None`, snapshot at **1** with C1's
  value. Let outer B resume, then publish C2 on the same path. The *same*
  feed gets C2 with no `End` or gap report. In the dictionary control publish
  C2 *before* outer B resumes: C1 encodes an inline path, C2 defines ID 0,
  and C3 after unwinding uses that ID without another definition
  (`tests/service_wire.rs:180-231`; `src/delta/codec.rs:60-79`).
  Repeat across outer `Unavailable` and interrupted A State;
  an exposed A1 goes before C0, never into C's feed. No local witness
  arrives at the receiver. Complete `silent_provide_needs_new_baseline` on
  the default facade: no selection after withdrawal and unannounced B1; a
  valid `replace` or fresh receipt grants the correct base again.
- [ ] `endpoint_default_terminal_during_dispose`: keep a selected default
  facade and an active feed at S2. During withdrawal S1 disposes the provider
  from `Unavailable`; during last-key close repeat from `Closed(k,g)`. Observe
  one `End(Retired)` and rejection before S2's selection closure **inside S1
  after nested disposal returns**. No rebind or second close. Repeat with a
  pending feed (activate later), and with a still-live unrelated provider as
  control. Exercise Task 4's `[1, 2]` early-source-listener trace through
  this adapter with a feed admitted at 0: both batches, no gap or `End`.
- [ ] `source_collection_precedes_reentrant_retirement` starts with two active
  subscribers and an already-admitted S2 feed. S1 replaces the producer in
  A's State delivery. Assert A's original batch/context before exactly one
  terminal at S2. In a separate same-producer callback admit at S2 while its
  ordinary value lags: assert the source baseline, then nested original
  publication order. A flush that rebinds the facade rejects tentative
  admission. `retired_snapshot_replay_reaches_c` drives the real binding
  from historical initial A through B to C; `ready` succeeds, only live C
  yields its public marker/source baseline. Pair this with Task 4's weak probe.
- [ ] `bad_replacement_quarantines_active_and_pending`: give external A both
  feeds with accepted history. Send malformed B (separate wrong-address,
  missing/duplicate-member, kind and invalid-second-base cases), then plausible
  `State(n+1)`. Assert the same ordinary reports as in
  `singleton_listeners_report_and_swallow_update_contract_breaks` (and the
  base-batch error), A history then one terminal
  on each feed, no B batch, and no new metadata/feed admission. Valid C restores
  an attachment-free selection with C's exact base and next received operations.
  `nested_hydration_preserves_both_successor_members` replaces B with C in
  B's first member callback: reject selection while incomplete; after return
  both members and the live feed belong to C.
- [ ] `external_keyed_abc_during_end` sends `Spawned(B)` while A is installed.
  From A's resulting `End`, send `Spawned(C)` for the *same* key. Check one live C,
  no delayed B observer, aborted A context, non-aborted C context, no effect
  from old-generation `Closed`, `Spawned`, or State, and successful C replica admission.
  Extend `closed_before_first_spawn`: the only view and selected baseline
  belong to generation 8, which survives the repeated-live-generation error.
- [ ] `higher_key_close_fences_older_selection`: start with `Live(k,6)`,
  retain ordinary observation and active and pending selected feeds. Deliver
  `Closed(k,7)`. Both feeds end once (activate the pending one later); the
  retained 6 rejects inspection and admission without waiting for `Closed(k,6)`.
  Inside the terminal callback, record the still-present ordinary 6 row
  and non-aborted context **before** installing `Spawned(k,8)`. Delayed `Closed(k,6)`,
  `Closed(k,7)`, `Spawned(k,7)`, and State for 6 cannot end or alter 8;
  its next exact State arrives. First run the trace with no respawn at all:
  the terminal callback sees admission already refused, and the retained view
  still refuses it after `Closed(k,7)` returns. This distinguishes the 7 fence
  from ordinary replacement by 8. Also deliver 7's close while 6 is reserved
  and verify resumed 6 cannot grant selection. Control: a valid addressed
  State for 9 fences selected 6 but never hydrates 9; the ordinary 6 stays
  put. A complete snapshot of 9 can grant selection. Another key is unaffected.
- [ ] `later_gate_stops_keyed_observation` uses two observers so the installation
  stays put. Arm the binding's opaque access hook at the facade check, after
  the first observer's view gate has passed. Stop that observer there;
  its callback-free witness rejects metadata **and** tentative feed admission,
  and the other observer still succeeds. Repeat Task 2's independent denials
  for each gate in a nested view chain ending at loopback and external facades.
- [ ] `rebind_end_installs_successor` drives nested rebind from `End` during
  singleton clear and keyed reset; the outer transition cannot close the newer
  subscription, overwrite readiness, or announce stale rows. Repeat the
  mixed-member X/Y trace through a host-parented loopback registration. Extend
  `returned_views_keep_ordinary_access`: keep one binding clone and observe a
  selected publication; drop the last with view, state view, feed, and provider
  retained. Expect exactly one `End(Retired)` and `with_selected` rejection
  before its closure. Ordinary calls and later state updates still succeed.
  Drop all real provider holders before expecting weak metadata to vanish.
  Disposing one binding leaves another consumer's feed live.
- [ ] Run the global compile checks. On the authorized implementation PR,
  inspect exact-head CI test discovery, outcomes and coverage; resolve failures
  without reducing gates. Review the actual diff and update proposal status
  only for behavior that landed. Record this prerequisite after approval and
  merge; it does not complete the native host ticket or its parents.

## Review finding coverage

| Finding | Contract and decisive CI case |
| --- | --- |
| 1. Stale singleton lifecycle | Capture the exact baseline at commit (4); S2 takes a successor feed between nested and outer delivery, for both replacement and unavailability (6). |
| 2. Scope callback order | Mark all affected signals and fence all roots before waking; mixed incoming/mutable members, pending/active feeds, direct and unaffected controls (1, 3, 6). |
| 3. Key windows | Sealed installers detach both keys before `End`. Nested external A/B/C, immediate local/remote respawn, stale close/context (3, 6). |
| 4. Subscription custody | Post-flush provider check (4); tagged receipt through close/ready and yielding close (5); nested `End` during rebind (6). |
| 5. Unreachable drop | Weak internal back-references and strong returned ordinary views; retained writer, weak marker, two clones, graph/loopback/retained-view probes (3, 5, 6). |
| 6. Malformed replacement | Fence before the first failing check; reject selected access until complete C; plausible B State tested against active and pending A (6). |
| 7. Opaque gates | Demonstrate sequential success and the next denial; check built-in observation witnesses even if installation is unchanged, for metadata and state (2, 6). |
| 8. Public transport | Open, project, observe, activate, close and convert through a trait object outside chord; no serialized provenance (4). |
| 9. Wrong oracles | Weak historical identity without metadata; replay reaches live C (4, 6). Candidate consumer drops old-producer feed; cleanup failure still aborts (3). |
| 10. Missing interfaces | Explicit modules/re-exports (1, 2, 4, 5), root vs host installer input (3), deliberate facade rejection before final wiring (2, 6). All targets checked per task. |

### Follow-up counterexamples

| Case | Decisive CI observation |
| --- | --- |
| 1. Two retiring scopes | `cutover_wake_activates_other_retiring_scope`: B rejects ingress inside its own `End`, on A's wake stack (1). |
| 2. Returned ordinary access | `returned_views_keep_ordinary_access`: selected ends, ordinary method and state stay live, state alone keeps updating, and host-dead still rejects (5, 6). |
| 3. Open without a receipt | `disposal_owns_issued_open_after_last_handle`: listener and send precede drop; retained outside disposal waits through one unsubscribe acknowledgement (5). |
| 4. Close awaiting disposal | `close_awaits_nested_dispose`: the nested call returns to its own close; the outer join sees the physical result once (5). |
| 5. Opaque deferred connect | `opaque_connect_releases_only_its_invocation`: C spawns and A ends inside the hook; late A release cannot close C (3). |
| 6. Chord's plain endpoint | `endpoint_default_facade_keeps_c_feed`: a codec-backed default transport receives C0 and C1 before admission; no stale B, unavailability, or wrong-origin State after C (4, 6). |
| 7. Close before any spawn | `closed_before_first_spawn`: only generation 8 is observable or selectable; repeating live 8 still errors (3, 6). |
| 8. Delayed consumer cleanup | `candidate_owns_old_feed`: while the final drop is parked, an unchanged producer reaches a live consumer but the retired one neither forwards nor activates (3). |

### Latest review dispositions

| Finding | Disposition and distinguishing observation |
| --- | --- |
| 1. Winning first State discarded | Replace endpoint filtering with commit capture and promotion (4). `endpoint_default_facade_keeps_c_feed` admits at 1, then gets 2 (6). `source_predecessor_precedes_nested_state` and `projection_errors_belong_to_original_calls` distinguish state-commit order from callback order and charge both callers separately. The early source-failure branch remains **blocked**, not a passing case. |
| 2. Nested disposal drops final revocation | `nested_dispose_settles_committed_terminal` charges the terminal to its original withdraw/close, distinguishes explicit unlink and inactive replay (4). `endpoint_default_terminal_during_dispose` ends the live receiving feed and refuses selection before S1 resumes (6). |
| 3. Endpoint ID lost across flush | `endpoint_id_owned_across_flush` exercises live-provider endpoint disposal, concurrent duplicate ID for another service, and explicit reuse. The losing receipt unlinks once; only the winning service publishes (4). |
| 4. Higher close leaves older selected row live | `higher_key_close_fences_older_selection` separates the selected fence from exact ordinary removal. Live 6 ends on close 7; live 8 survives older closes (3, 6). |
| 5. Fresh opaque same-key spawn | `fresh_opaque_spawn_loses_to_same_key` keeps the hook before insertion. Nested C succeeds; outer A reports conflict and any A release error, with C still sole occupant (3). |
| Delegated cleanup | `delegated_handoff_keeps_construction_mode` compares handing off the future with handing off the binding. Only the first is an acknowledgement at depth zero (5). |

## Open decisions and evidence

The first decision is the Task 4 failure contract. A source trace rules out
preserving both complete committed history and the public endpoint's legacy
reachability on all inputs. Record which callback and error each caller is
entitled to in the two continuations, including both failures. If a narrower
scope is chosen, revise the guarantee and its tests before implementation.
The shared-writer oracle uses two provider installations: the first triggers
the nested publication and the second owns the endpoint. A same-registration
subscriber failure is collected, not the source-dispatch short circuit.
Also pin `suppressed_baseline_changes_legacy_error`: S1 replaces B with C, the
endpoint panics only on B, and legacy outer `replace(B)` reports the panic.
The proposed suppression can return success instead. This is a conditional
comparison for the decision, not permission to alter its existing oracle.
An old subscription following silent `provide` also needs an explicit baseline
contract if `replace` or resubscription is not an acceptable precondition.

The final fresh Astra source review accepts these documents as a blocked
proposal ready for the operator's contract decision. Its recommendation is
to preserve legacy behavior. An explicitly opted-in selected projection needs
a mixed legacy/selected trace and a receiver-visible failure boundary before
it can become an implementation plan. Existing subscribe control fields do
not communicate that opt-in. No such design is approved by this review.

An operator decision is also needed on the
borrowed API, its single optional attachment, and these caller obligations:

- Opaque gates authorize sequentially. Only chord's built-in witnesses can
  detect revocation by a later gate in the same pass.
- Last public binding-handle drop ends selected authority. A returned ordinary
  view or state member still owns its transport and gates until explicitly
  disposed or released.
- An unknown external sender establishes only receipt order. A well-shaped
  singleton State with the expected sequence does not prove its origin. An
  adapter that needs exact replica service accepts frames in order before
  reentry and invalidates the receiver on ambiguous delivery. A synchronous
  publisher error alone is not evidence that a remote replica was revoked.
- Retain and **await an outside disposal** through pending opens and closes.
  Pass an already-created in-poll `Handoff` to a helper; the native owner
  independently drives an outside `Join` that no close awaits. Bare drop,
  cancellation of the last driver, or a transport that never settles cannot
  guarantee unsubscribe. Poll depth cannot discover a hidden wait cycle.
- The bridge checks its consumer signal before activation after acknowledgement
  and immediately before forwarding; reverse disposal releases the resource.
  Only sealed installers promise both keys are free before end delivery.

These are proposed boundaries, not approvals. No implementation or native
host work is authorized, and no runtime evidence has been collected here.
