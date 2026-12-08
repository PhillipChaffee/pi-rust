# Selected-service ownership implementation plan

**Proposed plan. Do not implement before review.**

The [source capture decision](../../design/selected-service-ownership.md#source-capture-resolves-the-ordering-gate)
rejects replica-only loopback admission.
Loopback admits from the captured producer's exact source so collection precedes
callbacks. Its returned snapshot can be ahead of the ordinary facade value.

> **For agentic workers:** After plan approval, use the subagent-driven-development skill for task-by-task implementation and review. Steps use checkbox syntax. This plan authorizes no source implementation before review.

**Goal:** Let a guarded service view inspect metadata and admit original-operation state feeds from one exact producer incarnation.

**Architecture:** Borrow the graph's existing selection and preserve every access gate. Installation-owned fences retire only their selected feeds. Loopback provenance enables exact-source admission before callback fan-out, while external transports keep attachment-free replica feeds.

**Tech stack:** Rust, `Rc`, `Weak`, existing chord state feeds, existing CI.

**Spec:** [Selected-service ownership](../../design/selected-service-ownership.md).

## Global constraints

- Keep chord independent of other pi crates and add no dependencies.
- Preserve existing public `ServiceTarget` variants, transport implementations,
  and `ServiceSubscription` struct literals.
- Keep native frames, launchers, artifact checks, execution consent, product
  adapters, and child lifecycle changes outside this unit.
- Preserve incoming-state ownership claims and existing graph staging semantics.
- Do not run tests, executable fixtures, coverage, or `run-gates.sh` locally.
- CI gates stay at 95% lines, 94% regions, and at most 1,120 uncovered functions.
- Required checks are `test`, `doc-comments`, and `hygiene`.
- Require an approving GitHub review and merge before claiming delivery.
- Keep the host ticket and its parents open after this prerequisite lands.
- Preserve upstream behavior at `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.

## Review focus

Five failure modes need explicit tests rather than assumptions.

| Condition | Required behavior | Owning task |
| --- | --- | --- |
| An access gate replaces a slot with the same implementation | Reject the captured selection despite pointer equality. | 2 |
| Feed retirement callbacks install a successor | Retire all old feeds before callbacks and preserve the successor. | 1 and 3 |
| A hydration callback replaces a two-state facade | Stop the outer install before it writes its second member into the successor. | 3 |
| A pending subscription contains retired A, B, and current C snapshots | Each update retains its own metadata, never a current-provider lookup. | 3 |
| A candidate fails while retained local state remains readable | Preserve the old graph and retire only candidate feeds. | 2 |

## File structure

Keep each invariant in one module.

| Path under `crates/chord/` | Responsibility |
| --- | --- |
| `src/handle/selection.rs` | New private selection path, installation owner, and borrowed public selection type. |
| `src/handle/selection/tests.rs` | Owner and selected local-access behavior. |
| `src/handle.rs` | Attachment association, binding epochs, existing public entry points. |
| `src/services/state/feed.rs` and `feed/tests.rs` | Weak per-registration fencing using the existing queue and drain. |
| `src/facets/host.rs` and `host/tests.rs` | Singleton, keyed, staged, and reload ownership propagation. |
| `src/types/selection.rs` | New opaque process-local subscription envelopes and default conversion. |
| `src/types.rs` | Re-export envelope types and add the default transport method. |
| `src/services/provider.rs` | One subscriber registry with exact snapshot/provenance capture. |
| `src/services/loopback.rs` | Override the selected subscription path. |
| `src/consumer.rs` | Facade installation ownership, hydration reentry, subscription custody. |
| `tests/services.rs` and `tests/preparation.rs` | Cross-module behavior and compatibility cases. |

`types.rs` and `handle.rs` stay the public import points.
The new internal modules are private.
No migration of the real external transport in `crates/client/src/client.rs`
is required. Its existing implementation must compile unchanged.

## Task 1: Add exact installation fences

**Files:** Modify `src/services/state/feed.rs`; create
`src/handle/selection.rs` and `src/handle/selection/tests.rs`; add cases to
`src/services/state/feed/tests.rs`.

**Consumes:** Existing `PendingStateFeed`, `StateFeedEvent`, `StateFeedEnd`,
`Feed`, `FeedRegistry`, and `FeedDrain`.

**Produces:** The following private signatures.

```rust
pub(crate) struct ProducerOwner { /* one Rc core; not Clone */ }
#[derive(Clone)]
pub(crate) struct ProducerRef { /* weak core */ }
#[derive(Clone)]
pub(crate) struct FeedFence { /* weak Feed */ }

impl ProducerOwner {
	pub(crate) fn new(parent: Option<ProducerRef>) -> Self;
	pub(crate) fn reference(&self) -> ProducerRef;
	pub(crate) fn fence(&self) -> FeedDrain;
	pub(crate) fn retirement_callback(&self) -> Rc<dyn Fn()>;
}
impl ProducerRef {
	pub(crate) fn check(&self) -> Result<(), ChordError>;
	pub(crate) fn same(&self, other: &Self) -> bool;
	pub(crate) fn register(&self, feed: &PendingStateFeed)
		-> Result<(), ChordError>;
}
impl PendingStateFeed {
	pub(crate) fn fence_handle(&self) -> FeedFence;
}
impl FeedFence {
	pub(crate) fn fence(&self) -> FeedDrain;
}
```

Widen the existing `FeedDrain` visibility to crate-private.
Add `FeedDrain::empty() -> Self` and `append(&mut self, other: Self)`.
A drain can be composed without running delivery between affected registrations.
Parent references form an internally constructed acyclic ownership chain.
Registration checks and registers with every ancestor without invoking callbacks.
Dead owners reject with `ChordError::Message("Selected service producer is retired".into())`.

- [ ] Add `producer_retirement_preserves_shared_source` and assert that old
  selected feeds end once while an unrelated direct feed still receives updates.
- [ ] Add `parent_retirement_fences_children_before_delivery` and assert that
  callbacks cannot publish another old-owner event into a sibling feed.
- [ ] Add `pending_retirement_drains_history_before_end`, `dropped_feed_is_not_retained`,
  and `owner_drop_retires_without_graph_custody`.
- [ ] Add `reentrant_retirement_preserves_new_owner` and assert that a successor
  installed by an old terminal callback remains live.
- [ ] Implement weak registration pruning, owner fencing, and split drain
  extraction. Never call source-global retirement.
- [ ] Implement owner-drop fallback and ensure collection removal moves owners
  out of mutable borrows before destructors or drains run.
- [ ] Run `cargo check -p pi-chord --all-targets` and
  `cargo fmt --all -- --check`. Expected result is exit 0.
- [ ] Commit the implementation and cases together after clean-code review.
  Runtime verification remains pending until the complete-unit CI run.

## Task 2: Capture local selection through graph ownership

**Files:** Modify `src/handle.rs`, `src/handle/selection.rs`,
`src/facets/host.rs`, and their sibling tests; add cases to
`tests/preparation.rs`.

**Consumes:** Task 1 owner and registration interfaces, existing facet scopes,
incoming-state claim tokens, and instance-directory exact-entry cleanup.

**Produces:** The public interfaces in the spec and these internal interfaces.

```rust
#[derive(Clone)]
pub(crate) struct OwnedImplementation {
	pub(crate) implementation: Rc<ServiceImplementation>,
	pub(crate) producer: ProducerRef,
}
pub(crate) struct CapturedSelection { /* path, endpoint, weak fences */ }
pub(crate) enum SelectedEndpoint {
	Local(Rc<ServiceImplementation>),
	Replica(Rc<RemoteFacade>),
}
impl CapturedSelection {
	pub(crate) fn capture(view: &ServiceView) -> Result<Self, ChordError>;
	pub(crate) fn check(&self) -> Result<(), ChordError>;
}
impl ServiceSlot {
	pub(crate) fn bind_local_owned(&self, value: OwnedImplementation);
}
```

`SelectedService<'a>` borrows `CapturedSelection`.
Store the attachment as `Option<Rc<dyn Any>>`, not a type-indexed registry.
Store fresh binding epochs separately from implementation identity.
Captured path witnesses contain weak slots, not retained `ServiceView` objects.

Host singleton provisions already clone during assembly.
Put their unique owner and retained scope callback inside a shared provision
record. Cloning that record must not mint an owner or delay explicit retirement.
Use the same pattern for staged instances when installer callbacks need custody.
Scope callbacks hold only weak owner cores.

Use one private owned installer internally.
Keep `StagedServiceSpawner::connect` source-compatible by adapting its existing
callback to that path. Host calls the owned path directly.
Pass `OwnedImplementation` through local keyed installation and later remote
installation. Directory deactivation fences exact entries.
Do not add a public target variant.

- [ ] Add `selected_local_metadata_matches_snapshot`,
  `selected_method_only_metadata_needs_no_state`, and
  `selected_attachment_absence_or_type_mismatch_is_none`.
- [ ] Add `selected_preserves_each_nested_gate` over local targets.
  Independently revoke every gate and assert both operations reject.
- [ ] Add `selected_rejects_same_pointer_rebind`, `selected_rejects_view_cycle`,
  and `selected_admission_rechecks_after_flush`.
  Assert rejection rather than successor retry or leaked registration.
- [ ] Implement the public selection API and all captured-path checks.
  Use `ChordError::Message("Selected service binding changed".into())` for epoch
  mismatch and `"Selected service view cycle"` for cycles.
- [ ] Migrate host `provide`, staged `spawn`, deferred installer connection,
  local keyed installation, initial binding, and cutover to explicit ownership.
- [ ] Add `selected_keyed_close_respawn_fences_old_owner`,
  `selected_failed_spawn_preserves_reentrant_successor`,
  `selected_partial_reload_preserves_unchanged_owner`, and
  `selected_failed_candidate_preserves_old_graph`.
- [ ] Add `selected_raw_slot_retirement_preserves_source` and
  `selected_graph_drop_does_not_retain_authority`.
- [ ] Audit every `ServiceTarget::Local`, `Provision::Singleton`,
  `StagedInstance`, and provider installer constructor with `rg -n`.
  Classify each as an owned producer or an explicitly raw fallback binding.
- [ ] Run the Task 1 local commands. Expected result is exit 0.
- [ ] Commit the coherent local and host migration after review.
  Do not claim the facade proof gate complete.

## Task 3: Preserve provenance through loopback and facade replacement

**Files:** Create `src/types/selection.rs`; modify `src/types.rs`,
`src/services/provider.rs`, `src/services/loopback.rs`, `src/consumer.rs`,
`src/handle/selection.rs`, `src/facets/host.rs`, and relevant sibling tests.
Add integration cases to `tests/services.rs`.

**Consumes:** Task 2 owned implementations and selection API, existing
subscription buffering, state replicas, binding revisions, and original feeds.

**Produces:** Public opaque domain wrappers required by the public transport
trait. All fields and provenance-bearing constructors remain crate-private.

```rust
pub struct LocalServiceProvenance {
	pub(crate) implementation: Weak<ServiceImplementation>,
	pub(crate) producer: ProducerRef,
}
pub struct SelectedInstanceSnapshot {
	pub(crate) snapshot: ServiceInstanceSnapshot,
	pub(crate) local: Option<LocalServiceProvenance>,
}
pub struct SelectedSubscriptionSnapshot {
	pub(crate) service_id: String,
	pub(crate) mode: ServiceMode,
	pub(crate) instances: Vec<SelectedInstanceSnapshot>,
}
pub struct SelectedProviderUpdate {
	pub(crate) update: ServiceProviderUpdate,
	pub(crate) local: Option<LocalServiceProvenance>,
}
pub struct SelectedServiceSubscription {
	pub(crate) snapshot: SelectedSubscriptionSnapshot,
	pub(crate) activate: Box<dyn Fn() -> Result<(), ChordError>>,
	pub(crate) close: SubscriptionClose,
}
pub type SelectedProviderListener =
	Rc<dyn Fn(&SelectedProviderUpdate, &Context)>;
```

Implement `From<ServiceSubscription> for SelectedServiceSubscription`.
Implement `SelectedProviderUpdate::from_plain(ServiceProviderUpdate) -> Self`.
These conversions have no provenance.
Do not derive serialization or print metadata from any envelope.

Add this object-safe method with a default implementation adapting `subscribe`.

```rust
fn subscribe_selected(
	&self,
	service_id: String,
	mode: ServiceMode,
	listener: SelectedProviderListener,
	context: Context,
) -> LocalBoxFuture<Result<SelectedServiceSubscription, ChordError>>;
```

Add private `RemoteServiceProvider::{provide_owned,replace_owned,spawn_owned}`.
Their arguments match existing methods except `OwnedImplementation` replaces
`ServiceImplementation`. Their results stay unchanged.
Add private `RemoteServiceProvider::subscribe_selected` matching existing
`subscribe` except the selected listener and result types.
Public provider methods adapt into this single implementation path.

`ProviderInstance` owns a registration token with an optional host parent.
Capture snapshot and provenance together before delivering or buffering.
Plain subscriptions project existing data from the same internal registry.
Facade installation owns its own token plus captured weak producer provenance.
For local provenance, facade admission uses the captured implementation's exact
source, never a lookup or the possibly lagging replica.
Without local provenance, it uses the exact installed replica.
Add these crate-private facade operations for the selection module.

```rust
pub(crate) struct FacadeSelection {
	pub(crate) installation: ProducerRef,
	pub(crate) local: Option<LocalServiceProvenance>,
}
impl LocalServiceProvenance {
	pub(crate) fn admit_exact_state(
		&self,
		member: &str,
		capacity: NonZeroUsize,
	) -> Result<PendingStateFeed, ChordError>;
}
impl RemoteFacade {
	pub(crate) fn capture_selection(&self) -> Result<FacadeSelection, ChordError>;
	pub(crate) fn admit_selected_state(
		self: &Rc<Self>,
		installation: &ProducerRef,
		member: &str,
		capacity: NonZeroUsize,
	) -> Result<PendingStateFeed, ChordError>;
}
```

`CapturedSelection` captures the facade installation reference as a fence.
Facade admission validates that same installation and the member's state kind.
The outer selection performs its full post-admission path check.
Local exact admission upgrades only its weak implementation, checks producer
authority, calls the existing source `admit`, and rechecks after flush callbacks.
The temporary strong implementation reference does not escape.
Selected State envelopes carry the exact producer reference captured by the
source listener. A facade ignores known mismatched producer State after nested
replacement rather than mutating or clearing its successor.
External envelopes have no local provenance and preserve ordinary wire handling.

- [ ] Add `selected_external_transport_remains_attachment_free`.
  Use a transport implementing only the old required methods and assert exact
  replica feed behavior and successful unchanged external-client compilation.
- [ ] Add `selected_loopback_pairs_initial_snapshot_and_metadata` and
  `selected_loopback_buffers_exact_abc_provenance`.
  Assert marker identity for each installation. Assert that admitted source
  snapshots identify that same producer, even when ahead of its facade.
- [ ] Add `selected_loopback_collects_before_reentrant_retirement` with two
  active provider subscribers. The first replaces A during its State callback.
  Assert that the second's admitted source feed receives A's accepted publication
  before one retirement event.
- [ ] Add `selected_loopback_nested_publication_keeps_original_order` and
  `selected_loopback_rejects_stale_state_after_nested_replacement`.
  Assert source-feed order and that A's late State cannot mutate B's facade.
- [ ] Implement selected envelope capture, the default adapter, and loopback
  forwarding without a second registry or later provider lookup.
- [ ] Wire host-owned remote registrations and all provider retirement paths.
  Fence old registrations before callbacks and preserve exact-entry rollback.
- [ ] Add `selected_hydration_reentry_cannot_mix_two_state_producers`,
  `selected_rejects_incomplete_install`, and
  `selected_startup_reentry_closes_detached_subscription`.
  Exercise singleton, keyed, rebind, and disposal paths.
- [ ] Implement facade installation epochs, incomplete-install rejection, and
  post-callback checks. Use `"Selected service installation is incomplete"`
  as the new selection error for incomplete hydration.
- [ ] Replace callback-sensitive subscription take-and-`expect` restoration
  with revision-tagged custody. Close detached subscriptions outside borrows.
- [ ] Add `selected_loopback_retirement_ends_old_feed`,
  `selected_external_replacement_ends_old_replica_feed`,
  `selected_consumer_disposal_preserves_other_consumers`, and
  `selected_facade_preserves_each_nested_gate`.
- [ ] Add `selected_metadata_never_enters_wire` using existing snapshot,
  update, and catalogue encoders. Assert byte-equivalent ordinary data with
  and without an attachment.
- [ ] Run `cargo check --workspace --all-targets`,
  `cargo fmt --all -- --check`, and
  `cargo clippy --workspace --all-targets -- -D warnings`.
  Every command must exit 0. Run no runtime carrier locally.
- [ ] Review the complete diff and all local, loopback, and external cases.
  Update the spec to describe only implemented behavior.
- [ ] Push and open a PR after clean-code and review-preparation workflows.
  Wait for exact-head CI, inspect actual test and coverage logs, and correct
  failures without reducing gates.
- [ ] Obtain required approval, verify current head and checks again, and merge.
  Record this bounded prerequisite on the host ticket without closing it.
- [ ] Reconcile the map and parent checklists, release the completed claim,
  remove only session-owned finished resources, and refresh the frontier.

## Approval checkpoint

Review the borrowed public API, one optional attachment association, and
caller-owned consumer feed cleanup.
Confirm that loopback admission returns the exact producer's authoritative source
baseline, possibly ahead of its facade, and that ordinary retained-state gate
behavior is not silently changed.

Recommended execution is subagent-driven, with one writer per task and fresh
review between tasks. Ownership migration crosses installation and callback
boundaries, so each task needs review before the next relies on it.
The design and this plan are source-level proposals, not compilation or runtime
evidence. No implementation, native-host completion, CI result, or merge is
claimed.
