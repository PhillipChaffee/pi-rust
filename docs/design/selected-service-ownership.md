# Selected-service ownership

**Proposed interfaces. Implementation has not started.**

## Source capture resolves the ordering gate

Replica-only loopback admission is rejected.
`services/provider.rs::emit` invokes subscribers sequentially.
An earlier callback can retire a producer before a later facade receives an
already-accepted state update. Immediate producer fencing could end that facade's
selected feed before its final original update arrives.
`MutableReplicatedState::publish` collects source feeds before invoking those
callbacks. Loopback selection therefore admits from the captured producer's exact
source, not the facade's potentially delayed replica.
The returned feed snapshot is authoritative and can be ahead of ordinary facade
state. This changes only the proposed API, not existing state-read behavior.
This is a source-grounded design correction, not a runtime reproduction or proof.

This prerequisite advances
[Native chord plugins: host dispatch and lifecycle proxies](https://github.com/PhillipChaffee/pi-rust/issues/232).
It implements the selected-service proof gate in
[native plugin host ownership](native-plugin-host.md#required-generic-chord-support).
The accepted product boundary remains
[ADR 0011](../adr/0011-native-chord-plugin-contract.md).
The parity pin is `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.

## Caller usage

A native bridge needs state and local metadata from the same selected producer.
Chord already selects that producer. The bridge must not look it up again.

The following APIs are proposals, not existing functionality.
`Origin` is a caller-defined metadata type, not a chord dependency.

```rust
implementation.attachment(Rc::new(origin));
let pending = view.with_selected(|selected| {
	selected.with_attachment::<Origin, _>(|origin| {
		// Inspect local metadata without acquiring service-call authority.
	})?;
	selected.admit_state("status", capacity)
})?;
let baseline = pending.snapshot();
let active = pending.activate(listener);
```

The caller sends and acknowledges the baseline before activating the feed.
A method-only service uses `with_selected` and `with_attachment` without
admitting a dummy state feed.
An external facade returns no process-local attachment.

## Data model

Producer ownership is separate from shared state ownership and consumer access.

| Type | Responsibility |
| --- | --- |
| `ProducerOwner` | Own one retiring installation, with a live flag and weak feed registrations. |
| `ProducerRef` | Check that installation without retaining its graph or extending its authority. |
| `SelectionPath` | Capture every view gate, weak slot, binding epoch, and facade installation fence. |
| `SelectedService<'a>` | Borrow one captured selection for metadata inspection and exact feed admission. |
| `LocalServiceProvenance` | Carry opaque process-local metadata and producer fences with subscription data. |
| `FeedFence` | End one registration without retiring its shared underlying state source. |

No owner is keyed by an implementation pointer, service name, or reused keyed
instance name. A new installation always gets a new identity.

## Proposed public interfaces

The consumer interface exposes no writable source, implementation registry,
native identifier, process handle, or callable selected target.

```rust
impl ServiceImplementation {
	pub fn attachment<T: Any>(&mut self, value: Rc<T>) -> &mut Self;
}

pub struct SelectedService<'a> { /* private fields */ }

impl ServiceView {
	pub fn with_selected<R>(
		&self,
		use_selected: impl for<'a> FnOnce(SelectedService<'a>)
			-> Result<R, ChordError>,
	) -> Result<R, ChordError>;
}

impl SelectedService<'_> {
	pub fn with_attachment<T: Any, R>(
		&self,
		inspect: impl FnOnce(Option<&T>) -> R,
	) -> Result<R, ChordError>;

	pub fn admit_state(
		&self,
		member: &str,
		capacity: NonZeroUsize,
	) -> Result<PendingStateFeed, ChordError>;
}
```

An implementation has one optional attachment association.
Another builder call replaces that association before installation.
Cloning an implementation shares its metadata but never its installation owner.
An absent attachment or a different requested type returns `None`.
Debug output and remote serialization omit attachment contents.
The association is immutable after installation, but `T` can contain interior
mutability. Extracted data is not permission to bypass service or native scopes.

`SelectedService` is neither cloneable nor returnable from `with_selected`.
Attachment inspection validates immediately before calling user code.
Later selected operations validate afresh.
User callback effects are not rolled back if they replace or retire a producer.

## Selection and admission

Capture preserves every layer of the existing graph's selection.

```mermaid
flowchart TD
    V[Guarded service view] --> P[Capture gates and binding epochs]
    P --> E[Capture exact local or facade installation]
    E --> C[Check path and producer fences]
    C --> A[Admit from captured source or external replica]
    A --> R[Recheck after flush-induced callbacks]
    R --> F[Register feed fences without callbacks]
    F --> O[Return owned pending feed]
    R -->|Changed or retired| X[Drop tentative feed and reject]
```

- Record every nested view's access closure and weak slot identity.
- Give each slot binding a fresh epoch, including identical rebinding and A to B
  to A replacement. Detect repeated slots rather than recursing through a cycle.
- Check facade binding access, keyed activity, member kind, installation identity,
  and installation completeness.
- Invoke no user callback while holding a target, owner, facade, or state borrow.
- After gate callbacks, validate all captured identities without invoking another
  callback. Do not silently retry against a successor.
- Local admission can flush existing listeners. Recheck the same path and owners
  after admission and before registering weak feed fences.
- Registering fences invokes no callbacks. A stale admission drops only its own
  tentative registration.

Selected access does not reuse `ServiceView::state`'s retained-member resolution.
The existing intermediate-gate flattening at `handle.rs` is outside this unit.
The new path must independently prove that every nested gate remains effective.

## Feed lifetime

Selected admission returns the existing `PendingStateFeed`, not a new wrapper.
Producer retirement fences every affected feed before any terminal callback runs.
Collected history precedes one `End(Retired)`, including retirement before
activation. Dropping the subscription still cancels silently.

An owner stores only weak registrations and prunes dead entries on admission.
Retirement marks the owner dead and extracts all drains under short borrows.
Delivery and resource destruction happen after those borrows end.
Reuse the existing feed queue, overflow, panic containment, and terminal ordering.

Admission checks consumer access. After admission, the caller owns the feed in
its consumer scope and drops it on scope retirement.
An arbitrary `AssertAccess` closure has no revocation notification, so changing
that closure alone does not asynchronously cancel an already-admitted feed.
Producer and facade-installation retirement remain immediate.

## Installation ownership

All installation paths carry producer identity explicitly.

| Installation | Owner and retirement |
| --- | --- |
| Host singleton provision | Own a token in the provision. Retain a retirement callback because `FacetScope::on_retire` stores weak callbacks. |
| Staged keyed instance | Own its token before invoking an installer. Failed install or exact close retires only that token. |
| Host remote registration | Own a registration token linked to the host provision token. Both fence admitted feeds. |
| Standalone remote provider | Mint a registration token for each provide, replace, or spawn. Withdrawal, exact close, failure cleanup, disposal, and drop retire it. |
| Local keyed directory | Entry deactivation retires its exact token. Reentrant successor entries keep their own tokens. |
| Raw local slot binding | Own a fallback token in the binding. Replacement, unbind, and drop retire it without disabling shared mutable state. |
| Host local slot binding | Borrow the provision's token through a private owned-binding path. Consumer rebinding cannot retire the host producer. |
| Facade installation | Own a fresh installation token and exact replica feeds. Clearing, replacement, rebind, or keyed deactivation retires that installation. |

Use an internal owned-implementation parameter for host provider and keyed
installer paths. Public existing entry points remain valid and mint their own
installation ownership.
Keep the public `ServiceTarget` variants unchanged.
Local keyed entries can expose a view over an internally owned local slot.

Preserve existing incoming-source claim tokens and their reuse restrictions.
Producer retirement must not call global retirement on a shared mutable source.
Unchanged provisions survive partial reload.
Candidate failure retires candidate owners without retiring the still-live graph.

## Subscription-bound loopback provenance

The selected transport path is a process-local extension of subscription data.
It is not a remote wire format.

Add an object-safe default `RemoteServiceTransport::subscribe_selected` that
adapts the existing `subscribe` with absent provenance.
Existing transport implementations and `ServiceSubscription` literals remain
source-compatible. Loopback overrides the new path.

The new subscription envelope contains an instance snapshot paired with opaque
`LocalServiceProvenance`. Replacement and spawn updates carry the same pair.
State updates retain their existing data plus the exact process-local producer
reference when available. This rejects an old producer's delayed State after a
nested replacement. Sequence numbers alone do not identify a producer.
Unavailable and close updates retain their existing data.
Keep envelope constructors private enough to prevent callers from pairing
foreign provenance with a snapshot.
Do not duplicate the wire update schema or maintain a second subscriber registry.

The provider captures snapshot and provenance from the same instance before
delivery callbacks. Its inactive queue stores the complete pair.
Ordinary subscriptions strip provenance from that shared internal path.
No listener consults the current provider to reconstruct an older update.

Loopback provenance captures a weak implementation reference and weak producer
fences from the same instance as the subscription snapshot.
Admission upgrades that exact implementation, checks its fences, and admits from
the named `PublishedState`. It never looks up the current provider.
After any flush-induced callbacks, it rechecks all captured gates and identities.
The temporary implementation reference is dropped before admission returns.

Source-feed collection precedes arbitrary source listeners and provider fan-out,
so nested publication or retirement cannot overtake an already-collected batch.
This also permits admission when the facade's value is temporarily behind the
same live producer. The returned source snapshot, not the older facade value,
defines the new feed's baseline.

External facades have no local source capability. They admit exact replica feeds
from received wire data and expose no attachment.
This does not establish capture ordering inside an unknown external producer.
No process-local identity is added to the remote wire.
Direct source admission does not reorder ordinary provider callbacks or claim to
fix every existing reentrant replica-delivery case.
Only locally identified stale State crossing a replacement gains an explicit
producer check in the selected transport path.

## Hydration and startup reentry

Publish a new facade installation identity before hydration, and mark it
incomplete until all members finish. Selected reads reject incomplete installs.
Keep ordinary hydration listener behavior unchanged.

After each callback, recheck installation identity and binding revision.
If nested replacement wins, the outer install stops and cannot write another
member into the successor or clear it during error cleanup.
Clone member lists before callback-producing clear or retirement operations.

Singleton and keyed startup retain subscriptions under revision-tagged custody.
After hydration, restore or activate only if that revision remains live.
Otherwise close the detached subscription outside borrows.
This replaces callback-sensitive `expect` assumptions without promising global
rollback of user effects.

## Synthesis decision

Two source-grounded candidates compared borrowed selection with an atomic owned
state subscription plus separate method-metadata access.
Scores use 0 for absent and 4 for a complete source-level contract.
These scores are design judgments, not execution measurements.

| Criterion | Borrowed selection | Owned subscription |
| --- | --- | --- |
| Exact authority | 4, independent owners and split fencing | 3, ownership covered but drain extraction underspecified |
| Causal identity | 0, replica capture fails the reentrant retirement trace | 4, direct exact-source capture precedes callbacks |
| Guard preservation | 4, path and post-callback identity checks | 4, equivalent captured checks |
| Interface depth | 3, borrowed callback with two operations | 2, new wrappers, method API, and public target variant |
| Migration and verification | 3, concrete paths with type decisions remaining | 3, concrete paths with compatibility questions remaining |

Use the borrowed-selection interface, not its rejected replica-only capture.
Take the owned-subscription candidate's direct exact-source loopback admission,
explicit incomplete-install guard, and metadata-as-data contract.
Use one attachment association rather than an unneeded per-type registry.
Reject a new public target variant.

Focused source validation exposed the initial base's ordering blocker.
The failing trace starts at `services/state.rs::MutableReplicatedState::publish`,
passes through `services/provider.rs::emit`, and reenters
`consumer.rs::RemoteFacade::install` before another subscriber receives State.
The correction uses the existing source feed capture rather than changing
ordinary synchronous fan-out or adding a second capture registry.

Both candidates ran on the parent model.
Cross-family judging was skipped because the harness prohibits selecting an
unrequested model. No diverse-model agreement is claimed.

## Delivery boundary

The [implementation plan](../superpowers/plans/2026-12-08-selected-service-ownership.md)
requires review before source implementation.
The plan specifies private envelope and owner interfaces.
Compilation, runtime cases, and independent implementation review remain gates.

This unit changes no native wire, child launcher, artifact validation, consent,
product capability adapter, or production plugin host.
The local, loopback, and external proof cases run only in CI.
The full host ticket and all parent completion criteria remain open.
