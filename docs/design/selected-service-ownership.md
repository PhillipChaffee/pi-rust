# Selected-service ownership

**Ready for a human contract decision, not implementation.** The endpoint's
failure contract is unresolved. The
[source trace](#the-publisher-compatibility-gate) identifies the decision
needed before implementation. No runtime result is claimed.

A consumer needs to answer two questions about the *same* installation: who
supplied this service, and what state did that producer publish? Chord already
selects the installation. Looking up a provider again, even by the right service
and key, can answer the second question about a different producer.

This is a generic chord prerequisite for the
[native host](native-plugin-host.md#required-generic-chord-support), not the
host implementation. [ADR 0011](../adr/0011-native-chord-plugin-contract.md)
defines the accepted product contract. The parity pin is
`60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`. The
[review checkpoint](https://github.com/PhillipChaffee/pi-rust/issues/232#issuecomment-7561028795)
records possible traces in the source, not observed failures.

## Borrow the selection; own the feed

```rust
implementation.attachment(Rc::new(origin));
let pending = view.with_selected(|selected| {
	selected.with_attachment::<Origin, _>(|origin| inspect(origin))?;
	selected.admit_state("status", capacity)
})?;
```

The caller sends `pending.snapshot()` and activates the feed after acknowledgement.
`Origin` and `inspect` belong to the caller. Method-only services need no dummy
state member. These are the proposed public signatures in `pi_chord::handle`:

```rust
impl ServiceImplementation {
	pub fn attachment<T: Any>(&mut self, value: Rc<T>) -> &mut Self;
}
impl ServiceView {
	pub fn with_selected<R>(
		&self,
		use_selected: impl for<'a> FnOnce(SelectedService<'a>) -> Result<R, ChordError>,
	) -> Result<R, ChordError>;
}
impl SelectedService<'_> {
	pub fn with_attachment<T: Any, R>(
		&self, inspect: impl FnOnce(Option<&T>) -> R,
	) -> Result<R, ChordError>;
	pub fn admit_state(
		&self, member: &str, capacity: NonZeroUsize,
	) -> Result<PendingStateFeed, ChordError>;
}
```

The builder has one `Option<Rc<dyn Any>>`. Setting it replaces the association.
Clones share the data, never an installation identity. An absent attachment,
type mismatch, or external service supplies `None` to `inspect`. A retired
installation returns an error **without calling** `inspect`. The association is
immutable after installation; `T` may have interior mutability. Store metadata,
not an unguarded callable: `Any` cannot enforce that distinction. A bridge
must check its own grants when using copied metadata. `SelectedService<'_>`
borrows a private capture and is neither cloneable nor returnable.

### What a successful check means

Capture the nested `ServiceTarget::View` path without running a gate. Record
each access closure, weak slot, fresh binding identity, and built-in grant
witness. Detect a repeated slot. Capture the exact local installation or facade
installation. The facade contributes its binding access check, activity,
revision, and key generation. Every bind or unbind changes the slot identity,
even a bind to the same implementation.

At entry to `with_selected`, before inspection, and before state admission, run
the captured opaque `AssertAccess` callbacks in order from outside to inside.
After each complete pass, check all identities and built-in grants without
calling user code. Reject changes; never retry on a successor. For a feed,
check the state member, admit tentatively, then repeat the pass and the
callback-free checks before registering the selection's owner fences. A local `admit` can
flush a publication and run arbitrary listeners. Failure drops just the
tentative feed. No borrow or lock spans a gate or listener.

Opaque gates promise **sequential success**, not simultaneous permission. If the
last gate revokes the first on the final pass, the operation may succeed; the
next operation sees the denial. Chord-owned grants promise more. Read the
actual facet access flag, binding revision and activity, observer stopped flag,
and observer context's abort bit as applicable at the final check. If the last
gate stops an observation, even metadata inspection fails. Do not implement
these witnesses by calling an opaque closure again.

Admission gives the consumer the feed. Producer or facade retirement ends it;
changing an opaque gate does not cancel a different consumer's registration.
A facet consumer captures `FacetRuntime::retirement_signal()` and gives its
pending or active handle to a `FacetRuntime::own` disposal before offering the
baseline. If `own` fails, release the handle. The signal fences forwarding;
the disposal drops the handle later, in reverse effect order.
Check the signal before sending the baseline, again at snapshot acknowledgement
before `activate`, and immediately before forwarding **each** publication or
`End`. A keyed observation also checks its own cancellation. If the consumer
has retired, skip activation and forward nothing. Recheck after a yield or
callback before sending. A live consumer still forwards its retired
*producer's* collected history and end.
The plan tests this caller contract inside chord. A raw feed has no consumer
scope; this unit adds no scoped feed wrapper.

## Fence installations before running retirement effects

Each installation owns a non-cloneable `ProducerOwner`. Its `ProducerRef` is a
weak identity: it can remain comparable after death, but cannot keep metadata
alive. An owner can have a weak parent. Admission registers a weak handle to
the **same feed** at every applicable owner and ancestor. Check the entire set
before inserting, without callbacks. In particular, loopback feeds register
at both their facade installation and their source producer.

| Installation | Real owner and parent |
| --- | --- |
| Raw `ServiceSlot::bind(Local(..))` | The slot binding owns a root. Rebind, unbind, or final slot destruction ends it. A retained raw view holds the slot. |
| Host singleton | The shared provision record owns a child of its `FacetScope` root. Host slots borrow that identity; rebinding a consumer slot does not retire the provision. |
| Staged keyed instance | The staged entry owns a fresh child of its facet scope. Local directory or remote provider installation owns a child of the staged entry. |
| Standalone provider or local keyed registry | Each installed instance owns a root. `provide`, `replace`, and `spawn` never borrow a temporary parent. |
| Remote facade | The binding attempt owns its installations. A keyed installation also depends on the exact directory entry. A retained view is not a binding owner. |

Keep the existing incoming publication claim (`Rc<()>`) independent of selected
ownership. In particular, two singleton provisions in one facet do not acquire
different incoming *claims* just because they have different selected identities.
Every incoming feed also registers at its source scope root, including one
admitted through a raw or standalone binding. Direct mutable feeds have no
such parent.

Retirement has two parts. The first marks owners dead and marks **all** affected
feed queues terminal, collecting their drains into one batch. It invokes no
callback, abort wake, remover, or user destructor. The second runs the detached
work outside borrows. Collected original operations precede exactly one
`End(Retired)`, including on later activation. An earlier `End(Overflow { sequence })`
wins. A dropped registration cancels silently. Retiring an installation never
retires a shared mutable writer.

`FacetScope::is_retired` and `IncomingState::accept_with_status` both read the
scope's abort signal. At cutover, prepare **every replaced scope** in one pass. For each,
mark its signal aborted with the existing reason, take its waiters and weak
retirement callbacks, and fence its root into the common batch. Hold the
records and runtimes until the pass finishes. Only then wake waiters, invoke
callbacks, deliver ends, or drop runtimes. Use the same operation for the
combined abort set, all records on graph drop, and a single scope's `retire`.
A second retire does not cancel the first batch's effects. Normal reverse
facet disposal still retires each scope at its own turn.

Parking a `FeedDrain` does **not** delay `PendingStateFeed::activate`. An A
waker can activate B's pending incoming feed immediately. In B's `End`, both
signals must already be aborted, B must reject the next valid ingress batch
and a new admission, and its last value must remain readable. Similarly, if
incoming X's `End` publishes through mutable Y, only direct Y feeds and feeds
under unaffected owners can collect it. Provider disposal fences all installed
registrations before its first lifecycle delivery.

### Which drops can reach an owner

In `services/provider.rs::create_instance` the current listener captures both
the registration and the instance. A retained writer can keep the implementation
through the listener. Use weak back-references for both. Keyed close handles
also identify weak exact entries; subscription close handles do not own the
registration. The last `Rc<ProviderCore>` can then detach entries, remove
listeners, and drain selected retirements. Run this fallback once on the core,
never on each `RemoteServiceProvider` clone. Explicit `dispose` still owns
ordinary lifecycle notifications and their errors. A loopback transport or
`RemoteServiceEndpoint` **is** a real provider holder.

A binding has two lifetimes. Only public `RemoteServiceBinding` clones own
`BindingOwner`, whose root parents all selected attempts. Its last drop fences
the root; it does **not** mark the ordinary binding disposed, clear replicas,
or close a subscription that a returned view still uses.

`BindingCore` owns the ordinary transport, subscriptions, and gates. A cached
singleton view is a template with a stable handle identity and only weak
references back to the core. Add an `OrdinaryHold(Rc<BindingCore>)` to the copy
returned by `use_service` and to views delivered to a keyed observer, never to
the template, cached member, or stored observer wrapper. Carry that hold into
method futures and derived `StateMemberView`s, including through nested views.
With just a returned state view, ordinary updates and reads still work. With
a returned service view, methods still use the original transport. Neither view
owns the selected root. Explicit disposal still rejects ordinary access, and
the original supplied gate still reports a dead host even if the core lives.

`KernelCore::drop` fences its own scopes even when a provider outlives the
graph. Explicit facet disposal runs reverse effects; explicit binding disposal
joins transport cleanup. Application-created cycles, such as a subscriber that
owns its provider, still require explicit disposal.

## Free an exact key before delivering its end

`InstanceDirectory::replace` currently removes A, deactivates it, then inserts
B. An A terminal callback can install C in that gap. Instead, replace A with a
**reservation for B** in one callback-free edit. Detach A's observer tasks,
mark their contexts aborted without waking them, and fence A. Outside borrows,
run the old effects. Make B observable only if it still owns the reservation
and its snapshot is complete. If a nested `Spawned(C)` wins, the outer call
neither inserts B again nor starts a B observer. A close detaches by entry
identity; a received `Closed` may detach only its exact address and generation.
Copy observer lists before notifying, and recheck the exact entry and observer
before *each* start, including during `ready`, reset, and replay.
Within an attempt, a snapshot row, `Spawned`, or `Closed` supplies generation
evidence for its key. Record the highest such generation before any callback.
A close with no matching row still counts. Fence the selected owner of any
**strictly older** live or reserved row for that key in the same edit. The
ordinary directory still removes a row only on its exact close or replacement.
Thus `Closed(k,7)` ends generation 6's selected feeds and prevents admission,
even while the ordinary row awaits `Closed(k,6)`. State for 6 cannot restore
selected access. `Spawned(k,7)` cannot reopen a closed 7. A new 8 survives
both older closes; repeating live 8 still errors. Keys have independent histories.
An addressed State at a higher generation is also evidence *against* the
older selection. It is not a lifecycle event: fence the older authority but
leave the ordinary address check alone. A later complete baseline at the
State's generation can grant access; a close at that generation bars it.

The built-in local and provider installers separate reservation from
announcement. `StagedServiceSpawner` reserves the staged key and takes the
underlying exact release handle **before** observers or subscribers see the
instance. Store it on that staged identity, then announce.
Close or failed announcement detaches both the staged and underlying keys,
fences their owners and all claimed incoming sources, then runs abort wakes,
removers, `Closed` notifications, and feed drains outside borrows. An `End`
callback can spawn the same key immediately. No delayed close or failed outer
spawn can remove that successor. Preserve synchronous nested spawn results and
aggregate announcement and cleanup failures.

Public `connect` is synchronous and accepts an arbitrary installer. In
deferred `connect(A)`, the invocation retains A's exact entry while the key
table represents only occupancy. Closing A immediately removes it from that
table, fences A and its claimed incoming sources, and runs its retirement
effects. The hook can now spawn C at the same key and activate a pending A feed
*before returning A's release*. On return, attach the release only if that
exact A is still staged; otherwise call it once and propagate its error to
`connect`. Chord never uses A's return to remove C.

For a *fresh* opaque `spawn(A)` on an already connected spawner, the caller
owns the uninserted A while its hook runs. The key stays vacant. If the hook
spawns C at that key, C can return success synchronously. On A's return,
check facet liveness and **insert only if still vacant**, in one callback-free
step. If C holds the key, report the existing live-key conflict. Fence only
A and its incoming sources, then call A's returned release once. Aggregate a
release error with the conflict. Do not remove a row by key or return an A
lease. Only the sealed installers guarantee both keys are free before `End`;
an opaque release is responsible for its own exact resource
(`facets/host.rs:638-672,708-766`).

## Capture before callbacks; deliver on the subscription

The public transport trait gains one object-safe `subscribe_selected` method.
Its default adapts `subscribe`, with no local capability. The returned
`SelectedServiceSubscription` projects a plain snapshot, activates, closes
asynchronously, or converts into an ordinary `ServiceSubscription`. Its listener
can inspect a plain `ServiceProviderUpdate`. Only chord constructs envelopes
that pair data with local provenance. Neither attachments nor ordering
witnesses enter the catalogue, wire encoders, or debug output.

Loopback and chord's own `RemoteServiceEndpoint` use the same private provider
open. The endpoint passes only the plain data to its existing publisher. Both
share the registration's subscriber list with ordinary `provider.subscribe`;
ordinary listeners keep their sequential turns. At open, `publish_pending`
can call out. After it returns, check provider liveness, exact registration,
mode, and occupancy again. Capture each *published* snapshot with its exact
weak implementation and producer, and insert the inactive subscriber without
a callback in between. This can admit replacement B instead of pre-flush A.
An empty keyed snapshot is valid.

### Why an endpoint cursor loses operations

The rejected premise was that the callbacks reaching a later subscriber
contain enough information, in time, to construct its plain stream. Two traces
at `a5a3e9d` distinguish callback order from commit order. Paths here are
relative to `crates/chord/src/`.

1. `services/provider.rs:270-292,851-877` commits B, then calls S1 before S2.
   S1 replaces B with C. **Inside S1's `Replaced(C)` callback**, it publishes
   C1. The provider's state listener (`:938-958`) can reach S2 while S2
   still has A. Dropping C1 as "not A" loses a winning operation. Later C0
   arrives, and C2 clears the replica for a gap (`services/state.rs:928-938`).
2. A mutable source commits revision 1, collects feeds, then runs its source
   listeners in order with `?` (`services/state.rs:192-241`). A listener ahead
   of the provider publishes 2 before returning from 1. The provider can see
   2 first, or **never** see 1 if that listener returns an error. The source
   feed test already describes this stack (`services/state/feed/tests.rs:239-266`).
   A lifecycle stamp or a newer value supplies neither the missing operations
   nor their context. The incoming source instead rejects same-source reentry;
   it can still retire or fail after commit (`services/state.rs:671-746`).

### Where the pending records live

The proposed choice is **capture on commit, promote on demand**. Promotion
means offering an earlier, already captured event before a nested event that
needs it. It reuses the source member registrations and the provider's subscriber
entries. A separate producer-fed endpoint could attach a `PendingStateFeed`
per member. That preserves revision order, but `Feed::drain` defers recursive
delivery, catches listener panics, and can end on overflow
(`services/state/feed.rs:117-139,164-188`). A nested `publish` would return
before learning its own publisher failed. A separate *fallible* producer
dispatcher could call the endpoint before ordinary source listeners. It would
need its own member subscriptions and lifecycle cutover, and an earlier
subscriber could no longer unsubscribe the endpoint before its turn.

| Commit | Data held for the exact recipients, before any callback |
| --- | --- |
| Subscription admission | The snapshot, ordered weak origins, and the singleton registration stamp, taken with insertion. A new subscriber never receives an outstanding delta already in its baseline. |
| Lifecycle | Under the occupancy edit, retain the **complete original baseline** for `Replaced` or `Spawned`, or the exact removal, with context, stream/serial or keyed address, weak origin where present, and audience. Record it on each projected subscriber before old-owner effects. Never reconstruct C0 after C1 commits. |
| Source revision | Collect the existing source feeds first. From the same source-list snapshot, the sealed provider member entries capture original ops, sequence, context, exact producer/member/address and their projected audience **before the first source listener**. No user code runs in this pass. Their ordinary fallible delivery still runs at its original position. |

Each projected subscriber has one ordered deque for outstanding and inactive
delivery. Each offer has a result slot for the committing call. The event
retains data and weak identities, not the installation. A normal or nested
subscriber turn advances the queue through that turn's exact record, **one
item at a time**. For an inactive recipient, accepting the item transfers
it to receipt-owned replay and settles the producing call's slot. For an
active recipient, remove the head and mark its baseline exposed before calling
the listener outside borrows. Leave the suffix in the subscriber. A nested
delivery can claim the next item but never the one already in its callback.
The resumed outer turn checks its exact record before doing anything else.
Only unoffered work on the synchronous stack and existing inactive history
need storage; no provider-wide publication log survives the call.

If an exact removal or a newer installation overtakes a baseline before its
first offer, suppress only that unseen installation's segment. A State for a still-winning
but unoffered C promotes **C's captured C0**, then offers C1. A State already
captured for an exposed A goes *before* A's removal, even if the ordinary
provider listener is now inactive. Never send it as C State. A keyed close
still conveys its tombstone. An initial snapshot or a baseline already offered
to inactive replay counts as exposed: replay its plain history even if the
weak producer has died. Only a live origin grants selected access. A writer
used after A was detached produces no new A offer; compare with an A offer
that was captured while A was installed but had not yet reached its turn.

A lifecycle stamp belongs to its registration and advances on commit, not at
subscriber delivery. Locally captured singleton State names its installation.
These witnesses reject duplicates and old attempts; they do not order missing
data. In the trace above S2 gets C0, C1, admits at 1, then receives C2 on
that feed. Neither B nor an old `Unavailable` can arrive *after* C to reset
C's codec dictionary. No witness crosses the wire.

### The publisher compatibility gate

An active publisher panic belongs to the **call that committed the event**,
even if a nested call delivered it. A promoted C0 failure belongs to
`replace(C)`; a C1 failure belongs to `publish(C1)`. Charge each exactly once,
in subscriber order. Activation owns failures of inactive replay. No feed
reporter, background job, retry, or outermost drain may stand in for those
results. For incoming state the result is still `Accepted { sequence, delivery }`,
not a pre-commit rejection. Order here means publisher **entry**, not return
order. An adapter must accept the frame into its ordered output before calling
reentrant code, and deliver frames to its replica in that order. If an opaque
publisher calls `publish(2)` before saving 1, chord cannot both order its
private side effects and return 2's publisher error synchronously.

An exception does not say whether the publisher accepted the frame. If C0
never reached the receiver, C1 can have the sequence the old A expects.
The error oracles below concern *attempted calls*. Continuing exact replica
service after an ambiguous handoff requires the transport to invalidate
that receiver and obtain a fresh baseline. The generic endpoint cannot
acknowledge a remote receive, force it to retire over a failed channel, or
replay a possibly delivered frame.

**Blocker: full committed delivery and unchanged fail-fast reachability are
different contracts.** In trace 2 the earlier listener can choose whether to
fail *after* the nested `publish(2)` returns. To report a synchronous endpoint
failure for 2 and present `1, 2`, the endpoint must already have been called
for 1. If the earlier listener then fails, the current `?` would never have
called the provider for 1. If both listeners fail, the current path reports
only the earlier failure. No later filter or error slot can undo an extra call.
The same conflict exists if incoming retirement skips a remaining provider
listener. Ordinary source and value listeners must retain their existing
short-circuit behavior.

Here both endpoint calls panic with distinct markers (`E1`, `E2`). The
earlier source records the nested result without propagating it. These are
source-derived outcomes, not runtime observations:

Use two provider installations of the same mutable writer. A subscriber of
the first installation performs the nested publication; the endpoint belongs
to the second. Mutable source dispatch short-circuits between those provider
listeners. Provider fan-out within one registration instead collects failures.

| Earlier source returns for 1 | Endpoint entries today / proposed | Result of nested 2 | Result of outer 1 today / proposed |
| --- | --- | --- | --- |
| `Ok(())` | `2,1` / `1,2` | `Err(E2)` on both paths | `Err(E1)` on both paths |
| `Err(X)` | `2` / `1,2` | `Err(E2)` on both paths | `Err(X)` / errors `X` and `E1` |

For the exact-stream candidate, the committing frame would finish outstanding
projected deliveries even on that early exit and collect **its own** ordinary
and projection failures. This changes endpoint callback reachability and can
change the source's returned error. A loopback binding migrated to the
projected open also has ordinary replica observers: their callback timing
is observable even though direct source admission is correct. ADR 0011 does
not approve that compatibility change. Before implementation, review the two
continuations and double-failure oracle in Task 4 against the pinned
in-process contract, including the ordinary loopback view. Either establish
a permitted projection contract for this public endpoint, or specify what a
receiver can still select after a failed delivery and trace that narrower
contract without changing existing errors.
Until then the general endpoint promise and dependent work are blocked.

Ordering can also remove a legacy error. If S1 replaces B with C and the
endpoint panics only on B's baseline, legacy `replace(B)` resumes and returns
that error. Suppressing unseen B removes the callback and can return success.
Approval limited to additional calls or errors would not cover this change.

The final independent source review recommends preserving legacy calls and
errors. A selected-only contract is compatible in principle, but is not yet
designed. It must isolate ordinary loopback observers as well as provider
listeners. The existing subscribe wire carries no selected-projection flag;
renaming a client method alone cannot opt the remote endpoint in. The next
investigation must show one mixed legacy/selected trace, the result each caller
receives, and receiver-visible loss of authority after ambiguous delivery.
This is a decision boundary, not proof of a new transport or error policy.

There is also no lifecycle event for `provide` (`services/provider.rs:176-202`).
A *new* receipt gets its baseline. An existing receipt after `withdraw` cannot
learn a silently provided B0 from a B1 delta. Preserve the ordinary B1
publisher call and its synchronous error; a receiver without a baseline stays
unselectable. Exact history there resumes only on announced `replace` or a
new subscription. Following silent re-provision on the same receipt would
need a baseline and error contract of its own. An independent external sender
establishes only receipt order and address/sequence checks. A plausible next
singleton delta has no wire evidence of which producer sent it.

### Who owes the terminal and the open receipt

`withdraw` removes A before `emit`. S1 can dispose the provider while S2
still awaits `Unavailable`. Disposal sees no singleton, closes active
subscribers, and the outer loop skips S2 (`services/provider.rs:216-228,530-562,862-877`).
Closing the last keyed instance has the same gap (`:660-689`). Fence the
whole disposal set first. Then finish already committed offers to projected
subscribers **before provider-driven closure**, even on an empty registration.
For an active S2, offer the terminal once; for an inactive S2, seal the
receipt with its history and terminal for activation. A terminal already in
its listener has been offered; never wait for that listener to return to
itself. A nested dispose that helps an outer withdrawal does not acquire the
withdrawal's error. Explicit unsubscribe instead cancels all unentered offers.

The endpoint owns its subscription ID **before** it calls the provider. Put a
fresh reservation in the existing ID table. A duplicate, including one for a
different service, fails while it is opening. Unsubscribe or endpoint disposal
invalidates the exact reservation before invoking any unlink. On receipt,
check endpoint liveness and reservation identity; deposit the provider's
synchronous unlink there before activation. On loss, unlink the losing receipt
once. Check again after activation before returning the snapshot. A stale
listener cannot publish under a reused ID, and failure removes only its own
entry (`services/provider.rs:439-469,490-503,1032-1119`).

### Admit from the source that actually captured the operations

`MutableReplicatedState::publish` and `IncomingState::accept_with_status`
collect into **all original source feeds before any source callback**.
`services/provider.rs::emit` then calls subscribers sequentially. An earlier
subscriber can replace a producer before a later facade sees its last update.
Loopback therefore upgrades the snapshot-bound weak implementation, checks its
producer fences, and admits from its named `PublishedState`. After the flush
recheck the captured path and both owner chains. Release the temporary strong
implementation before returning. The source snapshot is authoritative and may
be ahead of the ordinary facade value.

External admission uses the installed `ReplicatedStateReplica` and its received
operations. It never acquires a local attachment or writer. Direct loopback
admission does not depend on projected publisher timing, nor does it repair
arbitrary reentrant delivery of ordinary value callbacks.

## Install completely or refuse selected access

The facade has `Vacant`, `Installing`, `Ready`, and `Quarantined` selected
states. A current replacement creates a fresh install identity and fences the
previous one **before the first fallible check**, even the singleton address
check in the listener. Only after all required members, kinds, and base batches
validate and hydrate can that identity become `Ready`. After each callback,
including a retirement drain or error report, compare the binding attempt and
install identity before writing another member, clearing, or committing.
Snapshot member lists before callback-producing clears. An obsolete operation
cannot change its successor.

If external B has a wrong address, a missing or duplicate member, a changed
kind, or an invalid base, report the ordinary error. Keep selected access
quarantined. Even a plausible B `State(n+1)` cannot enter A's active or pending
feed; ordinary replica handling may still report or apply received State.
State alone cannot restore selected authority. If external State arrives during
installation, the interrupted baseline also cannot establish selected authority.
Only a subsequent complete valid snapshot can. An addressed keyed replacement
reserves its key and retires the old generation before hydration. A failed
install never restores the old entry. Keep existing sequence-gap and stale-address
errors and checks. A local provider that rejects B *before committing a
replacement* has made no lifecycle change; A remains live.

## Give each subscription attempt its own close

`consumer.rs::start_singleton` currently yields after receiving a subscription
and before storing it. `drive_start_now` and `settle_stored` write an old result
back to a shared cell. Both paths can lose custody under reentry. The proposal
gives each acquired service an attempt with its own revision, start job, and
single-use close action.

- Register the attempt before invoking the transport. On receipt split the
  result and deposit its close on **that attempt**, before the singleton yield,
  validation, hydration, any observer, or activation. If obsolete, transfer it
  directly to cleanup. A callback never has to take a subscription out just
  to activate it.
- At the start of rebind, disposal, or last-observer removal, invalidate the
  initiating revisions and detach their resources before clear, reset, wake, or
  close. For a whole-binding operation, prepare the entire affected set first.
  Never take resources from a slot by reading its revision *after* a callback.
- An issued open may already own a listener and a remote subscription request.
  `pi-client` registers and sends before it awaits the receipt that supplies
  `close`. Give the issued open and each resulting close its own job. A shared
  cleanup list retains detached jobs; a job never owns the list. A normal
  `binding.dispose(ctx)` returns an owned future: obtain it before releasing
  the last binding handle, then drive it to completion. It retains the ordinary
  core and its cleanup list through late receipt, unsubscribe, and close
  acknowledgement. It needs neither `ready` nor another binding clone.
- A public `dispose` called or polled inside the same binding's open, close,
  or transition work is a **fence and handoff**, not a join. Its first poll
  fences and transfers outstanding work. Already obtained in-process closes
  can unlink synchronously; it does not wait on any same-binding job.
  An opaque close may itself await this acknowledgement. If it delegates that
  wait, it must **create the handoff inside its active poll** and pass the
  resulting future to the helper. The helper can poll that handoff later.
  Only an outside disposal driver joins the actual opens and closes, including
  those added by a late receipt, and reports their errors. Repeated disposal
  honors this distinction even after `disposed` is set. Transitions hold no
  unregistered cleanup and are never dependencies of that join. If the helper
  first *creates* a disposal after the close poll has returned, it looks like
  an outside join. A close waiting on that helper can deadlock. Poll depth
  identifies a stack, not causality between opaque futures.
- Initial validation, hydration, or activation failure fences the failing
  attempt and closes it once. A malformed *live replacement* instead leaves
  the subscription listening for a valid snapshot. Only the current attempt
  may publish readiness, start another keyed observer, or change a facade.
  The initiating caller still receives its own cleanup failure.

`ready` and `rebind` can drive detached jobs while the core lives. An open
that returns an error supplies no close: the transport owns cleanup of its
provisional allocation. A synchronous stop or final ordinary-core drop can
run immediately available cleanup. Bare drop cannot finish an arbitrary
pending **open or close**: a connected legacy
transport can retain its listener or remote subscription, even if its eventual
close is synchronous. Dropping the only disposal future also gives no progress
guarantee. The future native owner must retain and drive a non-reentrant
disposal to its result, including on cancellation. A transport that never
settles keeps that join pending. Chord starts no executor.

Candidate activation reads the old graph's installed slots until cutover.
If the candidate acquired an old producer's feed, its consumer signal stops
forwarding immediately; reverse cleanup drops that feed later. Candidate
producer retirement cannot end it. Successful candidate cleanup leaves the
old graph and independently held old feeds live.
Failed cleanup and post-cutover failure retain the kernel's affected-host abort.

The [implementation plan](../superpowers/plans/2026-12-08-selected-service-ownership.md)
maps each review finding to a task and CI assertion. The publisher contract,
independent review, and operator approval remain open. This unit adds no native
IDs, second router, raw launcher, or dependencies.
