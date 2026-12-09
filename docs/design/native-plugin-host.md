# Native plugin host ownership

This design implements the host half of
[Native chord plugins: host dispatch and lifecycle proxies](https://github.com/PhillipChaffee/pi-rust/issues/232).
The accepted product contract remains
[ADR 0011](../adr/0011-native-chord-plugin-contract.md).
This document describes the selected implementation, not completed runtime support.

## Usage determines the boundary

The async native loader returns ordinary chord `LoadedFacets`.
Callers submit its definitions to the existing facet host, then use the host's
ordinary reload and disposal operations.
Synchronous checked-plan replay performs no process I/O.

```text
NativeFacetLoader::load()
    -> LoadedFacets { facets, dispose }
create_facet_host(existing facets + native facets)
    -> ordinary ServiceView consumers
FacetHost::reload(replacement facets)
FacetHost::dispose()
```

The host loader remains crate-private until artifact verification and execution
consent arrive.
Known-child fixtures use test-only launch code.
No public arbitrary executable launcher or process-handle constructor is added.

## Owner objects hold authority

One local connection multiplexes frames and pending requests.
Facet, instance, observation, subscription, and callback owners hold their own
grants and cleanup.
Weak routing indexes locate these owners without extending their lifetime.
Chord remains the sole service graph and provider-selection authority.

| Owner | Responsibility |
| --- | --- |
| Entry | Exact compatibility, generation, isolated execution domain, and explicit process holds. |
| Connection | Framing, bounded ordered output, request correlation, cancellation, and local future progress. |
| Facet | Checked declarations, runtime access, activation, and prepared-plan custody. |
| Scope | Exact facet, instance, or observation grants and their owned resources. |
| State source | Sole child-authoritative ingress and accepted revision. |
| Subscription | Exact producer, original batches, snapshot acknowledgement, and unavailable acknowledgement. |
| Process supervisor | Sole OS child handle, exit grace, kill escalation, and reap result. |

```mermaid
flowchart TD
    G[Chord graph] --> F[Checked native facets]
    F --> O[Exact owner scopes]
    O --> M[Duplex connection]
    M <--> C[Native child]
    M --> R[Independent process supervisor]
```

The connection runs local futures without awaiting a reply inside its read loop.
Only the process supervisor requires a Send task.
No mutable borrow spans a chord call, user closure, unsubscribe callback, or await.

## Required generic chord support

All chord additions remain independent of native protocol and product types.
They preserve existing in-process callers.

- Weak runtime access and immediate scope-retirement notification prevent retained
  bridge objects from retaining the graph or using a retired scope during cutover.
- A checked state read slot does not claim publication ownership.
  Providing or spawning that source establishes its independently retiring owner.
- Structured publication acceptance distinguishes rejection from an accepted
  revision whose downstream delivery failed.
- A guarded selected-service handle exposes an immutable typed attachment and an
  exact state feed without creating a second provider router.
- State feeds preserve the producer's original operations and sequence.
  Replacement invalidates the old feed rather than silently changing its producer.
- A failed remote keyed-spawn notification removes the exact inserted entry.
  Cleanup reports delivery failures without promising rollback of listener effects.
  Reentrant listener calls retain synchronous completion and error propagation.
  A later subscriber cannot receive an obsolete keyed spawn after a replacement.

The selected-service and state-feed APIs are an architectural proof gate.
Implementation must prove local, loopback, and external-facade behavior before
depending on those APIs.
Value-only subscriptions are not a substitute for original operation batches.

## Required child lifecycle corrections

The v1 frame schema stays private and unchanged.
Failed or cancelled activation retains a fenced phase that permits one mandatory
retirement request to join cleanup.
The activation error and cleanup error remain separate results.

An admitted subscription retains bounded draining metadata after its owner is
fenced.
Exact late deltas receive a failed delivery acknowledgement without reviving that
owner.
Unknown, foreign, or malformed traffic still fails the generation.

## Ordering and cleanup

- Each facet compiles one base owned cleanup first and one activation bridge.
  The bridge binds, starts observations, and activates once.
- A spawned instance becomes callable only after its successful spawn reply is in
  the provider child's ordered output.
- Observation callbacks synchronously remove aborted incarnations before granting
  a successor.
- A snapshot acknowledgement precedes every delta.
  Collected revisions precede the corresponding unavailable notification.
- Retirement immediately fences the exact scope and its descendants.
  Known stale traffic cannot gain replacement authority.
- Prepared definitions and valid callback leases hold explicit process pins.
  Partial replacement releases only replaced owners.
- Last-owner disposal joins bounded protocol cleanup and process reaping.
  Unexpected exit fails affected calls without replay or automatic restart.
- Dropping a loader, preparation future, or local driver transfers cleanup to a
  responsible finalizer.
  The process supervisor survives destruction of the local executor.

## Synthesis decision

Two independent sketches compared a central actor-owned registry with exact
owner objects over a multiplexed connection.
Parent source inspection and an independent Kimi K3.1 Pro review both selected
the owner-object design.

| Criterion | Central registry | Owner objects |
| --- | --- | --- |
| Reentrant progress | Pending requests do not block reads. | Pending requests do not block reads, with explicit activation admission. |
| State identity | Value subscriptions omit original operations and local replacement. | Guarded exact feeds retain operations and producer identity. |
| Failed activation | Existing detached cleanup cannot acknowledge later retirement. | Fenced failed activation joins mandatory cleanup. |
| Launch authority | Public unverified launcher bypasses the future consent path. | Host loading stays crate-private with test-only launch code. |
| Implementation cost | Smaller, but incomplete against the accepted contract. | Larger generic changes require separate verified units. |

The selected design takes two compatible details from the central-registry sketch.
A private duplex-preparation function supports deterministic protocol tests.
A private timeout value owns handshake, cleanup, write, and exit deadlines.
It does not take the parallel typed-call ticket router, value-replacement fallback,
or public unverified launcher.

## Verification and delivery units

Implementation proceeds through independently verified changes.
No unit alone completes the ticket.

1. Generic chord lifetime, publication-ownership, acceptance, and exact spawn
   cleanup corrections.
2. Original-operation feed admission and ordered delivery, then guarded
   selected-service attachments and exact producer ownership.
3. Child failed-activation retirement and late-state draining.
4. Private host preparation, duplex dispatch, owner grants, and process supervision.
5. Native method, callback, state, keyed-observation, cancellation, partial-reload,
   crash, and bounded-teardown acceptance fixtures.

Local verification is limited to check, formatting, and Clippy.
CI owns runtime tests, coverage, documentation, and hygiene gates.
No coverage threshold or required approval is weakened.

Real-child fixtures must be discoverable by the pinned nextest runner.
A custom fixture target supports test listing and exact test selection before it
can count as runtime evidence.
The [nextest custom-harness contract](https://nexte.st/docs/design/custom-test-harnesses/)
defines that interface.

The ticket remains open until required review and CI pass and the implementation
merges.
Product adapters, artifact verification, execution consent, and package-selection
integration remain downstream.

## State feeds precede selection wiring

Stable `ServiceView` and `RemoteFacade` handles follow replacements.
A native subscription instead needs one producer incarnation and its original
operation batches.
Ordinary value subscriptions cannot reconstruct those batches.

Two implementation sketches compared a retained selected-producer capability
with a borrowed selection that admits an owned subscription.
The borrowed selection exposes less retained authority.
The selected implementation combines that interface with batch capture before
callbacks, rather than a fallible delivery journal that changes existing
synchronous source-listener behavior.

The first implementation unit establishes the state-feed foundation.
It does not yet establish selected-provider authority or attachment propagation.

- Admission captures a complete snapshot and registers an inactive feed without
  invoking its listener.
- A pending feed buffers original publications until its owner activates it after
  the snapshot acknowledgement.
- Publication captures the original operations and producer sequence into every
  admitted feed before any callback can publish again.
- Delivery runs outside state locks and mutable borrows.
  Nested publication cannot overtake an older batch in another feed.
- Buffer exhaustion terminates the affected feed explicitly.
  Dropping a pending or active subscription releases only that registration.
- Replica clear or replacement ends its old feeds rather than hydrating them
  from the successor.
- An incoming source's own scope retirement ends its feeds even while a caller
  retains the source.
- Under unwinding panic semantics, feed delivery catches listener and
  error-reporter panics so other feeds can drain.
  This does not cover panic-abort builds or panicking resource destructors.
- Existing fallible source-listener delivery and incoming publication acceptance
  remain separate from feed delivery.

After the foundation passes CI, selected-service wiring must preserve every
layered access gate and fence the producer independently of the consumer.
Loopback provenance must accompany the exact selected subscription snapshot and
updates, not come from a later lookup that could find a replacement.
External facades can provide exact feeds without process-local attachments.

The foundation changes no native protocol, provider routing, artifact checks, or
execution-consent policy.
The local, loopback, and external selected-service proof gate remains required.

The proposed
[selected-service ownership design](selected-service-ownership.md)
borrows the graph's selection. Loopback admits from the exact source captured
with its subscription, so the feed baseline can lead the ordinary facade.
Chord's proposed endpoint captures the committed baseline and original deltas
before a callback can publish again. Its [failure contract remains open](selected-service-ownership.md#the-publisher-compatibility-gate):
ordered delivery can reach a publisher that an earlier source error would skip.
External bindings admit from a complete, valid replica in receipt order.
Cutover marks all retiring signals and fences their feeds before waking a waiter.
Last binding-handle drop ends selected access; retained ordinary views keep
their original gates. The bridge checks its consumer signal before activation
and forwarding. The native owner must drive outside disposal through all
pending opens and closes; a delegated close can await only a handoff created
inside the binding's active poll.
The [implementation plan](../superpowers/plans/2026-12-08-selected-service-ownership.md)
gives the decision traces and CI cases for this prerequisite.
