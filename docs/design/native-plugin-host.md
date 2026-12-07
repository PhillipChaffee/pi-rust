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
2. Guarded selected-service attachments and original-operation feeds.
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
