# Native plugin child SDK

The experimental child SDK records native facet declarations and serves one exact
plugin entry over stdin and stdout. It does not load executables or install host
graph proxies. ADR 0011 owns the process-boundary policy.

## Authoring

Use `pi_coding_agent::experimental::plugin`. `PluginDefinition::new` requires the
plugin identity, exact release, and exact bridge compatibility. The host selection
must match all three and native protocol version 1. This is a check after child
execution has started, not executable approval or a manifest check before spawn.

`Data<T>` contains application data. `Callback<A, R>` contains typed authority.
Serde cannot turn an ID-shaped JSON object into a callback. `Presence::Absent`
is different from `Presence::Present(Data(serde_json::Value::Null))`.

Service builders freeze member shapes. A descriptor from another builder cannot
be installed or invoked, even if its spelling matches. Setup retains actual
closures and objects; it never serializes a chord `FacetPlan`.

The conversation drives local user futures alongside its reader and writer.
A method awaiting a host call therefore leaves callback reentry available.
Subscription snapshots bind an exact producer and keyed instance, when present.
Updates cannot change that identity. Source unavailability closes the old stream
after queued updates. A new subscription resolves the retained service view again.
State edits validate buffered commands against shadow data before replaying them
on the authoritative chord tracker. Publications contain the tracker's original
flushed operations. A delivery error after acceptance consumes that sequence.

Read-only producer sources remain readable after retirement. Writes and new
authority require a live owner. Local-value reads await the host's selection of
an exact child object, then synchronously borrow that retained object. They do
not serialize raw objects or choose a provider by service-name lookup.

## Future host integration

Issue 232 owns real host proxies and their async preparation. Issue 234 owns
executable validation, consent, startup, and an async `FacetLoader` implementation.
There is no public placeholder loader in this SDK.

The intended integration is schematic, not an implemented function:

```text
facet_loader(bundle, entry, execution_policy, local_capabilities)
    -> NativeFacetLoader
NativeFacetLoader::load()
    -> local future of Result<LoadedFacets, ChordError>
```

Loading must finish the handshake and receive complete declarations before
constructing checked chord definitions. Checked replay must remain synchronous,
fallible, and free of IPC, blocking waits, or nested runtimes.

The mapping must exhaustively match every native declaration in original order:

| Native declaration | Checked chord declaration |
| --- | --- |
| Provide | Provide with prepared proxy members |
| ProvideMany | ProvideMany with the checked keyed shape |
| Use | Use retaining its host slot |
| Observe | Observe with an enqueueing host observation proxy |
| State | State with the incoming read-only source |
| LocalState | State with the incoming read-only source |
| Own | Own with its disposal proxy |
| Activate | Activate with its awaitable activation proxy |
| Deactivate | Deactivate with its teardown proxy |

LocalState deliberately maps to State. The child creates the only writer during
setup; creating a second host-local writer would violate the accepted boundary.
The mapping preserves declaration position, initial producer sequence, runtime
read access, and cleanup ownership, including unexported sources.

The host remains responsible for whole-graph provider, cycle, dependency, domain,
and activation checks. Own cleanup uses the reverse effect stack. Deactivate
cleanup follows declaration order. Failed or abandoned preparation must retain
unattempted cleanup and must never replay a possibly side-effecting call.

Observation grants include the exact subscription and graph instance. Two
observers can watch the same instance without sharing the lifetime of their
callbacks or runtime resources. Closing one observation revokes only its grants.

Cleanup is cooperative and bounded. If a cleanup stalls past the grace period,
the SDK attempts each remaining cleanup once without waiting and reports failure.
It does not claim successful disposal of arbitrary pending user futures.
