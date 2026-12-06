# Native chord plugins use a host-owned graph and a process bridge

**Decision accepted. Runtime implementation remains pending.**

The human-approved policies live on
[Decide native chord plugin execution and artifact loading](https://github.com/PhillipChaffee/pi-rust/issues/227).
This document joins those policies to the accepted implementation contract. It does
not claim an implemented protocol, an executable plugin, or runtime verification.
The parity target is upstream commit
`60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.

## Policies

- Third-party chord plugins run as native child processes through a chord-specific
  contract, separate from extensions. No JavaScript runtime, WebAssembly runtime,
  or dynamic-library loading is introduced.
- Support explicit local Cargo builds with a committed lockfile and prebuilt
  executables for the receiving target. Never automatically compile
  server-supplied source.
- Before a client executes server-delivered plugin code, require local approval
  bound to the verified executable bytes. Changed bytes require renewed approval,
  including after a development rebuild. Connection trust is not execution consent.
- Plugins run without an enforced sandbox in this effort. Plugin and build code
  retain the user's operating-system permissions.
- A crash fails affected calls and disables that generation until explicit reload.
  Do not automatically restart it or retry calls whose effects may have happened.
  Keep unrelated sessions running.
- At plugin process boundaries, use awaitable native equivalents instead of
  promising same-call-stack callback timing or arbitrary shared-object identity.
  Preserve results, errors, cancellation, state ordering, ownership, and cleanup.
  Existing in-process chord behavior and its upstream suites remain unchanged.

Approval records cover the
[execution boundary](https://github.com/PhillipChaffee/pi-rust/issues/227#issuecomment-7448448700),
[distribution and consent](https://github.com/PhillipChaffee/pi-rust/issues/227#issuecomment-7448759394),
[sandbox and recovery](https://github.com/PhillipChaffee/pi-rust/issues/227#issuecomment-7448806946),
and
[native compatibility boundary](https://github.com/PhillipChaffee/pi-rust/issues/227#issuecomment-7449497935).
The
[complete design approval](https://github.com/PhillipChaffee/pi-rust/issues/227#issuecomment-7449688798)
accepts the combined contract.

## Keep one host-owned facet graph

Each existing host domain owns one logical graph containing built-in facets and
proxies for native child facets. The host validates dependencies, cycles,
providers, member shapes, and activation order. It also owns stable consumer slots,
keyed instance identity, and reload cutover.

Each child owns its closures, captures, producer state, local values, and cleanup
callbacks. Synchronous child setup records the complete declaration plan before
the async loader returns. Host replay performs no process I/O and starts no nested
runtime. Service access remains lifecycle-gated.

```mermaid
flowchart LR
    L[Async loader] --> G[Host-owned facet graph]
    G --> P[Native facet proxies]
    P <--> C[Plugin child]
    C <--> A[Host UI and command adapters]
```

The plan includes every setup operation and runtime resource operation, not just
provide and use. Preparation must reject malformed declarations. Checked replay
or a fallible preparation path must propagate failure without ignored results or
host panics.

Raw local values can remain direct objects within their owning child. A
cross-process service needs serializable data or a declared typed capability
adapter. Unsupported cross-process local-value edges fail before activation.
An opaque identifier alone is not an adapter.

First-party facets compiled into pi keep ordinary in-process composition.

## Keep the SDK inside coding-agent

The public SDK belongs under `pi-coding-agent::experimental::plugin`. Process
handles, frame types, generation identifiers, and consent storage remain private.
Do not add an SDK crate or a shared-types crate.

The target entry points are schematic, not active APIs:

```text
serve(PluginDefinition) -> Result<(), PluginError>
facet_loader(PluginBundle, PluginEntry, ExecutionPolicy, LocalCapabilities)
    -> NativeFacetLoader
```

`NativeFacetLoader` implements the existing async `FacetLoader`. Loading owns
artifact validation, consent, process startup, handshake, declaration preparation,
and failure cleanup. Its disposal joins ordinary host reload and shutdown.

Keep chord independent of product and transport crates. Any checked-preparation
or bridge/state-target support there remains generic. Product processes, codecs,
builds, receipts, and adapters belong in coding-agent. When native loading lands,
migrate callers off the misleading production source-text execution path.

## Preserve services and callback ownership

Reuse chord service identities, method payloads, singleton and keyed modes, and
state replication semantics. Process-local capabilities do not enter the ordinary
remote-session catalogue.

The host owns the command registry and UI. Typed adapters cover command
registration, replacement, listing, subscription, execution, completion, and
idempotent cleanup. Preserve absent and null results and staged replacement
ownership. Presentation UI exposes the pinned select and status operations, not
arbitrary terminal components.

Initial subscription data precedes later updates. Acknowledgements and publication
barriers define causal ordering at await points. The child's producer remains the
only writable state authority. Host replicas preserve existing snapshot, delta,
sequence, and keyed-generation checks rather than guessing through gaps.

Scope calls, callbacks, subscriptions, leases, state frames, and cancellation to
their child generation and facet or service instance. Retirement revokes that
scope. Late messages cannot mutate a replacement generation.

Both directions continue dispatch while replies are pending. A child awaiting a
host UI or service call must not deadlock a reader or a connection-wide request
lock. Context transfers serializable invocation data and cancellation identity,
not arbitrary local objects. Cancellation does not roll back completed effects.

## Use a separate, exact-version process protocol

Use a dedicated CBOR conversation over stdin and stdout with pi-protocol's
four-byte framing and 16 MiB limit. Stderr carries diagnostics, never protocol.
The native plugin version is separate from extension and remote-session versions.

Start with an exact `NATIVE_PLUGIN_PROTOCOL_VERSION = 1` match among the manifest,
host, and child hello. Refuse unsupported versions without rewriting receipts or
implicitly rebuilding code. Handshake precedes binding and activation, not the
execution of the child itself.

The private schema covers entry selection, declaration preparation, lifecycle
grants, method calls and replies, cancellation, keyed instances, state delivery,
capability invocation and release, and disposal. Derive codecs and identifier
rules from one schema.

One loader generation owns one child for each selected package entry within its
host domain. Do not silently share authority or lifecycle across unrelated sessions
through a global child cache.

## Bind artifacts and consent to executed bytes

A versioned manifest identifies the plugin, optional session and presentation
entries, target variants, fixed executable paths, lengths, SHA-256 digests, and
exact plugin and bridge compatibility. Initial compatibility is exact, not an
unproven version range.

Check architecture, operating system, ABI, and declared runtime baseline. The
server offers presentation variants for the client's target. An absent optional
entry means no facets. A present entry with no compatible executable produces a
build/install error, never a source build or wrong-target fallback.

Explicit source builds use the committed `Cargo.lock` with `--locked`. Build
scripts and procedural macros execute with user permissions. A lockfile is neither
a sandbox nor proof of reproducible executable bytes.

The receiver validates bounded metadata and bytes, paths, symlink escapes, lengths,
digests, target, and compatibility. Stage content in client-owned storage. The
launcher must verify the same bytes it executes. Platform-specific handling of
changes between verification and execution remains an implementation acceptance
gate, not a proved property.

Require client consent before any server-delivered child starts, including probes
and handshakes. Display the plugin, entry, origin, target, digest, and permissions.
Authorization is client-owned. A server cannot provide consent, and caching a
download at a local path cannot bypass its server-origin approval requirement.

A manifest compatibility refusal prevents spawn. A child hello mismatch is
detectable only after spawn. It prevents binding and activation and triggers
cleanup. Do not claim that a failed handshake proves no child code ran.

## Preserve local staging without promising global rollback

Keep provider-before-consumer activation and reverse disposal under the host
graph. Activate a prepared candidate before cutover, preserving existing
live-provider reads and command replacement behavior during staging.

Candidate failure disposes its resources and preserves the old generation where
the existing kernel does so. Cleanup failure and post-cutover failure retain the
kernel's affected-host abort behavior. External activation effects are not rolled
back.

Preserve stable consumer handles according to existing chord semantics. Do not
promise that every retained source-state object becomes a new producer. Fence
retired keyed instances and callbacks.

A child remains alive while an unchanged facet or valid callback lease owns it.
Replacing part of a bundle cannot terminate its surviving facets. Reap the retired
child after its owners release it or the affected host shuts down.

Distributed reload remains ordered server build, worker reload, then client
presentation reload. Report stage failure and partial success honestly. A later
client approval refusal is not a global rollback.

Shutdown requests disposal, closes the channel, waits a bounded grace, then
terminates and reaps the child. Startup failures own cleanup too.

## Why the host-owned design

The host-owned design avoids the second graph coordinator and exported per-record
kernel control that federated child-owned graphs require. Its acceptance cases
still cover cross-boundary cycles, interleaved activation, reads through live old
providers, unchanged-facet child lifetime, and partial distributed failure.

Independent source-only hosts cannot validate the whole graph. Blocking setup IPC
cannot preserve the local runtime contract. Arbitrary local objects cannot become
cross-process values merely by assigning callback IDs. A separate public SDK crate
would contradict ADR 0003's ownership. These alternatives are excluded.

## Sequence implementation behind CI evidence

Implementation follows these reviewable units under the remote-stack parent:

1. [Native chord plugins: checked facet preparation and state bridges](https://github.com/PhillipChaffee/pi-rust/issues/230).
   Add generic checked preparation and bridge/state-target support. Preserve
   in-process chord suites. Cover graph cycles, interleaved activation, setup
   rejection, and keyed lifecycle.
2. [Native chord plugins: protocol vocabulary and child SDK](https://github.com/PhillipChaffee/pi-rust/issues/231).
   Add the plugin codec and child SDK. Cover complete synchronous setup recording,
   frame rejection, and native API ownership through deterministic fixtures.
3. [Native chord plugins: host dispatch and lifecycle proxies](https://github.com/PhillipChaffee/pi-rust/issues/232).
   Add the duplex host and lifecycle proxies. Real native fixtures must provide
   and consume a non-hardcoded service, replicate state, and exercise reentry,
   cancellation, malformed frames, and stale identifiers.
4. [Native chord plugins: presentation and command capability adapters](https://github.com/PhillipChaffee/pi-rust/issues/233).
   Add product UI and command adapters. Cover completion, listing, subscription,
   cleanup, state ordering, stale generations, and refused local-value edges.
5. [Native chord plugins: native artifacts, builds, and execution consent](https://github.com/PhillipChaffee/pi-rust/issues/234).
   Add artifact, explicit build, consent, and loader integration. Cover target
   refusal, tampering, denied consent, changed-byte approval, cached origin, and
   the different manifest and hello failure stages.
6. [Native chord plugins: package selection, reload, and native-child parity](https://github.com/PhillipChaffee/pi-rust/issues/235).
   Integrate package selection, reload, and process ownership. Cover failed
   candidates, live-old-provider reads, stable consumers, surviving facets,
   partial reload, crash without replay, explicit recovery, and no orphan child.

Port the pinned `experimental-presentation-facets.test.ts`,
`experimental-slash-commands.test.ts`, and `experimental-plugin-reload.test.ts`.
Document approved native boundary restatements case by case. Do not silently drop
cases.

All runtime verification is CI-only. Read back required checks, review approval,
and merge state before closing implementation tickets. The remote-stack parent
remains open until its whole scope is complete.
