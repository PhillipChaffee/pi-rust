# Third-party extensions speak a versioned CBOR session over stdio

Decision, at upstream pin `60e7e76`, extending [ADR 0007](0007-rust-native-extension-mechanism.md): an installed extension is a child process whose stdin/stdout carry one framed CBOR session; the host (`pi-coding-agent`'s `extensions::host` module) spawns it, handshakes, binds its declarations into the in-process `Extension` record, and proxies every dispatch back over the wire. First-party compile-ins keep registering in-process and never touch the wire.

## Substrate

The following production sections describe active v1. The approved inactive
v2 contract is specified separately below.

Frames are pi-protocol's 4-byte big-endian length prefix plus one definite-length CBOR item ([`pi_protocol::framing`]), under its 16 MiB frame cap and full rejection surface (indefinite lengths, tags, break markers, duplicate keys, trailing data). stderr is diagnostics, forwarded verbatim and never parsed. The wire version is `EXTENSION_PROTOCOL_VERSION: u64 = 1`, its own constant: the remote-session `PROTOCOL_VERSION` (8) versions a different system, and [ADR 0007](0007-rust-native-extension-mechanism.md) keeps the two separate.

Every frame is a CBOR `map` with a `type` text discriminator. Payload fields carry the upstream TypeScript JSON shape: `serde_json::Value` on both sides, converted to and from `CborValue` by an integer-preserving bridge (integral numbers in `i64` range become `Int`; everything else `Float`). pi-protocol's remote-envelope conversion is not reused: it encodes every JSON number as a CBOR float, which type-shifts integers on the return trip. A JSON payload that is not strict JSON (unrepresentable numbers, byte strings) fails the frame.

## Handshake

1. Child → host: `hello { protocol_version, extension: { name, version } }`.
2. Host compares `protocol_version` with its constant and with the receipt. Mismatch or a refused receipt → `hello_error { code, message }`, close, fail closed. This mirrors the server's `hello_error` behavior.
3. Host → child: `welcome { protocol_version }`.
4. Child → host: zero or more registration frames, then `ready`.
5. Host → child: dispatch only after `ready`.

Registration frames: `register_event { channel }`, `register_tool { tool }`, `register_command { command }`, `register_flag { flag }`, `register_provider { provider }`. `tool` carries the declarative `ToolDefinition` fields (name, label, description, prompt snippet/guidelines, JSON-Schema parameters, constrained sampling, render shell, execution mode); `execute` and `prepare_arguments` are wire calls, not values.

## Dispatch and context

Each dispatch opens a call scope keyed by a host-assigned `call` id:

- `call_event { call, channel, payload }` → `call_result { call, result }` or `call_error { call, code, message, stack? }`.
- `call_tool { call, tool, tool_call_id, params, context }` → `call_update { call, update }` frames, then `call_result`. `context` is the serializable `ExtensionContext` snapshot (cwd, model, thinking level, session ids).
- `call_command { call, name, args }` → `call_result` / `call_error`.
- `call_provider { call, provider, request }` → `stream_event { call, event }` frames, then `stream_end { call }` or `call_error`.

Inside a scope the child reaches host state with request/response frames:

- `context_call { call, id, method, params? }` → `context_result { call, id, value }` / `context_error`.
- `ui_call { call, id, method, params? }` → `ui_result` / `ui_error`.

Methods are a versioned whitelist (`cwd`, `mode`, `has_ui`, model/thinking/scoped-model queries, `is_idle`, `is_project_trusted`, `has_pending_messages`, `get_context_usage`, `get_system_prompt`, `get_system_prompt_options`, `compact`, `abort`, `shutdown`, `get_signal`, plus `session.*` and `models.*` namespaces for the session-manager and model-registry reads). An unknown or unimplemented method answers `unsupported` or `unknown_method` in the scope, never a protocol failure, so additive methods do not bump the wire version. UI mutators stay [the interactive ticket's](https://github.com/PhillipChaffee/pi-rust/issues/132) surface; without a bound UI, `has_ui` is false and UI calls answer `unsupported`.

Signals: `get_signal` returns `{ signal: id }` scoped to its call; the host pushes `signal { call, signal, aborted: true }` when it trips, and the SDK flips its local signal. Handler failures are reported through the runner's error listener and read as `HandlerResult::None`, matching the in-process contract; the per-channel merge semantics stay host-side.

## Lifecycle

A handshake timeout, malformed frame, or early exit fails closed: the extension is reported as a load error or a dispatch diagnostic, and its handlers are skipped for the rest of the session (no automatic respawn until reload). An exit mid-call fails that call with `extension_exited`. Shutdown sends `shutdown`, closes stdin, waits a bounded grace, then kills the child; `Drop` does the same so a replaced session leaves no orphan.

The loader's `LoadExtensionsFn` seam owns the cache: one live session per resolved path, reused across the pre-trust and final load passes (so a trusted project never double-spawns), invalidated on cwd change or reload, and shut down for paths that leave the set. Cache state is loader-owned, not global.

Receipts gate installed paths only: verify every file's sha256 and the recorded protocol version before every spawn, fail closed on any byte or version change. Explicit local paths load in place without a receipt; first-party compile-ins bypass the process entirely. Sandbox enforcement stays deferred per [ADR 0007](0007-rust-native-extension-mechanism.md).

The child SDK is this crate's `extensions::host` module ([ADR 0003](0003-crate-graph-and-porting-route.md) adds no crate), published with the workspace ([ADR 0008](0008-pi-crates-publish-to-crates-io.md)), so an extension crate's `main` hands a factory to `host::serve` and the SDK runs the session.

## Approved inactive v2 contract

[The lifecycle decision](https://github.com/PhillipChaffee/pi-rust/issues/221)
requires full command-context parity at upstream
`60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.
The `extensions::host::v2` namespace prepares that contract for
[#223](https://github.com/PhillipChaffee/pi-rust/issues/223).
It does not change the active `EXTENSION_PROTOCOL_VERSION = 1`, the production
handshake, installed receipts, spawn validation, or v1 dispatch.

The namespace contains typed envelopes, structural codecs, a pure connection
validator, borrowed setup callbacks, and command/continuation traits.
Its inactive caller-polled transport owns a child and validates both directions.
Application futures run without transport ownership and may be non-Send.
Ordinary admission closes at retirement while admitted request chains finish.
Explicit shutdown interrupts pending work independently of callbacks and pipe
writes. A separate process supervisor retains reaping ownership after the
shutdown deadline; the result reports whether reaping completed.
Closed-root compaction preserves connection-wide allocation counters.
The explicit inactive loader binds command-capable `new_session` requests
with optional setup to the real runtime and retains independent cleanup
ownership. It rejects continuations, other lifecycle actions, and unsupported
declarations before session mutation.
There is no v2 child SDK serve loop or production activation.
These transport changes belong to
[#224](https://github.com/PhillipChaffee/pi-rust/issues/224).
[#225](https://github.com/PhillipChaffee/pi-rust/issues/225) owns runtime binding,
real-child parity tests, and activation.
The inline setup-failure contract is recorded in
[#226](https://github.com/PhillipChaffee/pi-rust/issues/226).

### Encoding and identities

V2 reuses the CBOR codec, integer-preserving JSON bridge, four-byte framing,
and 16 MiB limit. Every closed record rejects unknown fields.
Optional fields marked `?` below must be absent rather than null.
Open domain payloads retain their existing JSON meanings.
The ten-field manager transfer uses required nullable path and leaf fields.

All protocol identities are positive integers no greater than
`9007199254740991`, including identities nested inside records.
`call`, `request`, `registration`, `invocation`, and `generation` are distinct
Rust types and distinct namespaces.
Call, invocation, request, and registration counters are connection-wide,
consecutive from one, without reuse or wraparound.
The host selects the initial generation and advances it consecutively.
Ordinary user-facing tool-call strings are not protocol identities.

The following records specify ownership.

| Record | Exact fields |
| --- | --- |
| `ScopeId` | `{type:"dispatch",id:call}` or `{type:"continuation",id:invocation}` |
| `Access` | `{call,scope:ScopeId,generation}` |
| `RequestKey` | `{scope:ScopeId,request}` |
| `CallbackAddress` | `{owner:RequestKey,registration,invocation,generation}` |
| `RemoteError` | `{code:string,message:string,stack?:string}` |
| `CallbackOutcome` | `{type:"ok"}` or `{type:"error",error:RemoteError}` |
| `LifecycleValue` | `{type:"unit"}` or `{type:"replacement",cancelled:boolean}` |
| `ContextSnapshot` | `{cwd:string,model?:Model,thinkingLevel?:ThinkingLevel,sessionId?:string,sessionFile?:string}` using existing model and thinking-level schemas |

Registration IDs are one-shot callback offers embedded in their owning
lifecycle action. A request consumes setup first, then with_session, in
allocation order. No separate registration frame or registration acknowledgement
exists. The host allocates a distinct invocation ID only when it invokes an offer.

### Exact frame vocabulary

Each row lists every field in addition to the `type` discriminator.
`H` means host to child. `C` means child to host.

| Type | Direction | Fields |
| --- | --- | --- |
| `hello` | C | `protocol_version:2,name:string,version:string` |
| `welcome` | H | `protocol_version:2` |
| `hello_error` | H | `error:RemoteError` |
| `declaration` | C | `kind:event\|tool\|command\|flag\|provider,value:JSON` |
| `ready` | C | none |
| `dispatch` | H | `call,generation,operation:Dispatch` |
| `dispatch_update` | C | `call,value:JSON` |
| `dispatch_complete` | C | `call,result:JSON,outcome:CallbackOutcome` |
| `lifecycle_call` | C | `access:Access,request,action:LifecycleAction` |
| `lifecycle_result` | H | `owner:RequestKey,value:LifecycleValue` |
| `lifecycle_error` | H | `owner:RequestKey,error:RemoteError` |
| `setup_invoke` | H | `address:CallbackAddress,manager:ManagerTransfer` |
| `setup_complete` | C | `address:CallbackAddress,manager:ManagerTransfer,outcome:CallbackOutcome` |
| `with_session_invoke` | H | `address:CallbackAddress,context:ContextSnapshot` |
| `with_session_complete` | C | `address:CallbackAddress,outcome:CallbackOutcome` |
| `message_call` | C | `access:Access,request,message:AwaitedMessage` |
| `message_complete` | H | `owner:RequestKey,outcome:CallbackOutcome` |
| `service_call` | C | `access:Access,request,service:context\|ui,method:string,params?:JSON` |
| `service_complete` | H | `owner:RequestKey,value:JSON,outcome:CallbackOutcome` |
| `generation_advanced` | H | `previous:generation,current:generation` |
| `cancel_scope` | H | `scope:ScopeId` |
| `scope_retired` | H | `scope:ScopeId,reason:completed\|cancelled\|shutdown` |
| `signal` | H | `access:Access,request,aborted:boolean` |
| `shutdown` | H | none |

Handshake order is hello, welcome, declarations, ready, then dispatch.
Hello error closes the connection. Shutdown is terminal in any open phase.
Wrong direction or phase is a protocol failure.
Both the codec and validator require version two for v2 hello and welcome.

`Dispatch` is a closed record with its own `type` discriminator.
It replaces duplicate top-level dispatch envelopes without wrapping v1 frames.

| Dispatch type | Fields | Authority |
| --- | --- | --- |
| `command` | `name:string,args:string` | Command |
| `event` | `channel:string,payload:JSON` | Ordinary |
| `tool` | `tool:string,tool_call_id:string,params:JSON,context:ContextSnapshot` | Ordinary |
| `provider` | `provider:string,request:JSON` | Ordinary |

Declaration values, event payloads, tool descriptors, provider requests,
results, and context snapshots use the existing domain payload mappings.
Later ordinary v2 dispatch connects those mappings to the validated typed
`Dispatch` and `ServiceCall` records, not to the v1 call loop.
The service dispatcher must retain the context/UI method whitelist.
An unknown service method gets a correlated application error, never a lifecycle
authority grant or an implicit fallback into v1.
Signals refer to the completed context `get_signal` request that allocated them.

### Actions and awaited messages

Each action is a closed record with a `type` discriminator.
Omission remains distinct from explicit false. Runtime binding applies defaults.

| Action type | Fields | Success |
| --- | --- | --- |
| `wait_for_idle` | none | unit |
| `new_session` | `parent_session?:string,setup?:registration,with_session?:registration` | replacement |
| `fork` | `entry_id:string,position?:before\|at,with_session?:registration` | replacement |
| `navigate_tree` | `target_id:string,summarize?:boolean,custom_instructions?:string,replace_instructions?:boolean,label?:string` | replacement |
| `switch_session` | `session_path:string,with_session?:registration` | replacement |
| `reload` | none | unit |

`AwaitedMessage` also uses a closed `type` record.
Custom `message` has `customType`, `content`, `display`, and optional `details`
from the existing custom-message payload. User `content` is text or text/image blocks.

| Message type | Fields | Exact option schema |
| --- | --- | --- |
| `custom` | `message,options?` | `{trigger_turn?:boolean,deliver_as?:steer\|followUp\|nextTurn}` |
| `user` | `content,options?` | `{deliver_as?:steer\|followUp,expand_prompt_templates?:boolean}` |

Acknowledgements occur after awaited delivery. User messages reject `nextTurn`.
The inactive `CommandContext` trait specifies all six actions.
`Continuation` extends it with both awaited sends.
Child options contain closures, not wire IDs.
A nested new-session callback uses the same borrowed setup contract.
These traits have no dummy implementations or active v2 binding.

### Stateful acceptance and expiry

`Validator::accept` validates both peers on one connection before work executes.
Its transaction operates on metadata only. A protocol rejection changes no
scope, request, callback ownership, allocation counter, or generation.
An `Acceptance::Denied` records a non-executable request that must settle
through its matching correlated error.

- Unknown IDs, reused or skipped allocation IDs, wrong-owner references,
  forged generations, duplicate terminals, expired IDs, and wrong result kinds
  are protocol failures. Setup never creates a context scope.
- Access must match the exact recorded scope, root call, and immutable generation.
  New work in a valid stale scope receives `stale_context`.
  New work in a cancelling scope receives `cancelled`.
  Retired scopes fail with expired identifiers.
- Lifecycle work requires command or explicit continuation authority.
  Ordinary events, tools, and providers receive `command_context_required`,
  even while a command is pending.
  Awaited messages require explicit continuation authority.
- Generation advance invalidates captured contexts without changing them.
  Callback invocation requires the current replacement generation, newer than
  its owning context. Only with_session grants a fresh continuation scope.
  Recorded old-generation results and callback completions may still unwind.
- Setup must finish successfully before with_session begins.
  Parent success waits for every offered callback to finish successfully.
  Continuation completion waits for all nested requests to settle.
  Result kind must match the original action.
- Refusal returns `cancelled:true`, invokes neither callback, and releases offers.
  Error settlement releases uninvoked offers, but cannot overtake a running
  callback. Setup error skips with_session. Callback errors are not refusal.
- Cancellation propagates to explicit descendant scopes and stops fresh work.
  Already-recorded callbacks and requests may settle once before retirement.
  Normal retirement requires no pending work. Cancellation or shutdown may
  forcibly expire descendants and outstanding manager leases.
  Normal scope retirement also requires its dispatch or callback terminal.
  A forcibly retired continuation requires `ownership_interrupted` on its
  still-live owning lifecycle request, not an ordinary callback outcome.
  Late frames cannot reopen a retired scope.

The validator retains tombstones for the connection lifetime.
The #224 actor must bound outstanding work and compact closed root chains while
preserving issued-ID rejection. There is no callback-duration deadline.
The actor must remove the original child's ordinary registrations after
replacement while retaining that child for its explicit active chain.
Shutdown must remain bounded even if setup never returns.

### Exact concrete setup ownership

`ManagerTransfer` belongs to `session_manager::transfer`.
Its exact ten required fields are `session_id`, `session_file`, `session_dir`,
`cwd`, `persist`, `flushed`, `file_entries`, `by_id`, `labels_by_id`, and `leaf_id`.
The path and leaf options encode as string or null.
`by_id` is an array of unique `[string,index]` pairs, exported in key order.
Indices must fit the platform's `usize` and the CBOR safe integer range.
Labels remain ordered `[target,label,timestamp]` triples.
No derived consistency check rewrites unusual partial-error state.

Each stored file entry is `{kind:session|entry|raw,value:JSON}`.
The wrapper preserves the concrete entry variant, including raw values that
resemble typed entries. Header and typed-entry values use exhaustive transfer
records, with separate `base` and `extras` objects rather than JSONL's flattened
fields. Typed entries and agent messages have explicit `{type,value}`
discriminators. Optional JSON `data` and `details` encode as empty or singleton
arrays, preserving both absence and `Some(null)`. Raw values remain unchanged.
This wrapper is a transfer detail, not a change to persisted JSONL.

Every transfer entry field below is required. `?T` in this table means a
required nullable value, not an omitted field. `JsonOption` is `[]` or `[JSON]`.
`extras` is an open JSON object.

| Transfer record | Exact fields |
| --- | --- |
| session header | `version:?integer,id:string,timestamp:string,cwd:?string,parent_session:?string,extras` |
| base | `id:?string,parent_id:?string,timestamp:string,extras` |
| `message` entry value | `base,message:?Agent,extras` |
| `thinking_level_change` entry value | `base,thinking_level:string,extras` |
| `model_change` entry value | `base,provider:string,model_id:string,extras` |
| `compaction` entry value | `base,summary:string,first_kept_entry_id:?string,tokens_before:integer,details:JsonOption,usage:?Usage,from_hook:?boolean,extras` |
| `branch_summary` entry value | `base,from_id:string,summary:string,details:JsonOption,usage:?Usage,from_hook:?boolean,extras` |
| `custom` entry value | `custom_type:string,data:JsonOption,base,extras` |
| `label` entry value | `base,target_id:string,label:?string,extras` |
| `session_info` entry value | `base,name:?string,extras` |
| `custom_message` entry value | `custom_type:string,content:?UserContent,display:boolean,details:JsonOption,base,extras` |
| custom Agent value | `role:string,timestamp:integer,data:JSON object` |
| tool-result message value | `tool_call_id:string,tool_name:string,content:ToolResultBlock[],details:JsonOption,usage:?Usage,added_tool_names:?string[],is_error:boolean,timestamp:integer` |

`Agent` is `{type:standard|custom,value}`. Its standard value is
`{type:user|assistant|tool_result,value}`.
User and assistant values use the existing message structs without their outer
role discriminator. Their content and usage schemas remain unchanged.
This keeps custom messages with standard-looking roles distinct from standard
messages.

Transfer exhaustively destructures and constructs all ten manager fields.
It does not call constructors, read disk, migrate, rebuild indices, normalize
paths, flush, replay operations, or restore an earlier snapshot.
The child receives a real `&mut SessionManager` through a borrowed async callback.
Generated IDs and synchronous reads work immediately.
The host suspends its access while the child owns the manager.
Both processes must use the same local filesystem and path environment.

Upstream `agent-session-runtime.ts` applies the replacement before setup.
After successful setup it rebuilds messages, then finishes rebinding before the
explicit continuation. Session-start ordering belongs to that runtime path.
The host adopts the mandatory setup-completion state before observing either
success or error. Failure retains the replacement and partial mutations.
Continuation failure retains any later session installed by nested work.
Filesystem writes execute immediately in the child and are neither replayed
nor rolled back on return.

EOF, process death, panic, destroyed futures, and oversized or unencodable
completion cannot recover unreported child memory.
They interrupt ownership rather than report cancellation or a recovered state.
Existing filesystem effects remain. The unchanged frame-size limit still applies.

### Activation and migration

V2 activation requires matching host and rebuilt child binaries, followed by
reinstallation with matching receipts. Reinstalling a v1 binary does not translate
it into v2. Receipts are never silently rewritten.
Every spawn retains exact-version and artifact-hash verification.
No handshake downgrade treats v1 as command-capable v2.

## Considered options

- **Reuse the remote-session wire (`pi-client`/`pi-server`)** — it routes chord service calls and session attachments; the extension session carries handler calls and context reads. [ADR 0007](0007-rust-native-extension-mechanism.md) keeps the systems separate, and the payload meanings do not overlap.
- **JSON lines over stdio** — easier to eyeball, but throws away pi-protocol's tested framing and rejection surface and the byte-exact oracle; [ADR 0007](0007-rust-native-extension-mechanism.md) pinned CBOR.
- **CBOR-encode the domain structs directly (serde on every type)** — one representation instead of JSON-plus-bridge, but it invents a second wire shape beside upstream's TypeScript one and forces CBOR support into every payload type across `pi-ai`, `pi-agent-core`, and this crate.
- **Spawn per dispatch (stateless)** — no crash-state to track, but every event pays a handshake, provider streams have no home, and a crashed child is indistinguishable from a slow one.

## Consequences

- The extension event union, handler results, tool/provider descriptors, and `ExtensionContext` snapshot need JSON wire mappings (serialize on the host, deserialize in the SDK, and the reverse for results); `AbortSignal` becomes a wire signal id, closures become calls.
- One child process per extension: N extensions cost N handshakes at startup, kept cheap by the loader cache. Isolation is real — a crashing extension dies alone.
- Testing rides an injected duplex link (the whole protocol, hermetic) plus a spawn gate tested on its failure paths; the child-side fixture is a test binary, never a shipped extension.
