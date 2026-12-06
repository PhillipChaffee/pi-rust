# Inactive native setup and cleanup contracts

These proposed interfaces resolve the first-slice boundaries in [the lifecycle plan](../superpowers/plans/2026-12-06-native-extension-lifecycle.md).
They are source-based designs against `66f98fa`, not implemented or compiled interfaces.

All source paths start at `crates/coding-agent/src/`.
Production remains v1 throughout this slice.

## Slice boundary

Support actual native command dispatch for `new_session` with optional setup, without continuation.
Reject continuation offers, other lifecycle actions, and unsupported declaration families before mutation with `unsupported_inactive_slice`.

The existing validator still rejects ordinary event or tool lifecycle authority.
The explicit inactive backend never becomes the production default.

This slice proves runtime ownership transfer and cleanup, not the child SDK's borrowed callback API or complete native parity.
A scripted child can test the transfer boundary; the final parent acceptance still requires the working Rust SDK.

## Typed command invocation

Introduce `extensions/lifecycle.rs` for the proposed invocation type.
Keep native construction crate-private while preserving the existing public inline context method.

```rust,ignore
pub enum NewSessionInvocation {
    Inline(crate::extensions::runner::NewSessionOptions),
    Native(NativeNewSessionRequest),
}

pub struct NativeNewSessionRequest {
    pub(crate) parent_session: Option<String>,
    pub(crate) has_setup: bool,
    pub(crate) route: NativeLifecycleRoute,
}

pub type NewSessionHandler = Arc<
    dyn Fn(NewSessionInvocation)
        -> BoxedFuture<'static, Result<SessionReplaceOutcome, AgentSessionRuntimeError>>
        + Send + Sync
>;
```

`ExtensionCommandContext::new_session` keeps its existing arguments and string-result boundary.
Its private `new_session_native` takes the opaque request and retains `AgentSessionRuntimeError`.

Both methods perform the same captured-context activity check.
Do not reconstruct command authority from a loader's latest context.

The controller carries `ControllerNewSession::{Inline, Native}` and typed replacement replies.
New, fork, and switch results remain typed through settlement and become strings only at their existing outward boundaries.

Use these proposed correlated error codes at the native application boundary:

| Outcome | Wire result |
| --- | --- |
| Cancellation | `LifecycleValue::Replacement` with `cancelled: true`. |
| Checked-out access | `manager_checked_out`, with the access error's display message. |
| Interrupted ownership | `ownership_interrupted`, followed by terminal cleanup. |
| Ordinary runtime or callback error | `runtime_error`, preserving its original message. |
| Unsupported first-slice operation | `unsupported_inactive_slice`, before mutation. |

Validator permission and expiry errors retain their existing codes.
Do not reinterpret them as runtime errors.

The public runtime new-session method and private native method call one `execute_new_session` implementation.
They do not duplicate cancellation, teardown, factory, installation, or rebinding logic.

## Installation and transfer

`NativeLifecycleRoute` contains the originating connection identity and its accepted `RequestContext`.
It does not contain a runtime lookup or a manager snapshot.

Define it as a public opaque type in `extensions/lifecycle.rs`, with private fields and crate-private construction.
Public rebind aliases can carry this capability without exposing protocol identities or allowing callers to forge it.

```rust,ignore
impl NativeLifecycleRoute {
    pub(crate) async fn installed(
        &self,
    ) -> Result<AppliedRequest, AgentSessionRuntimeError>;

    pub(crate) async fn setup(
        &self,
        applied: &AppliedRequest,
        cell: Arc<SessionManagerCell>,
    ) -> Result<(), AgentSessionRuntimeError>;
}
```

Publish installation immediately after `self.apply(result)` in `core/agent_session_runtime.rs`.
Do this before setup or successful rebind, including new-session requests without setup.

If publication fails before checkout, the host still owns the manager.
Do not classify that failure as lost manager ownership.

The setup adapter performs these ordered operations:

1. Check out the concrete manager and consuming lease.
2. Send `ManagerTransfer::take(manager)` through the existing `AppliedRequest::setup`.
3. On a valid completion, restore and adopt the returned manager before examining callback outcome.
4. On success, rebuild messages and rebind through `session_start`.
5. On ordinary callback error, retain returned memory and filesystem effects without success work.
6. On interrupted ownership, drop the unsettled lease and deliver typed terminal failure.

The current transport consumes the transfer even when enqueue or budget admission fails.
This slice conservatively reports interruption after that consumption rather than claiming recovery of memory it no longer owns.

## Transport-owned capabilities

Keep the existing public `Validator` metadata-only.
Do not introduce a public generic validator merely to store runtime objects.

Attach the actual ordinary or command capability to `transport/state.rs::PendingCall`.
The actor validates access before copying the matching capability into an application `RequestContext`.

```rust,ignore
enum ScopeCapability {
    Ordinary(HandlerContext),
    Command(Arc<ExtensionCommandContext>),
}
```

The first slice has no unused continuation variant.
Later continuation integration must attach its fresh capability to the corresponding pending callback record.

Admission prepares the frame, validates its scope, installs pending routing and capability, then queues its bytes in one synchronous actor step.
No application map is populated after awaiting a dispatch ticket.

Existing `send` queues bytes for the caller-polled writer rather than writing concurrently.
The requirement is atomic admission before writer visibility, not a claim that the existing queue order is already a race.

State interruption and retirement remove the capability with the same pending record.
There is no separately expired application authority registry.

## Causal event routing

Carry an optional route explicitly through before-switch, teardown, replacement finish, rebind callbacks, mode rebind, and a private routed binding entry.
Do not store a current route on the shared runner or infer it from a task-local.

Add the route to each handler's supplied `HandlerContext` copy.
Existing public emit and bind entry points use no route and share the same underlying implementation.

The proposed rebind signatures add an owned `Option<NativeLifecycleRoute>`:

```rust,ignore
RebindSession<S> = Arc<
    dyn Fn(&Arc<AgentSession<S>>, Option<NativeLifecycleRoute>)
        -> BoxedFuture<'static, ()> + Send + Sync
>;
RebindCallback<S> = Arc<
    dyn Fn(
        &Arc<AgentSession<S>>,
        &SessionCommandHandle<S>,
        Option<NativeLifecycleRoute>,
    ) -> BoxedFuture<'static, Result<(), String>> + Send + Sync
>;
```

Add `pub lifecycle_route: Option<NativeLifecycleRoute>` to `ExtensionBindings`.
Mode and custom rebind adapters forward the supplied route into those bindings; ordinary initial binding uses `None`.

- For the originating connection, dispatch its event through `RequestContext::event` with that event's ordinary context.
- For another active connection, use ordinary dispatch on that connection.
- Never send a request identity from one connection to another.
- New-runner start events follow the new runner's registrations, not the initiating old child's identity.
- Request-bound events retain ordinary authority.

Retirement removes ordinary admission immediately but keeps the admitted command chain.
Rebind must not await the initiating command's final result.

## Real inactive loading and lifetime

Use `extensions/host/v2/transport/{application,runtime,binding}.rs` inside the existing inactive boundary.
Keep ordinary payload mappings in their existing helpers rather than creating another serialization scheme.

Select the default native loader's backend, not a `load_extensions_fn` override that loses the loader cleanup handle.
Proposed `NativeExtensionBackend::{V1, InactiveV2(NativeHostClient)}` is explicit, with `V1` as the default.

Parameterize receipt verification by the expected backend version.
Both backends retain ancestor receipt discovery and complete artifact-hash verification before every actual spawn.

`NativeHostRuntime::run` owns a caller-polled `LocalSet` before initial factory and resource loading.
It retains local application and connection tasks until shutdown and reaping finish.

```rust,ignore
impl NativeHostRuntime {
    pub fn new(lifecycle: RuntimeLifecycle) -> Self;
    pub async fn run<F, Fut, T>(self, make: F) -> Result<T, NativeHostError>
    where
        F: FnOnce(NativeHostClient) -> Fut,
        Fut: Future<Output = T>;
}
```

Proxy futures contain only `Send` clients and actual contexts.
A local task owns its application and constructs the borrowed driver inside that task before awaiting it.

Replacement factories retain the same host client and lifecycle bundle.
Wrapping only handshake, slash dispatch, or mode entry after initial loading is insufficient.

The loader cache owns declarations and client leases, not child processes or borrowed drivers.
Invalidation retires clients without waiting on their initiating roots.

## Standalone sessions and sticky notification

Add an opaque `RuntimeLifecycle` bundle in `core/runtime_terminal.rs`.
Pass it explicitly through runtime, services, SDK options, session configuration, and resource-loader construction.

The constructor migration includes `CreateAgentSessionRuntimeOptions`, `CreateAgentSessionServicesOptions`, `CreateAgentSessionFromServicesOptions`, `sdk::CreateAgentSessionOptions`, and `AgentSessionConfig`.
`DefaultResourceLoader::new` receives the same bundle as an additional argument.

Replacement constructors clone the existing bundle.
A newly created standalone session receives its own real bundle, not a dropped receiver or global latest-runtime lookup.

`RuntimeLifecycle::new` creates only synchronous state and is valid outside Tokio.
An explicit fallible `ensure_started` starts the manager-independent cleanup coordinator before asynchronous loading or native ownership transfer.

SDK async creation, controller attachment, and `NativeHostRuntime::run` call that startup boundary.
Absence of a Tokio executor is an explicit construction error, not a panic in a synchronous getter.

The internal `ensure_started(&self) -> Result<(), String>` is idempotent.
Propagate its error through each constructor's existing error boundary.

Use one sticky watch state:

```rust,ignore
enum RuntimeNoticeState {
    Running { last_access_failure: Option<ManagerAccessFailure> },
    Stopping(RuntimeStopReason),
}

enum RuntimeStopReason {
    ManagerOwnershipInterrupted,
    Requested,
    OuterOwnerDropped,
    NativeHostDropped,
}
```

`ManagerAccessFailure` contains the operation name and typed access error.
Record `CheckedOut` without declaring ownership lost; `OwnershipInterrupted` makes stopping permanent.

Retain watch state even before a receiver subscribes.
Notify this sink before calling error listeners, outside manager and listener locks.

Lease drop marks its matching cell interrupted, releases that lock, and then notifies.
It never invokes listeners while holding the cell.

## Terminal settlement and cleanup

Add `AgentSessionRuntimeError::ManagerAccess(ManagerAccessError)`.
`settle_replacement` receives typed runtime results and checks both typed interruption and sticky stopping before publishing ready.

On terminal failure, publish closed and reject queued admission.
Do not clear `runtime_slot` before cleanup or route interruption through ordinary string-error readiness logic.

An ordinary setup error after adoption remains nonterminal.
It preserves the usable replacement and its partial effects without success rebuild, rebind, or continuation.

The cleanup interface is manager-independent:

```rust,ignore
impl RuntimeCleanup {
    fn register_session<S: SettingsStorageKind>(&self, session: &Arc<AgentSession<S>>);
    fn register_loader(&self, loader: &Arc<ExtensionLoader>);
    fn register_dialogs(&self, cancel: Arc<dyn Fn() + Send + Sync>);
    fn register_process(&self, process: ProcessHandle);
    fn begin_forced(&self, reason: RuntimeStopReason);
    async fn finished(&self) -> CleanupReport;
}

impl AgentSessionRuntime<S> {
    pub(crate) async fn force_shutdown(
        &mut self,
        reason: RuntimeStopReason,
    ) -> CleanupReport;
}
```

Registrations must not create strong cycles back into the lifecycle bundle.
Use weak references for externally owned sessions and loaders, plus separately owned shutdown and process-reaping handles.

Capture process cleanup authority before its owning loader or runtime can disappear.
A weak loader alone cannot guarantee cleanup after its final owner drops.

Supervise every newly spawned v2 child before any fallible attach handoff or await.
Rejected attach admission must still retain kill and wait ownership rather than relying on `kill_on_drop` as proof of reaping.

Refactor the existing private host constructor around supervised stdio parts and a `ProcessHandle`.
The current `Connection::host` entry remains a wrapper over that same supervision path, not a second process owner.

Remove completed registrations after their cleanup report is consumed.
Do not retain an unbounded history of disposed sessions or completed children.

Forced cleanup invokes existing manager-independent `abort_now`, `abort_bash`, and session `dispose`.
It cancels dialogs, invalidates contexts, closes all active and retired native connections, and does not emit manager-backed lifecycle events.

RPC registers its actual `cancel_pending` primitive.
Print has no dialog cancellation work.

The cleanup coordinator exists before setup begins and remains outside the `LocalSet`.
Outer-owner and native-host drop guards synchronously request stopping and signal cleanup rather than trying to start async cleanup from `Drop`.

Keep the existing independent child supervisor responsible for kill and wait.
Report reaped, failed, and incomplete reaping separately; a deadline applies after shutdown starts, not to callback execution.

Normal disposal retains normal shutdown events.
If cancellation interrupts it, the same pre-existing cleanup owner takes over.

Outgoing-session replacement teardown is not final host shutdown.
It retires outgoing registrations while the shared lifecycle bundle remains running and the admitted command chain can finish.

This contract covers dropping application or local-owner futures while Tokio still runs.
It does not claim that async reaping can finish after the entire executor or OS process is destroyed.

## First-slice evidence

The fixture uses the real loader backend, an installed-package v2 receipt, actual slash-command input, and a scripted executable child.
It does not call `LocalApplication::begin` directly instead of command dispatch.

CI must prove installation precedes setup, adoption precedes ordinary error, successful setup precedes message rebuilding and rebind, and interruption never publishes ready.
Record process exit and reaping, including active and retired children, pending dialogs, and outer-owner drop.

The scripted peer manipulates transferred state and immediate disk effects.
It does not prove a functioning Rust SDK or its concrete borrowed-manager callback API.

The final parent matrix still requires all six actions, explicit continuations and awaited sends, SDK-backed children, interactive binding, and fail-closed production activation.
The stronger supervisor proof in this slice applies to its v2 resources; it is not a claim that unchanged v1 loading gains new outer-drop guarantees.
