# Checked manager access contracts

These proposed contracts support the inactive setup slice in [the lifecycle plan](../superpowers/plans/2026-12-06-native-extension-lifecycle.md).
They are source-grounded against `66f98fa`, not implemented or type-checked.

All source paths below start at `crates/coding-agent/src/`.
Existing parameters remain unchanged unless a replacement signature is shown.
The first consumer table uses paths under `core/agent_session`, except its explicitly qualified runtime row.

## Ownership errors

Use `ManagerAccessError::{CheckedOut, OwnershipInterrupted}`.
Neither error means cancellation, missing optional data, an ordinary persistence error, or model refusal.

The proposed display strings are:

- `Session manager is checked out for native setup`
- `Session manager ownership was interrupted`

Keep existing `Result<_, String>` boundaries where possible.
Deliver the typed failure to the manager-independent sink before converting it to a string.

Preserve each operation's current persistence policy.
An intentionally ignored inner `append_*` error remains ignored, but the outer ownership error is never discarded.

## Installed manager consumers

`MAE` below means `ManagerAccessError`.
Methods on owned concrete managers and genuine captured snapshots do not acquire these return changes.

| Source | Methods and proposed return contract |
| --- | --- |
| `core/agent_session/access.rs` | `session_id -> Result<String, MAE>`; `session_file`, `session_name`, `leaf_id -> Result<Option<String>, MAE>`; `session_header -> Result<Option<SessionHeader>, MAE>`; `reset_leaf`, `set_session_name -> Result<(), MAE>`. |
| `thinking.rs` | `set_thinking_level -> Result<(), MAE>`; `cycle_thinking_level -> Result<Option<ThinkingLevel>, MAE>`. |
| `model.rs` | `cycle_model`, `cycle_scoped_model`, `cycle_available_model -> Result<Option<ModelCycleResult>, MAE>`; public `set_model` retains `Result<(), String>`. |
| `messages.rs` | `append_custom_message`, `flush_pending_custom_messages -> Result<(), MAE>`; public send methods retain `Result<(), String>`. |
| `state.rs` | `persist_message -> Result<(), MAE>`; `handle_agent_event` retains its async `()` subscription contract and reports typed failure. |
| `bash.rs` | `record_bash_result`, `flush_pending_bash_messages -> Result<(), MAE>`; `execute_bash` retains `Result<BashResult, String>`. |
| `auto_compaction.rs` | `latest_compaction_timestamp -> Result<Option<i64>, MAE>`; `branch_entries -> Result<Vec<SessionEntry>, MAE>`; `check_compaction`, `run_auto_compaction` become async `Result<bool, MAE>`. |
| `compact.rs` | Public `compact` retains `Result<CompactionResult, String>`; private `compact_once -> Result<Option<CompactionResult>, SessionOperationError>`; `persist_compaction -> Result<(), MAE>`. |
| `stats.rs` | `session_stats -> Result<SessionStats, MAE>`; `context_usage -> Result<Option<ContextUsage>, MAE>`. Export methods retain their existing result types. |
| `tree.rs` | Public `navigate_tree` retains its existing result type and propagates availability at its string boundary. |
| `lifecycle.rs` | `user_messages_for_forking -> Result<Vec<(String, String)>, MAE>`; `reload -> Result<(), MAE>`. Existing parameters remain unchanged. |
| `bindings.rs` | `build_runtime` accepts an additional owned `manager_snapshot: SessionManager` and still returns `()`; `bind_extensions` retains `Result<(), String>`. |
| `construct.rs` | `AgentSession::new` retains `Arc<Self>` as its return. Build its initial snapshot from the owned input before moving that input into the cell. |
| `prompt.rs` | Public prompt methods retain `Result<(), String>`; `run_agent_prompt -> Result<(), MAE>`; `handle_post_agent_run -> Result<bool, MAE>`. |
| `queue.rs` | `queue_steer`, `queue_follow_up -> Result<(), MAE>`; existing public queue methods retain `Result<(), String>`. |
| `core/agent_session_runtime.rs` | Private `session_manager -> Result<SessionManager, MAE>`. Public replacement and import methods retain their existing runtime-error result types. |

Add `ManagerAccess(MAE)` variants to `AgentSessionRuntimeError`, `SessionManagerError`, and `ExportError`.
Preserve their existing ordinary error variants and display behavior.

Use one private workflow error where an operation already mixes ordinary string errors with availability.

```rust,ignore
pub(super) enum SessionOperationError {
    ManagerAccess(ManagerAccessError),
    Operation(String),
}
```

Public `set_model` and the extension model action share `set_model_checked`.
The action maps ordinary auth failure to its existing `Ok(false)` refusal, but availability to `Err`, without parsing strings.

## Mutation ordering

Stage inputs and perform awaits without the cell lock.
Enter one checked synchronous transaction for each actual local commit, and release it before callbacks or listeners.

- Acquire the manager before agent, settings, scoped-model, or queue locks.
- Recheck after auth, input handlers, extension events, compaction, and summary awaits.
- Do not mutate model, thinking, settings, transcript, queues, run flags, or operation tokens after a rejected checked commit.
- Preserve ordinary persistence-error policy and the order of successful events.
- Clear a failed operation's own cancellation token or bash-controller registration as necessary cleanup.
- Do not promise rollback of shell, provider, or listener effects already performed before an await.

Model changes use a borrowed-manager thinking helper rather than recursively calling the public setter under the cell lock.
It returns an optional event for emission after release.

```rust,ignore
fn set_thinking_level_with_manager(
    &self,
    manager: &mut SessionManager,
    level: ThinkingLevel,
    options: ModelMutationOptions,
) -> Option<AgentSessionEvent>;
```

Statistics and context usage share a borrowed-manager calculation.
Do not call a second cell accessor while computing statistics.

## Events and queues

Existing `MessageEnd` forwarding occurs before persistence in `state.rs`.
Keep that observable stream order.

If subsequent persistence fails, report the typed failure and skip its persistence-dependent retry and recovery bookkeeping.
Do not suppress an already-emitted stream event or invent a persistence-success event.

Custom-message flushes retain their per-message append and notification order.
If ownership becomes unavailable between messages, put only the uncommitted remainder ahead of newly queued messages.

Keep the current queue display update, unlocked `QueueUpdate` listener, then agent queue admission order.
Each synchronous mutation stage is checked separately, and an earlier admitted stage is not rolled back.

## Extension actions and contexts

Migrate the aliases in `extensions/runner.rs` and every action literal together.

```rust,ignore
AppendEntryHandler = Arc<dyn Fn(String, Option<Value>) -> Result<(), String> + Send + Sync>;
SetSessionNameHandler = Arc<dyn Fn(String) -> Result<(), String> + Send + Sync>;
GetSessionNameHandler = Arc<dyn Fn() -> Result<Option<String>, String> + Send + Sync>;
SetLabelHandler = Arc<dyn Fn(String, Option<String>) -> Result<(), String> + Send + Sync>;
SetThinkingLevelHandler = Arc<dyn Fn(ThinkingLevel) -> Result<(), String> + Send + Sync>;
SetModelHandler = Arc<
    dyn Fn(Model) -> BoxedFuture<'static, Result<bool, String>> + Send + Sync
>;
```

`ExtensionApi::append_entry` and `set_session_name` already return string results.
Return the action's result directly rather than calling it and returning unconditional success.

Failed weak-session upgrades in these fallible manager-backed actions return an error.
They do not become absent data, model refusal, or a successful no-op.

There are no existing `ExtensionApi` wrappers for the other aliases in this checkout.
Do not add them as part of this migration.

Ordinary `send_message` and `send_user_message` actions remain fire-and-forget.
Their worker futures report availability through the typed sink; explicit replacement-context sends remain awaited.

Change the live `ContextActions` callbacks for context usage and compact admission to return their existing outward string-result shape.
`HandlerContext` flattens those action results while preserving its current unbound defaults.

```rust,ignore
get_context_usage: Option<Arc<dyn Fn() -> Result<Option<ContextUsage>, String> + Send + Sync>>;
compact: Option<Arc<dyn Fn(Option<String>) -> Result<(), String> + Send + Sync>>;
```

In `host/context.rs`, distinguish stale validation from operational failure.
Use `runtime_error` for the latter, not `stale`.

`HandlerContext::session_manager` reads its immutable captured snapshot, not the installed manager.
Keep that method, the `session.*` snapshot whitelist, and model-registry reads unchanged.

## Inline setup

The proposed public signature adds only the outer availability result.

```rust,ignore
pub fn with_manager<R>(
    &self,
    update: impl FnOnce(&mut SessionManager) -> R,
) -> Result<R, ManagerAccessError>;
```

For an operation returning `Result<T, SessionManagerError>`, the result is deliberately nested.
Callers handle availability and the operation's ordinary error separately.

The closure still mutates the installed concrete manager immediately.
Its error, or a later dropped setup future, does not roll back memory or filesystem effects.

Migrate the existing callers in `tests/sdk_runtime.rs` and `tests/non_interactive_lifecycle.rs`.
Do not replace their multi-operation closures with replay logs.

## Non-core callers

| Source | Required contract |
| --- | --- |
| `modes/rpc/rpc_mode.rs` | Propagate checked results before success responses for state, entries, tree, model and thinking cycles, statistics, clone, fork messages, and naming. Never serialize a `Result` as ordinary success JSON. |
| `core/agent_session/definition_tool.rs` | `SessionToolContext::from_session -> Result<SessionToolContext, MAE>`. Report and map failure to the existing `AgentToolError` boundary before tool execution or signal-watcher creation. |
| `session_share.rs` | `ShareSession::session_manager -> Result<SessionManager, MAE>`. Map failure into the new manager-access error variant before file export or upload. |
| `modes/print_mode.rs` | Check the session-header result before emitting session metadata. |
| `cli/entry/runtime_factory.rs` | Handle startup thinking-mutation errors instead of ignoring the result. |
| `modes/interactive/interactive_mode/mod.rs` | `new`, `new_with_terminal -> Result<Rc<Self>, MAE>`; `session_entries -> Result<Vec<FileEntry>, MAE>`; `session_tree -> Result<Vec<SessionTreeNode>, MAE>`. |
| `interactive_mode/commands.rs` | `create_base_autocomplete_provider -> Result<Arc<dyn AutocompleteProvider>, MAE>`; `maybe_save_implicit_project_trust_after_reload -> Result<bool, MAE>`. |
| `interactive_mode/display.rs` | `session_info_markdown -> Result<String, MAE>`. Capture required manager data before editing transcript, notices, or resources. |
| `modes/interactive/components/footer.rs` | `FooterSession::context_usage`, `session_name`, and `for_each_entry` return checked results. Add the manager-failure reporting hook to both real implementations and mocks. |

Void UI actions keep their UI-facing `()` signature, visibly report the failure, and return before success UI changes.
This covers selectors, navigation, clone, naming, exports, reload, trust warnings, title updates, settings application, and compaction rendering.

Preserve the previous autocomplete, transcript, and title when their required read fails.
Do not fabricate an empty tree, absent name, zero usage, or successful mutation.

Footer render cannot change the component trait.
Render `Session unavailable: {error}` on failed manager access and notify the sink.

The changed `FooterSession` methods are:

```rust,ignore
fn context_usage(&self) -> Result<Option<ContextUsage>, ManagerAccessError>;
fn session_name(&self) -> Result<Option<String>, ManagerAccessError>;
fn for_each_entry(
    &self,
    visit: &mut dyn FnMut(&FileEntry),
) -> Result<(), ManagerAccessError>;
fn report_manager_access_failure(&self, operation: &'static str, error: ManagerAccessError);
```

Footer entry visitors run on an owned snapshot after releasing the cell.
They do not execute arbitrary visitor code under the manager lock.

Do not substitute config cwd for manager cwd to avoid an error return.
These values can differ in valid custom construction.

## Notification and unchanged surfaces

Use the sticky watch-based sink in [the setup and cleanup contract](native-lifecycle-setup-contracts.md), not a second unbounded event queue.
A typed access report reaches the sink before `ExtensionRunner::emit_error`, outside all manager and listener locks.

Report at the first operation boundary that handles the typed error.
Do not emit duplicate diagnostics at every string-conversion hop.

Manager-independent accessors, cancellation controls, registry reads, concrete manager APIs, and captured context snapshots retain their signatures.
Debug formatting may display an unavailable `Result` but must not invoke error listeners.

## Completion audit

Search the entire workspace for every changed symbol and action literal.
Distinguish installed cells from owned managers rather than blindly rewriting `session_id()` calls.

```sh
rg -n 'session_manager|SetupSessionManager|ExtensionActions|ContextActions|FooterSession|ShareSession' crates
```

The implementation audit must find no remaining direct installed-manager locks, swallowed outer ownership errors, or success JSON containing a `Result`.
Allowed type and style checks plus CI establish completion; this document does not claim they have run.
