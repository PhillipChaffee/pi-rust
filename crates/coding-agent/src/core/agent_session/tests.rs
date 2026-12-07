#![expect(
    clippy::expect_used,
    reason = "Fixture and behavioral assertions must fail the test"
)]

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};
use std::time::Duration;

use pi_agent_core::types::{AgentEvent, AgentMessage, ThinkingLevel};
use pi_agent_core::{Agent, AgentInitialState, AgentOptions};
use pi_ai::auth::types::{ApiKeyAuth, AuthCheck, AuthResult, AuthType, ModelAuth, ProviderAuth};
use pi_ai::models::{Provider, ProviderModelError};
use pi_ai::types::{
    Api, AssistantBlock, AssistantMessage, AssistantMessageEvent, Context, Message, Model,
    ProviderId, SimpleStreamOptions, StopReason, StreamOptions, TextContent, Usage, UserContent,
    UserMessage,
};
use pi_ai::utils::event_stream::{AssistantMessageEventStream, assistant_message_event_stream};
use tempfile::TempDir;
use tokio::sync::{Notify, watch};

use super::{
    AgentSession, AgentSessionConfig, AgentSessionEvent, CycleDirection, ExtensionBindings,
    ModelMutationOptions, PromptOptions, lock,
};
use crate::auth_storage::{AuthStorage, AuthStorageData, InMemoryAuthStorageBackend};
use crate::core::runtime_terminal::{RuntimeLifecycle, RuntimeNoticeState, RuntimeStopReason};
use crate::extensions::api::{ExtensionApi, InlineExtension};
use crate::extensions::events::ExtensionEvent;
use crate::extensions::reasons::InputSource;
use crate::extensions::results::{HandlerResult, InputResult, ResourcesDiscoverResult};
use crate::extensions::runner::ExtensionErrorListener;
use crate::model_runtime::{CreateModelRuntimeOptions, ModelRuntime};
use crate::models_store::InMemoryCodingAgentModelsStore;
use crate::resource_loader::{
    DefaultResourceLoader, DefaultResourceLoaderOptions, SkillsOverrideFn, shared_resource_loader,
};
use crate::session_manager::{ManagerAccessError, SessionManager, SessionManagerLease};
use crate::settings_manager::{
    InMemorySettingsStorage, Settings, SettingsManager, SettingsManagerCreateOptions,
};

type Session = AgentSession<InMemorySettingsStorage>;

const TIMEOUT: Duration = Duration::from_secs(5);

// `ModelRuntimeCore::run_availability_refresh` checks each provider's auth twice per
// background refresh: once in `models.check_auth` and once in `models.available`.
const BACKGROUND_REFRESH_AUTH_CHECKS: usize = 2;

static NEXT_PROVIDER_TOKEN: AtomicU64 = AtomicU64::new(1);

tokio::task_local! {
    static FOREGROUND_MODEL_AUTH: u64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unavailability {
    CheckedOut,
    OwnershipInterrupted,
}

impl Unavailability {
    const ALL: [Self; 2] = [Self::CheckedOut, Self::OwnershipInterrupted];

    const fn expected(self) -> ManagerAccessError {
        match self {
            Self::CheckedOut => ManagerAccessError::CheckedOut,
            Self::OwnershipInterrupted => ManagerAccessError::OwnershipInterrupted,
        }
    }

    fn apply(self, session: &Session) -> Option<(SessionManagerLease, SessionManager)> {
        let (lease, manager) = session.session_manager.checkout().expect("checkout");
        match self {
            Self::CheckedOut => Some((lease, manager)),
            Self::OwnershipInterrupted => {
                drop(manager);
                drop(lease);
                None
            }
        }
    }

    fn assert_notice(self, operation: &'static str, notice: &RuntimeNoticeState) {
        match self {
            Self::CheckedOut => assert!(
                matches!(
                    notice,
                    RuntimeNoticeState::Running {
                        last_access_failure: Some(failure),
                    } if failure.operation == operation
                        && failure.error == ManagerAccessError::CheckedOut
                ),
                "expected CheckedOut failure for {operation}, got {notice:?}"
            ),
            Self::OwnershipInterrupted => assert!(
                matches!(
                    notice,
                    RuntimeNoticeState::Stopping(RuntimeStopReason::ManagerOwnershipInterrupted)
                ),
                "expected Stopping(ManagerOwnershipInterrupted), got {notice:?}"
            ),
        }
    }
}

#[derive(Clone)]
struct Barrier {
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl Barrier {
    fn new() -> Self {
        Self {
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        }
    }

    async fn enter_and_wait(&self) {
        self.entered.notify_one();
        self.release.notified().await;
    }

    async fn wait_entered<F: Future>(&self, pending: &mut Pin<&mut F>) {
        tokio::select! {
            reached = tokio::time::timeout(TIMEOUT, self.entered.notified()) => {
                reached.expect("handler reached barrier");
            }
            _ = pending => panic!("operation settled before reaching barrier"),
        }
    }

    fn release(&self) {
        self.release.notify_one();
    }
}

async fn run_at_barrier_with<F: Future>(
    barrier: &Barrier,
    session: &Session,
    mode: Unavailability,
    future: F,
    before_transfer: impl FnOnce(),
) -> (F::Output, Option<(SessionManagerLease, SessionManager)>) {
    tokio::pin!(future);
    barrier.wait_entered(&mut future).await;
    before_transfer();
    let held = mode.apply(session);
    barrier.release();
    let output = tokio::time::timeout(TIMEOUT, future)
        .await
        .expect("operation settled after barrier release");
    (output, held)
}

async fn run_at_barrier<F: Future>(
    barrier: &Barrier,
    session: &Session,
    mode: Unavailability,
    future: F,
) -> (F::Output, Option<(SessionManagerLease, SessionManager)>) {
    run_at_barrier_with(barrier, session, mode, future, || {}).await
}

type BarrierSlot = Arc<Mutex<Option<Barrier>>>;

async fn await_barrier_slot(gate: &BarrierSlot) {
    let barrier = lock(gate).take();
    if let Some(barrier) = barrier {
        barrier.enter_and_wait().await;
    }
}

fn adopt_if_held(held: Option<(SessionManagerLease, SessionManager)>) {
    if let Some((lease, manager)) = held {
        lease.adopt(manager).expect("adopt");
    }
}

fn adopt_and_assert_entries(
    session: &Session,
    held: Option<(SessionManagerLease, SessionManager)>,
    expected: usize,
) {
    if let Some((lease, manager)) = held {
        lease.adopt(manager).expect("adopt");
        assert_eq!(
            session
                .manager_read(|manager| manager.entries().len())
                .expect("entries"),
            expected
        );
    }
}

fn assert_discovery_unchanged(
    session: &Session,
    skills_before: usize,
    prompt_before: &str,
    base_prompt_before: &str,
) {
    assert_eq!(
        session.with_resource_loader(|loader| loader.get_skills().skills.len()),
        skills_before
    );
    assert_eq!(session.system_prompt(), prompt_before);
    assert_eq!(*lock(&session.base_system_prompt), base_prompt_before);
    assert!(!session.system_prompt().contains("discovered-skill"));
}

#[derive(Clone, Debug)]
struct RecordedError {
    extension_path: String,
    event: String,
    error: String,
    notice_at_callback: RuntimeNoticeState,
}

struct TestEnv {
    root: TempDir,
    lifecycle: RuntimeLifecycle,
    session: Arc<Session>,
    errors: Arc<Mutex<Vec<RecordedError>>>,
}

impl TestEnv {
    async fn minimal(initial_model: Model) -> Self {
        Self::build(
            Vec::new(),
            None,
            initial_model,
            ThinkingLevel::Low,
            Settings::new(),
        )
        .await
    }

    async fn with_extensions(
        extensions: Vec<InlineExtension>,
        skills_override: Option<SkillsOverrideFn>,
    ) -> Self {
        Self::build(
            extensions,
            skills_override,
            anthropic_reasoning_model(),
            ThinkingLevel::Low,
            Settings::new(),
        )
        .await
    }

    async fn build(
        extensions: Vec<InlineExtension>,
        skills_override: Option<SkillsOverrideFn>,
        initial_model: Model,
        initial_thinking: ThinkingLevel,
        settings: Settings,
    ) -> Self {
        let root = tempfile::tempdir().expect("tempdir");
        let cwd = root.path().display().to_string();
        let agent_dir = root.path().join("agent").display().to_string();
        std::fs::create_dir_all(&agent_dir).expect("agent dir");
        let credentials = Arc::new(AuthStorage::<InMemoryAuthStorageBackend>::in_memory(
            &AuthStorageData::new(),
        ));
        let model_runtime = ModelRuntime::create(CreateModelRuntimeOptions {
            credentials: Some(credentials),
            models_path: Some(None),
            models_store: Some(Arc::new(InMemoryCodingAgentModelsStore::default())),
            allow_model_network: false,
            ..CreateModelRuntimeOptions::default()
        })
        .await
        .expect("model runtime");
        let lifecycle = RuntimeLifecycle::new();
        let settings_manager =
            SettingsManager::in_memory(&settings, SettingsManagerCreateOptions::default());
        let mut loader = DefaultResourceLoader::new(
            DefaultResourceLoaderOptions {
                cwd: cwd.clone(),
                agent_dir,
                extension_factories: extensions,
                no_extensions: true,
                no_skills: true,
                no_prompt_templates: true,
                no_themes: true,
                no_context_files: true,
                skills_override,
                ..DefaultResourceLoaderOptions::default()
            },
            settings_manager,
            lifecycle.clone(),
        );
        loader.reload(None).await;
        let manager = SessionManager::in_memory(Some(&cwd), None, None).expect("manager");
        let agent = Agent::new(AgentOptions {
            initial_state: Some(AgentInitialState {
                system_prompt: "initial".to_owned(),
                model: Some(initial_model),
                thinking_level: Some(initial_thinking),
                tools: Vec::new(),
                messages: Vec::new(),
            }),
            ..AgentOptions::default()
        });
        let session = AgentSession::new(AgentSessionConfig {
            lifecycle: lifecycle.clone(),
            agent,
            session_manager: manager,
            resource_loader: shared_resource_loader(loader),
            cwd,
            scoped_models: None,
            model_runtime,
            custom_tools: None,
            initial_active_tool_names: None,
            allowed_tool_names: None,
            excluded_tool_names: None,
            base_tools_override: None,
            extension_runner_ref: None,
            session_start_event: None,
        });
        Self {
            root,
            lifecycle,
            session,
            errors: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn bindings(&self) -> ExtensionBindings {
        ExtensionBindings {
            on_error: Some(recording_error_listener(
                self.lifecycle.clone(),
                Arc::clone(&self.errors),
            )),
            ..ExtensionBindings::default()
        }
    }

    async fn bind(&self) {
        self.session
            .bind_extensions(self.bindings())
            .await
            .expect("bind extensions");
    }

    fn take_errors(&self) -> Vec<RecordedError> {
        std::mem::take(&mut *lock(&self.errors))
    }

    fn assert_single_reported_error(&self, mode: Unavailability, operation: &'static str) {
        let recorded = self.take_errors();
        assert_eq!(recorded.len(), 1, "expected one error, got {recorded:?}");
        assert_eq!(recorded[0].event, operation);
        assert_eq!(recorded[0].error, mode.expected().to_string());
        mode.assert_notice(operation, &recorded[0].notice_at_callback);
    }
}

fn recording_error_listener(
    lifecycle: RuntimeLifecycle,
    sink: Arc<Mutex<Vec<RecordedError>>>,
) -> ExtensionErrorListener {
    Arc::new(move |error| {
        let notice = lifecycle.terminal().subscribe().borrow().clone();
        lock(&sink).push(RecordedError {
            extension_path: error.extension_path.clone(),
            event: error.event.clone(),
            error: error.error.clone(),
            notice_at_callback: notice,
        });
    })
}

fn test_model(provider: &str, id: &str, reasoning: bool) -> Model {
    let mut model = anthropic_reasoning_model();
    model.id = id.to_owned();
    model.name = id.to_owned();
    model.api = Api::from("openai-completions");
    model.provider = ProviderId(provider.to_owned());
    model.base_url = "https://example.test/v1".to_owned();
    model.reasoning = reasoning;
    model.thinking_level_map = None;
    model
}

fn anthropic_reasoning_model() -> Model {
    pi_ai::providers::catalog::get_builtin_model("anthropic", "claude-sonnet-4-5")
        .expect("pinned builtin model")
}

#[derive(Default)]
struct AuthBarrierCounters {
    gate: Mutex<Option<Barrier>>,
    entered: AtomicUsize,
    completed: AtomicUsize,
}

impl AuthBarrierCounters {
    async fn gate_if_armed(&self, is_foreground: bool) -> bool {
        let barrier = if is_foreground {
            lock(&self.gate).take()
        } else {
            None
        };
        if let Some(barrier) = barrier {
            self.entered.fetch_add(1, Ordering::SeqCst);
            barrier.enter_and_wait().await;
            self.completed.fetch_add(1, Ordering::SeqCst);
            true
        } else {
            false
        }
    }
}

struct BarrierAuthState {
    token: u64,
    authorized: AtomicBool,
    check_barrier: AuthBarrierCounters,
    resolve_barrier: AuthBarrierCounters,
    background_checks_tx: watch::Sender<usize>,
    foreground_ungated: AtomicUsize,
}

impl BarrierAuthState {
    fn is_foreground(&self) -> bool {
        FOREGROUND_MODEL_AUTH
            .try_with(|active| *active == self.token)
            .unwrap_or(false)
    }

    async fn check_auth(&self) -> Result<Option<AuthCheck>, pi_ai::auth::types::AuthError> {
        let is_foreground = self.is_foreground();
        let gated = self.check_barrier.gate_if_armed(is_foreground).await;
        let result = if self.authorized.load(Ordering::SeqCst) {
            Ok(Some(AuthCheck {
                source: Some("barrier-test".to_owned()),
                auth_type: AuthType::ApiKey,
            }))
        } else {
            Ok(None)
        };
        if is_foreground {
            if !gated {
                self.foreground_ungated.fetch_add(1, Ordering::SeqCst);
            }
        } else {
            self.background_checks_tx.send_modify(|count| *count += 1);
        }
        result
    }

    async fn resolve_auth(&self) -> Result<Option<AuthResult>, pi_ai::auth::types::AuthError> {
        let _ = self
            .resolve_barrier
            .gate_if_armed(self.is_foreground())
            .await;
        if self.authorized.load(Ordering::SeqCst) {
            Ok(Some(AuthResult {
                auth: ModelAuth {
                    api_key: Some("barrier-test-key".to_owned()),
                    headers: None,
                    base_url: None,
                },
                env: None,
                source: Some("barrier-test".to_owned()),
            }))
        } else {
            Ok(None)
        }
    }
}

struct BarrierAuthHandle {
    state: Arc<BarrierAuthState>,
    background_checks: watch::Receiver<usize>,
}

impl BarrierAuthHandle {
    async fn register(session: &Session, id: &str, models: Vec<Model>, authorized: bool) -> Self {
        let (background_checks_tx, mut background_checks) = watch::channel(0_usize);
        let state = Arc::new(BarrierAuthState {
            token: NEXT_PROVIDER_TOKEN.fetch_add(1, Ordering::Relaxed),
            authorized: AtomicBool::new(authorized),
            check_barrier: AuthBarrierCounters::default(),
            resolve_barrier: AuthBarrierCounters::default(),
            background_checks_tx,
            foreground_ungated: AtomicUsize::new(0),
        });
        let provider = BarrierProvider::new(id, models, Arc::clone(&state));
        session.model_runtime().register_native_provider(provider);
        let count = *tokio::time::timeout(
            TIMEOUT,
            background_checks.wait_for(|count| *count >= BACKGROUND_REFRESH_AUTH_CHECKS),
        )
        .await
        .expect("background refresh completed both auth passes")
        .expect("background refresh watch stayed open");
        assert_eq!(
            count, BACKGROUND_REFRESH_AUTH_CHECKS,
            "background refresh must complete both auth passes before foreground use"
        );
        assert_eq!(state.check_barrier.entered.load(Ordering::SeqCst), 0);
        assert_eq!(state.check_barrier.completed.load(Ordering::SeqCst), 0);
        assert_eq!(state.foreground_ungated.load(Ordering::SeqCst), 0);
        assert_eq!(state.resolve_barrier.entered.load(Ordering::SeqCst), 0);
        assert_eq!(state.resolve_barrier.completed.load(Ordering::SeqCst), 0);
        Self {
            state,
            background_checks,
        }
    }

    fn set_authorized(&self, authorized: bool) {
        self.state.authorized.store(authorized, Ordering::SeqCst);
    }

    async fn run_foreground<F: Future>(&self, future: F) -> F::Output {
        FOREGROUND_MODEL_AUTH.scope(self.state.token, future).await
    }

    async fn run_at_counters<F: Future>(
        &self,
        counters: &AuthBarrierCounters,
        session: &Session,
        mode: Unavailability,
        future: F,
    ) -> (F::Output, Option<(SessionManagerLease, SessionManager)>) {
        let entered_before = counters.entered.load(Ordering::SeqCst);
        let completed_before = counters.completed.load(Ordering::SeqCst);
        let barrier = Barrier::new();
        assert!(
            lock(&counters.gate).replace(barrier.clone()).is_none(),
            "foreground auth barrier must not already be armed"
        );

        let (output, held) = self
            .run_foreground(run_at_barrier_with(&barrier, session, mode, future, || {
                assert!(
                    lock(&counters.gate).is_none(),
                    "foreground auth call must consume the armed barrier"
                );
                assert_eq!(
                    counters.entered.load(Ordering::SeqCst),
                    entered_before + 1,
                    "foreground operation must enter auth before ownership transfer"
                );
                assert_eq!(
                    counters.completed.load(Ordering::SeqCst),
                    completed_before,
                    "foreground operation must remain suspended in auth during transfer"
                );
            }))
            .await;

        assert_eq!(
            counters.completed.load(Ordering::SeqCst),
            completed_before + 1,
            "foreground auth call must resume and finish after barrier release"
        );
        assert_eq!(self.state.foreground_ungated.load(Ordering::SeqCst), 0);
        assert_eq!(
            *self.background_checks.borrow(),
            BACKGROUND_REFRESH_AUTH_CHECKS,
            "no extra background refresh auth pass may compete after drain"
        );
        (output, held)
    }

    fn run_at_auth_barrier<'a, F: Future + 'a>(
        &'a self,
        session: &'a Session,
        mode: Unavailability,
        future: F,
    ) -> impl Future<Output = (F::Output, Option<(SessionManagerLease, SessionManager)>)> + 'a {
        self.run_at_counters(&self.state.check_barrier, session, mode, future)
    }

    fn run_at_resolve_barrier<'a, F: Future + 'a>(
        &'a self,
        session: &'a Session,
        mode: Unavailability,
        future: F,
    ) -> impl Future<Output = (F::Output, Option<(SessionManagerLease, SessionManager)>)> + 'a {
        self.run_at_counters(&self.state.resolve_barrier, session, mode, future)
    }

    fn assert_foreground_ungated_checks(&self, expected: usize) {
        assert_eq!(
            self.state.foreground_ungated.load(Ordering::SeqCst),
            expected
        );
        assert_eq!(self.state.check_barrier.entered.load(Ordering::SeqCst), 0);
        assert_eq!(
            *self.background_checks.borrow(),
            BACKGROUND_REFRESH_AUTH_CHECKS
        );
    }
}

struct BarrierProvider {
    id: String,
    models: Vec<Model>,
    auth: ProviderAuth,
}

impl BarrierProvider {
    fn new(id: &str, models: Vec<Model>, state: Arc<BarrierAuthState>) -> Arc<Self> {
        let resolve_state = Arc::clone(&state);
        let auth = ProviderAuth {
            api_key: Some(ApiKeyAuth {
                name: "Barrier test key".to_owned(),
                login: None,
                check: Some(Arc::new(move |_input| {
                    let state = Arc::clone(&state);
                    Box::pin(async move { state.check_auth().await })
                })),
                resolve: Arc::new(move |_input| {
                    let state = Arc::clone(&resolve_state);
                    Box::pin(async move { state.resolve_auth().await })
                }),
            }),
            oauth: None,
        };
        Arc::new(Self {
            id: id.to_owned(),
            models,
            auth,
        })
    }
}

impl Provider for BarrierProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &str {
        &self.id
    }

    fn auth(&self) -> &ProviderAuth {
        &self.auth
    }

    fn get_models(&self) -> Result<Vec<Model>, ProviderModelError> {
        Ok(self.models.clone())
    }

    fn stream(
        &self,
        _model: &Model,
        _context: &Context,
        _options: Option<&StreamOptions>,
    ) -> AssistantMessageEventStream {
        assistant_message_event_stream()
    }

    fn stream_simple(
        &self,
        _model: &Model,
        _context: &Context,
        _options: Option<&SimpleStreamOptions>,
    ) -> AssistantMessageEventStream {
        assistant_message_event_stream()
    }
}

fn write_skill_file(root: &Path, name: &str) -> String {
    let dir = root.join("discovered-skills").join(name);
    std::fs::create_dir_all(&dir).expect("skill dir");
    let path = dir.join("SKILL.md");
    std::fs::write(
        &path,
        format!("---\nname: {name}\ndescription: discovered skill for tests.\n---\n\n# {name}\n"),
    )
    .expect("write skill");
    path.display().to_string()
}

fn handled_input_extension(gate: BarrierSlot) -> InlineExtension {
    InlineExtension {
        name: Some("handled-input".to_owned()),
        hidden: false,
        factory: Arc::new(move |api: Arc<ExtensionApi>| {
            let gate = Arc::clone(&gate);
            Box::pin(async move {
                api.on(
                    "input",
                    Arc::new(move |_event: ExtensionEvent, _ctx| {
                        let gate = Arc::clone(&gate);
                        Box::pin(async move {
                            await_barrier_slot(&gate).await;
                            HandlerResult::Input(InputResult::Handled)
                        })
                    }),
                )
                .expect("input handler");
                Ok(())
            })
        }),
    }
}

fn lifecycle_barrier_extension(
    start_gate: BarrierSlot,
    discover_gate: BarrierSlot,
    discover_calls: Arc<AtomicUsize>,
    discovered_skills: Arc<Mutex<Vec<String>>>,
    register_discover: bool,
) -> InlineExtension {
    InlineExtension {
        name: Some("lifecycle-barrier".to_owned()),
        hidden: false,
        factory: Arc::new(move |api: Arc<ExtensionApi>| {
            let start_gate = Arc::clone(&start_gate);
            let discover_gate = Arc::clone(&discover_gate);
            let discover_calls = Arc::clone(&discover_calls);
            let discovered_skills = Arc::clone(&discovered_skills);
            Box::pin(async move {
                api.on(
                    "session_start",
                    Arc::new(move |_event: ExtensionEvent, _ctx| {
                        let gate = Arc::clone(&start_gate);
                        Box::pin(async move {
                            await_barrier_slot(&gate).await;
                            HandlerResult::None
                        })
                    }),
                )
                .expect("session_start handler");
                if register_discover {
                    api.on(
                        "resources_discover",
                        Arc::new(move |_event: ExtensionEvent, _ctx| {
                            let gate = Arc::clone(&discover_gate);
                            let calls = Arc::clone(&discover_calls);
                            let paths = Arc::clone(&discovered_skills);
                            Box::pin(async move {
                                calls.fetch_add(1, Ordering::SeqCst);
                                await_barrier_slot(&gate).await;
                                HandlerResult::ResourcesDiscover(ResourcesDiscoverResult {
                                    skill_paths: lock(&paths).clone(),
                                    prompt_paths: Vec::new(),
                                    theme_paths: Vec::new(),
                                })
                            })
                        }),
                    )
                    .expect("resources_discover handler");
                }
                Ok(())
            })
        }),
    }
}

fn assistant_stop_message(model: &Model, text: &str) -> AssistantMessage {
    AssistantMessage {
        content: vec![AssistantBlock::Text(TextContent {
            text: text.to_owned(),
            text_signature: None,
        })],
        api: model.api.clone(),
        provider: model.provider.clone(),
        model: model.id.clone(),
        response_model: None,
        response_id: None,
        provider_thinking_level: None,
        diagnostics: None,
        usage: Usage::default(),
        stop_reason: StopReason::Stop,
        deferred: None,
        error_message: None,
        raw_stop_reason: None,
        end_turn: None,
        timestamp: 1,
    }
}

fn assert_unavailable_session_methods(
    session: &Session,
    expected: ManagerAccessError,
    events: &Arc<Mutex<Vec<AgentSessionEvent>>>,
) {
    assert_eq!(session.session_id(), Err(expected));
    assert_eq!(session.session_file(), Err(expected));
    assert_eq!(session.session_name(), Err(expected));
    assert_eq!(session.session_header(), Err(expected));
    assert_eq!(session.leaf_id(), Err(expected));
    assert_eq!(session.session_stats(), Err(expected));
    assert_eq!(session.context_usage(), Err(expected));
    assert_eq!(session.user_messages_for_forking(), Err(expected));
    assert_eq!(session.reset_leaf(), Err(expected));
    assert_eq!(session.set_session_name("blocked"), Err(expected));
    assert_eq!(
        session.set_thinking_level(ThinkingLevel::High, ModelMutationOptions { persist: true }),
        Err(expected)
    );
    assert_eq!(
        session.cycle_thinking_level(ModelMutationOptions { persist: true }),
        Err(expected)
    );
    assert_eq!(
        session.cycle_model(
            CycleDirection::Forward,
            ModelMutationOptions { persist: true }
        ),
        Err(expected)
    );
    assert_eq!(session.thinking_level(), ThinkingLevel::Low);
    assert!(
        lock(&session.settings_manager)
            .get_default_thinking_level()
            .is_none()
    );
    assert!(lock(events).is_empty());
}

async fn assert_unavailable_extension_actions(
    env: &TestEnv,
    mode: Unavailability,
    model: &Model,
    seed_entry: &str,
) {
    let expected_msg = mode.expected().to_string();
    let assert_rejected = |operation: &'static str, error: Result<(), String>| {
        assert_eq!(error, Err(expected_msg.clone()));
        env.assert_single_reported_error(mode, operation);
    };
    let actions = env.session.extension_actions();
    assert_rejected("append_entry", (actions.append_entry)("k".to_owned(), None));
    assert_rejected(
        "set_session_name",
        (actions.set_session_name)("blocked".to_owned()),
    );
    assert_rejected("get_session_name", (actions.get_session_name)().map(|_| ()));
    assert_rejected(
        "set_label",
        (actions.set_label)(seed_entry.to_owned(), Some("label".to_owned())),
    );
    assert_rejected(
        "set_thinking_level",
        (actions.set_thinking_level)(ThinkingLevel::High),
    );
    assert_rejected(
        "set_model",
        (actions.set_model)(model.clone()).await.map(|_| ()),
    );

    let context = env.session.context_actions();
    assert_rejected(
        "context_usage",
        context.get_context_usage.as_ref().expect("usage")().map(|_| ()),
    );
    assert_rejected("compact", context.compact.as_ref().expect("compact")(None));
}

#[tokio::test]
async fn installed_session_access_reports_manager_unavailability() {
    for mode in Unavailability::ALL {
        let model = anthropic_reasoning_model();
        let env = TestEnv::minimal(model.clone()).await;
        env.bind().await;
        env.session.set_session_name("original").expect("seed name");
        let seed_entry = env
            .session
            .manager_update(|manager| {
                manager
                    .append_message(AgentMessage::Standard(Message::User(UserMessage {
                        content: UserContent::Text("hello".to_owned()),
                        timestamp: 1,
                    })))
                    .expect("seed user message")
            })
            .expect("host available");
        let initial_id = env.session.session_id().expect("id");
        let events = Arc::new(Mutex::new(Vec::new()));
        let event_sink = Arc::clone(&events);
        let _unsubscribe = env.session.subscribe(Arc::new(move |event| {
            lock(&event_sink).push(event);
        }));

        let held = mode.apply(&env.session);
        assert_unavailable_session_methods(&env.session, mode.expected(), &events);
        assert_unavailable_extension_actions(&env, mode, &model, &seed_entry).await;

        if let Some((lease, manager)) = held {
            lease.adopt(manager).expect("adopt");
            assert_eq!(env.session.session_id(), Ok(initial_id));
            assert_eq!(env.session.session_name(), Ok(Some("original".to_owned())));
            assert_eq!(env.session.leaf_id(), Ok(Some(seed_entry)));
        } else {
            mode.assert_notice(
                "native setup",
                &env.lifecycle.terminal().subscribe().borrow(),
            );
        }
        drop(env);
    }
}

async fn assert_model_auth_transfer(
    mode: Unavailability,
    authorized_result: bool,
    via_action: bool,
) {
    let initial = anthropic_reasoning_model();
    let target = test_model("barrier-provider", "barrier-plain", false);
    let env = TestEnv::minimal(initial.clone()).await;
    {
        let mut settings = lock(&env.session.settings_manager);
        settings.set_default_model_and_provider(&initial.provider.0, &initial.id);
        settings.set_default_thinking_level(ThinkingLevel::Low);
    }
    env.bind().await;

    let provider = BarrierAuthHandle::register(
        &env.session,
        "barrier-provider",
        vec![target.clone()],
        authorized_result,
    )
    .await;

    let entry_count_before = env
        .session
        .manager_read(|manager| manager.entries().len())
        .expect("entry count");
    let thinking_events = Arc::new(AtomicUsize::new(0));
    let event_count = Arc::clone(&thinking_events);
    let _unsubscribe = env.session.subscribe(Arc::new(move |event| {
        if matches!(event, AgentSessionEvent::ThinkingLevelChanged { .. }) {
            event_count.fetch_add(1, Ordering::SeqCst);
        }
    }));

    let (error, held) = if via_action {
        let actions = env.session.extension_actions();
        let (outcome, held) = provider
            .run_at_auth_barrier(&env.session, mode, (actions.set_model)(target))
            .await;
        (
            outcome.expect_err("availability failure must not collapse into Ok(false)"),
            held,
        )
    } else {
        let (outcome, held) = provider
            .run_at_auth_barrier(
                &env.session,
                mode,
                env.session
                    .set_model(target, ModelMutationOptions { persist: true }),
            )
            .await;
        (outcome.expect_err("availability failure"), held)
    };
    assert_eq!(error, mode.expected().to_string());

    env.assert_single_reported_error(mode, "set_model");
    assert_eq!(env.session.model(), Some(initial.clone()));
    assert_eq!(env.session.thinking_level(), ThinkingLevel::Low);
    {
        let current = lock(&env.session.settings_manager);
        assert_eq!(
            current.get_default_provider().as_deref(),
            Some(initial.provider.0.as_str())
        );
        assert_eq!(
            current.get_default_model().as_deref(),
            Some(initial.id.as_str())
        );
        assert_eq!(
            current.get_default_thinking_level(),
            Some(ThinkingLevel::Low)
        );
    }
    assert_eq!(thinking_events.load(Ordering::SeqCst), 0);
    adopt_and_assert_entries(&env.session, held, entry_count_before);
    drop(env);
}

#[tokio::test]
async fn unavailable_model_and_thinking_mutations_have_no_side_effects() {
    let initial = anthropic_reasoning_model();
    let plain = test_model("barrier-provider", "barrier-plain", false);
    let reasoning = test_model("barrier-provider", "barrier-reasoning", true);
    let env = TestEnv::minimal(initial.clone()).await;
    env.bind().await;
    let provider = BarrierAuthHandle::register(
        &env.session,
        "barrier-provider",
        vec![plain.clone(), reasoning.clone()],
        false,
    )
    .await;

    let refusal = provider
        .run_foreground(
            env.session
                .set_model(plain.clone(), ModelMutationOptions { persist: true }),
        )
        .await
        .expect_err("ordinary missing auth");
    assert!(
        refusal.contains("No API key"),
        "unexpected error: {refusal}"
    );
    assert!(env.lifecycle.last_manager_access_failure().is_none());
    assert!(env.take_errors().is_empty());
    assert_eq!(env.session.model(), Some(initial.clone()));
    assert_eq!(env.session.thinking_level(), ThinkingLevel::Low);

    let actions = env.session.extension_actions();
    assert_eq!(
        provider
            .run_foreground((actions.set_model)(plain.clone()))
            .await,
        Ok(false),
        "ordinary auth refusal returns Ok(false)"
    );
    assert!(env.lifecycle.last_manager_access_failure().is_none());
    assert!(env.take_errors().is_empty());

    provider.set_authorized(true);
    provider
        .run_foreground(
            env.session
                .set_model(plain.clone(), ModelMutationOptions { persist: true }),
        )
        .await
        .expect("ordinary auth success");
    assert_eq!(env.session.model(), Some(plain));
    assert_eq!(env.session.thinking_level(), ThinkingLevel::Off);
    assert_eq!(
        lock(&env.session.settings_manager)
            .get_default_provider()
            .as_deref(),
        Some("barrier-provider")
    );
    assert_eq!(
        provider
            .run_foreground((actions.set_model)(reasoning.clone()))
            .await,
        Ok(true)
    );
    assert_eq!(env.session.model(), Some(reasoning));
    assert!(env.lifecycle.last_manager_access_failure().is_none());
    provider.assert_foreground_ungated_checks(4);
    drop(env);

    for mode in Unavailability::ALL {
        for authorized_result in [true, false] {
            for via_action in [false, true] {
                Box::pin(assert_model_auth_transfer(
                    mode,
                    authorized_result,
                    via_action,
                ))
                .await;
            }
        }
    }
}

async fn assert_queue_listener_transfer(mode: Unavailability, steering: bool) {
    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    env.bind().await;

    let held_slot: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> =
        Arc::new(Mutex::new(None));
    let observed = Arc::new(Mutex::new(Vec::new()));
    let session = Arc::clone(&env.session);
    let slot = Arc::clone(&held_slot);
    let log = Arc::clone(&observed);
    let _unsubscribe = env.session.subscribe(Arc::new(move |event| {
        if let AgentSessionEvent::QueueUpdate {
            steering: event_steering,
            follow_up: event_follow_up,
        } = event
        {
            let got_steering = session.steering_messages();
            let got_follow_up = session.follow_up_messages();
            let count = session.pending_message_count();
            assert_eq!(got_steering, event_steering);
            assert_eq!(got_follow_up, event_follow_up);
            assert_eq!(count, got_steering.len() + got_follow_up.len());
            lock(&log).push((got_steering, got_follow_up));
            *lock(&slot) = mode.apply(&session);
        }
    }));

    let (result, operation) = if steering {
        (
            tokio::time::timeout(
                TIMEOUT,
                env.session
                    .steer("steer-msg".to_owned(), None, Some(InputSource::Interactive)),
            )
            .await
            .expect("steer must not deadlock"),
            "queue_steer",
        )
    } else {
        (
            tokio::time::timeout(
                TIMEOUT,
                env.session.follow_up(
                    "follow-msg".to_owned(),
                    None,
                    Some(InputSource::Interactive),
                ),
            )
            .await
            .expect("follow_up must not deadlock"),
            "queue_follow_up",
        )
    };

    assert_eq!(
        result.expect_err("agent admission must fail after listener transfer"),
        mode.expected().to_string()
    );
    env.assert_single_reported_error(mode, operation);
    assert_eq!(lock(&observed).len(), 1);
    if steering {
        assert_eq!(env.session.steering_messages(), vec!["steer-msg"]);
        assert!(env.session.follow_up_messages().is_empty());
    } else {
        assert!(env.session.steering_messages().is_empty());
        assert_eq!(env.session.follow_up_messages(), vec!["follow-msg"]);
    }
    assert!(
        !env.session.agent().has_queued_messages(),
        "agent queue admission must be rejected"
    );

    adopt_if_held(lock(&held_slot).take());
    drop(env);
}

#[tokio::test]
async fn queue_update_listener_transfer_keeps_display_commit_and_rejects_agent_admission() {
    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    env.bind().await;
    let reads = Arc::new(AtomicUsize::new(0));
    let session = Arc::clone(&env.session);
    let counter = Arc::clone(&reads);
    let _unsubscribe = env.session.subscribe(Arc::new(move |event| {
        if matches!(event, AgentSessionEvent::QueueUpdate { .. }) {
            let _ = session.steering_messages();
            let _ = session.follow_up_messages();
            let _ = session.pending_message_count();
            let unsubscribe_nested = session.subscribe(Arc::new(|_| {}));
            unsubscribe_nested();
            counter.fetch_add(1, Ordering::SeqCst);
        }
    }));

    tokio::time::timeout(TIMEOUT, env.session.steer("s1".to_owned(), None, None))
        .await
        .expect("reentrant steer completes")
        .expect("steer succeeds");
    tokio::time::timeout(TIMEOUT, env.session.follow_up("f1".to_owned(), None, None))
        .await
        .expect("reentrant follow_up completes")
        .expect("follow_up succeeds");
    assert_eq!(reads.load(Ordering::SeqCst), 2);
    assert_eq!(env.session.steering_messages(), vec!["s1"]);
    assert_eq!(env.session.follow_up_messages(), vec!["f1"]);
    assert!(env.session.agent().has_queued_messages());
    drop(env);

    for mode in Unavailability::ALL {
        assert_queue_listener_transfer(mode, true).await;
        assert_queue_listener_transfer(mode, false).await;
    }
}

#[tokio::test]
async fn event_persistence_unavailability_reports_runtime_error() {
    for mode in Unavailability::ALL {
        let model = anthropic_reasoning_model();
        let env = TestEnv::minimal(model.clone()).await;
        env.bind().await;
        let entry_count_before = env
            .session
            .manager_read(|manager| manager.entries().len())
            .expect("entry count");
        env.session
            .overflow_recovery_attempted
            .store(true, Ordering::SeqCst);
        env.session.retry_attempt.store(2, Ordering::SeqCst);

        let forwarded_end = Arc::new(AtomicUsize::new(0));
        let retry_end_emitted = Arc::new(AtomicUsize::new(0));
        let held_slot: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> =
            Arc::new(Mutex::new(None));
        let session = Arc::clone(&env.session);
        let forwarded = Arc::clone(&forwarded_end);
        let retry_end = Arc::clone(&retry_end_emitted);
        let slot = Arc::clone(&held_slot);
        let _unsubscribe = env.session.subscribe(Arc::new(move |event| match event {
            AgentSessionEvent::MessageEnd { .. } => {
                forwarded.fetch_add(1, Ordering::SeqCst);
                *lock(&slot) = mode.apply(&session);
            }
            AgentSessionEvent::AutoRetryEnd { .. } => {
                retry_end.fetch_add(1, Ordering::SeqCst);
            }
            _ => {}
        }));

        let assistant = assistant_stop_message(&model, "forwarded before persistence");
        env.session
            .handle_agent_event(AgentEvent::MessageEnd {
                message: AgentMessage::Standard(Message::Assistant(assistant)),
            })
            .await;

        assert_eq!(forwarded_end.load(Ordering::SeqCst), 1);
        assert_eq!(retry_end_emitted.load(Ordering::SeqCst), 0);
        env.assert_single_reported_error(mode, "persist_message");
        assert!(lock(&env.session.last_assistant_message).is_none());
        assert!(
            env.session
                .overflow_recovery_attempted
                .load(Ordering::SeqCst)
        );
        assert_eq!(env.session.retry_attempt.load(Ordering::SeqCst), 2);

        adopt_and_assert_entries(&env.session, lock(&held_slot).take(), entry_count_before);
        drop(env);
    }
}

#[derive(Clone, Copy)]
enum InputPath {
    Steer,
    FollowUp,
    Prompt,
}

async fn assert_suspended_handled_input(mode: Unavailability, path: InputPath) {
    let gate: BarrierSlot = Arc::new(Mutex::new(None));
    let env =
        TestEnv::with_extensions(vec![handled_input_extension(Arc::clone(&gate))], None).await;
    env.bind().await;

    let barrier = Barrier::new();
    *lock(&gate) = Some(barrier.clone());
    let preflight_results = Arc::new(Mutex::new(Vec::new()));
    let preflight_sink = Arc::clone(&preflight_results);

    let (result, operation, held) = match path {
        InputPath::Steer => {
            let (outcome, held) = run_at_barrier(
                &barrier,
                &env.session,
                mode,
                env.session
                    .steer("handled".to_owned(), None, Some(InputSource::Interactive)),
            )
            .await;
            (outcome, "queue_steer", held)
        }
        InputPath::FollowUp => {
            let (outcome, held) = run_at_barrier(
                &barrier,
                &env.session,
                mode,
                env.session
                    .follow_up("handled".to_owned(), None, Some(InputSource::Interactive)),
            )
            .await;
            (outcome, "queue_follow_up", held)
        }
        InputPath::Prompt => {
            let (outcome, held) = Box::pin(run_at_barrier(
                &barrier,
                &env.session,
                mode,
                env.session.prompt(
                    "handled".to_owned(),
                    Some(PromptOptions {
                        preflight_result: Some(Arc::new(move |ok| lock(&preflight_sink).push(ok))),
                        ..PromptOptions::default()
                    }),
                ),
            ))
            .await;
            (outcome, "prompt", held)
        }
    };

    assert_eq!(
        result.expect_err("handled input must fail when ownership is unavailable"),
        mode.expected().to_string()
    );
    env.assert_single_reported_error(mode, operation);
    if matches!(path, InputPath::Prompt) {
        assert_eq!(*lock(&preflight_results), vec![false]);
    }
    assert!(env.session.steering_messages().is_empty());
    assert!(env.session.follow_up_messages().is_empty());
    assert!(!env.session.agent().has_queued_messages());
    adopt_if_held(held);
    drop(env);
}

#[tokio::test]
async fn suspended_handled_input_fails_post_await_without_success_acknowledgement() {
    for mode in Unavailability::ALL {
        for path in [InputPath::Steer, InputPath::FollowUp, InputPath::Prompt] {
            Box::pin(assert_suspended_handled_input(mode, path)).await;
        }
    }
}

#[derive(Clone, Copy)]
enum DiscoverySchedule {
    StartNoDiscoveryHandlers,
    StartWithDiscovery,
    DiscoveryNonEmpty,
    DiscoveryEmpty,
}

async fn assert_suspended_binding_or_reload(
    mode: Unavailability,
    is_reload: bool,
    schedule: DiscoverySchedule,
) {
    let start_gate: BarrierSlot = Arc::new(Mutex::new(None));
    let discover_gate: BarrierSlot = Arc::new(Mutex::new(None));
    let discover_calls = Arc::new(AtomicUsize::new(0));
    let discovered_skills = Arc::new(Mutex::new(Vec::new()));
    let register_discover = !matches!(schedule, DiscoverySchedule::StartNoDiscoveryHandlers);

    let env = TestEnv::with_extensions(
        vec![lifecycle_barrier_extension(
            Arc::clone(&start_gate),
            Arc::clone(&discover_gate),
            Arc::clone(&discover_calls),
            Arc::clone(&discovered_skills),
            register_discover,
        )],
        None,
    )
    .await;

    if is_reload {
        env.bind().await;
        discover_calls.store(0, Ordering::SeqCst);
    }

    let skill_path = write_skill_file(env.root.path(), "discovered-skill");
    if matches!(
        schedule,
        DiscoverySchedule::StartWithDiscovery | DiscoverySchedule::DiscoveryNonEmpty
    ) {
        *lock(&discovered_skills) = vec![skill_path];
    }

    let prompt_before = env.session.system_prompt();
    let base_prompt_before = lock(&env.session.base_system_prompt).clone();
    let skills_before = env
        .session
        .with_resource_loader(|loader| loader.get_skills().skills.len());

    let barrier = Barrier::new();
    match schedule {
        DiscoverySchedule::StartNoDiscoveryHandlers | DiscoverySchedule::StartWithDiscovery => {
            *lock(&start_gate) = Some(barrier.clone());
        }
        DiscoverySchedule::DiscoveryNonEmpty | DiscoverySchedule::DiscoveryEmpty => {
            *lock(&discover_gate) = Some(barrier.clone());
        }
    }

    let held = if is_reload {
        let (outcome, held) = Box::pin(run_at_barrier(
            &barrier,
            &env.session,
            mode,
            env.session.reload(None),
        ))
        .await;
        assert_eq!(outcome, Err(mode.expected()));
        held
    } else {
        let (outcome, held) = run_at_barrier(
            &barrier,
            &env.session,
            mode,
            env.session.bind_extensions(env.bindings()),
        )
        .await;
        assert_eq!(
            outcome.expect_err("bind_extensions must fail"),
            mode.expected().to_string()
        );
        env.assert_single_reported_error(mode, "bind_extensions");
        held
    };

    if matches!(
        schedule,
        DiscoverySchedule::StartNoDiscoveryHandlers | DiscoverySchedule::StartWithDiscovery
    ) {
        assert_eq!(
            discover_calls.load(Ordering::SeqCst),
            0,
            "resources_discover must not run after rejected session_start"
        );
    }
    assert_discovery_unchanged(
        &env.session,
        skills_before,
        &prompt_before,
        &base_prompt_before,
    );
    adopt_if_held(held);
    drop(env);
}

#[tokio::test]
async fn suspended_start_and_discovery_handlers_fail_post_await_without_commit() {
    for mode in Unavailability::ALL {
        for is_reload in [false, true] {
            for schedule in [
                DiscoverySchedule::StartNoDiscoveryHandlers,
                DiscoverySchedule::StartWithDiscovery,
                DiscoverySchedule::DiscoveryNonEmpty,
                DiscoverySchedule::DiscoveryEmpty,
            ] {
                Box::pin(assert_suspended_binding_or_reload(
                    mode, is_reload, schedule,
                ))
                .await;
            }
        }
    }
}

#[tokio::test]
async fn discovery_loader_override_runs_unlocked_and_rechecks_before_commit() {
    let start_gate: BarrierSlot = Arc::new(Mutex::new(None));
    let discover_gate: BarrierSlot = Arc::new(Mutex::new(None));
    let discover_calls = Arc::new(AtomicUsize::new(0));
    let discovered_skills = Arc::new(Mutex::new(Vec::new()));
    let session_slot: Arc<Mutex<Option<Arc<Session>>>> = Arc::new(Mutex::new(None));
    let held_slot: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> =
        Arc::new(Mutex::new(None));
    let override_ran = Arc::new(AtomicUsize::new(0));
    let transfer_in_override = Arc::new(AtomicBool::new(false));

    let override_session = Arc::clone(&session_slot);
    let override_held = Arc::clone(&held_slot);
    let override_counter = Arc::clone(&override_ran);
    let override_transfer = Arc::clone(&transfer_in_override);
    let skills_override: SkillsOverrideFn = Box::new(move |loaded| {
        {
            let current = lock(&override_session).clone();
            if let Some(session) = current {
                override_counter.fetch_add(1, Ordering::SeqCst);
                let _ = session.with_resource_loader(|loader| loader.get_skills().skills.len());
                let _ = session.session_id().expect("host still owns manager");
                if override_transfer.load(Ordering::SeqCst) {
                    *lock(&override_held) =
                        Some(session.session_manager.checkout().expect("checkout"));
                }
            }
        }
        loaded
    });

    let env = TestEnv::with_extensions(
        vec![lifecycle_barrier_extension(
            start_gate,
            discover_gate,
            discover_calls,
            Arc::clone(&discovered_skills),
            true,
        )],
        Some(skills_override),
    )
    .await;
    *lock(&session_slot) = Some(Arc::clone(&env.session));
    let skill_path = write_skill_file(env.root.path(), "discovered-skill");
    *lock(&discovered_skills) = vec![skill_path];

    let prompt_before = env.session.system_prompt();
    let base_prompt_before = lock(&env.session.base_system_prompt).clone();
    transfer_in_override.store(true, Ordering::SeqCst);

    let error = tokio::time::timeout(TIMEOUT, env.session.bind_extensions(env.bindings()))
        .await
        .expect("unlocked skills_override must not deadlock")
        .expect_err("commit must fail after override checked out manager");
    assert_eq!(error, ManagerAccessError::CheckedOut.to_string());
    assert_eq!(override_ran.load(Ordering::SeqCst), 1);
    env.assert_single_reported_error(Unavailability::CheckedOut, "bind_extensions");
    assert_discovery_unchanged(&env.session, 0, &prompt_before, &base_prompt_before);

    let (lease, manager) = lock(&held_slot).take().expect("held lease");
    lease.adopt(manager).expect("adopt");
    transfer_in_override.store(false, Ordering::SeqCst);
    tokio::time::timeout(TIMEOUT, env.session.bind_extensions(env.bindings()))
        .await
        .expect("host-owned bind completes")
        .expect("host-owned bind succeeds");
    assert_eq!(
        env.session
            .with_resource_loader(|loader| loader.get_skills().skills.len()),
        1
    );
    assert!(env.session.system_prompt().contains("discovered-skill"));
    assert!(
        lock(&env.session.base_system_prompt).contains("discovered-skill"),
        "positive control: host-owned discovery commits discovered skill into prompt"
    );
    drop(env);
}

#[tokio::test]
async fn build_runtime_factory_runs_unlocked_and_gates_session_start() {
    let start_calls = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&start_calls);
    let extension = InlineExtension {
        name: Some("start-counter".to_owned()),
        hidden: false,
        factory: Arc::new(move |api: Arc<ExtensionApi>| {
            let calls = Arc::clone(&calls);
            Box::pin(async move {
                api.on(
                    "session_start",
                    Arc::new(move |_event: ExtensionEvent, _ctx| {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Box::pin(async { HandlerResult::None })
                    }),
                )
                .expect("session_start handler");
                Ok(())
            })
        }),
    };
    let env = TestEnv::with_extensions(vec![extension], None).await;
    let held_slot: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> =
        Arc::new(Mutex::new(None));
    let session = Arc::clone(&env.session);
    let slot = Arc::clone(&held_slot);
    let error = {
        let mut bindings = env.bindings();
        bindings.command_context_actions_factory = Some(Arc::new(move |_assert_active| {
            let _ = session.with_resource_loader(|loader| loader.get_skills().skills.len());
            let _ = lock(&session.extension_command_context_factory).is_some();
            *lock(&slot) = Some(session.session_manager.checkout().expect("checkout"));
            crate::extensions::runner::CommandContextActions::no_ops()
        }));
        tokio::time::timeout(TIMEOUT, env.session.bind_extensions(bindings))
            .await
            .expect("factory callback must not deadlock")
            .expect_err("bind_extensions must reject after factory checked out manager")
    };
    assert_eq!(error, ManagerAccessError::CheckedOut.to_string());
    assert_eq!(
        start_calls.load(Ordering::SeqCst),
        0,
        "session_start must not run after rejected build_runtime recheck"
    );
    env.assert_single_reported_error(Unavailability::CheckedOut, "bind_extensions");
    adopt_if_held(lock(&held_slot).take());
    drop(env);
}

const STREAMING_BUSY_ERROR: &str = "Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message.";

fn custom_payload(text: &str) -> crate::extensions::reasons::CustomMessagePayload {
    crate::extensions::reasons::CustomMessagePayload {
        custom_type: "note".to_owned(),
        content: vec![pi_ai::types::UserBlock::Text(TextContent {
            text: text.to_owned(),
            text_signature: None,
        })],
        display: true,
        details: Some(serde_json::json!({"k": "v"})),
    }
}

fn persisted_custom_message_texts(session: &Session) -> Vec<String> {
    use crate::session_manager::SessionEntry;
    use pi_ai::types::UserBlock;

    session
        .branch_entries()
        .expect("branch entries")
        .into_iter()
        .filter_map(|entry| match entry {
            SessionEntry::CustomMessage(custom) => match custom.content {
                Some(UserContent::Text(text)) => Some(text),
                Some(UserContent::Blocks(blocks)) => blocks.into_iter().find_map(|block| {
                    if let UserBlock::Text(text) = block {
                        Some(text.text)
                    } else {
                        None
                    }
                }),
                None => None,
            },
            _ => None,
        })
        .collect()
}

fn persisted_model_changes(session: &Session) -> Vec<(String, String)> {
    use crate::session_manager::SessionEntry;

    session
        .branch_entries()
        .expect("branch entries")
        .into_iter()
        .filter_map(|entry| match entry {
            SessionEntry::ModelChange(change) => Some((change.provider, change.model_id)),
            _ => None,
        })
        .collect()
}

async fn wait_for_len<T>(items: &Mutex<Vec<T>>, notify: &Notify, expected: usize) {
    loop {
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if lock(items).len() >= expected {
            return;
        }
        notified.await;
    }
}

fn install_done_stream(session: &Session, reply: &'static str) -> Arc<AtomicUsize> {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_fn = Arc::clone(&calls);
    session
        .agent
        .set_stream_function(Some(Arc::new(move |model, _ctx, _opts| {
            calls_fn.fetch_add(1, Ordering::SeqCst);
            let stream = assistant_message_event_stream();
            stream.push(AssistantMessageEvent::Done {
                reason: StopReason::Stop,
                message: assistant_stop_message(model, reply),
            });
            stream
        })));
    calls
}

async fn assert_checked_out_message_delivery(env: &TestEnv) {
    use crate::extensions::runner::{DeliverAs, SendMessageOptions, SendUserMessageOptions};

    let (lease, mgr) = env.session.session_manager.checkout().expect("checkout");
    assert!(
        env.session
            .send_custom_message(
                custom_payload("blocked"),
                Some(SendMessageOptions {
                    trigger_turn: None,
                    deliver_as: Some(DeliverAs::NextTurn),
                }),
            )
            .await
            .expect_err("checked out custom")
            .contains("checked out")
    );
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("send_custom_message", ManagerAccessError::CheckedOut))
    );
    assert!(
        env.session
            .send_user_message(
                UserContent::Text("blocked".into()),
                Some(SendUserMessageOptions {
                    deliver_as: Some(DeliverAs::Steer),
                    expand_prompt_templates: None,
                }),
            )
            .await
            .expect_err("checked out user")
            .contains("checked out")
    );
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("send_user_message", ManagerAccessError::CheckedOut))
    );
    env.session
        .is_agent_run_active
        .store(false, Ordering::Relaxed);
    assert!(
        env.session
            .send_custom_message(
                custom_payload("blocked-trigger"),
                Some(SendMessageOptions {
                    trigger_turn: Some(true),
                    deliver_as: None,
                }),
            )
            .await
            .expect_err("checked out triggered custom message")
            .contains("checked out")
    );
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("send_custom_message", ManagerAccessError::CheckedOut))
    );
    lease.adopt(mgr).expect("adopt");
}

#[tokio::test]
async fn custom_and_user_message_delivery_honors_checked_out_manager() {
    use crate::extensions::runner::{DeliverAs, SendMessageOptions};

    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    env.bind().await;
    let stream_calls = install_done_stream(&env.session, "triggered ok");
    let send_opts = |deliver_as, trigger_turn| {
        Some(SendMessageOptions {
            trigger_turn,
            deliver_as,
        })
    };

    env.session
        .send_custom_message(
            custom_payload("next"),
            send_opts(Some(DeliverAs::NextTurn), None),
        )
        .await
        .expect("next turn");
    assert_eq!(lock(&env.session.pending_next_turn_messages).len(), 1);

    env.session
        .is_agent_run_active
        .store(true, Ordering::Relaxed);
    assert!(!env.session.agent.has_queued_messages());
    env.session
        .send_custom_message(
            custom_payload("fu"),
            send_opts(Some(DeliverAs::FollowUp), None),
        )
        .await
        .expect("follow-up custom message");
    assert!(env.session.agent.has_queued_messages());
    env.session.agent.clear_follow_up_queue();
    assert!(!env.session.agent.has_queued_messages());

    env.session
        .send_custom_message(
            custom_payload("st"),
            send_opts(Some(DeliverAs::Steer), None),
        )
        .await
        .expect("steer custom message");
    assert!(env.session.agent.has_queued_messages());
    env.session.agent.clear_steering_queue();
    assert!(!env.session.agent.has_queued_messages());

    for text in ["d1", "d2"] {
        env.session
            .send_custom_message(custom_payload(text), send_opts(None, Some(false)))
            .await
            .expect("deferred custom message");
    }
    assert_eq!(lock(&env.session.pending_custom_messages).len(), 2);

    // Pre-run Operation error on send_user_message when streaming without deliver_as.
    let busy_err = env
        .session
        .send_user_message(UserContent::Text("while-busy".into()), None)
        .await
        .expect_err("streaming user message without streaming behavior must fail");
    assert_eq!(busy_err, STREAMING_BUSY_ERROR);

    assert_checked_out_message_delivery(&env).await;

    // Triggered custom message runs an agent turn, persists the custom message, and flushes deferred messages.
    env.session
        .send_custom_message(custom_payload("trigger"), send_opts(None, Some(true)))
        .await
        .expect("triggered custom message succeeds");
    assert_eq!(stream_calls.load(Ordering::SeqCst), 1);
    assert!(!env.session.is_streaming());
    assert!(lock(&env.session.pending_custom_messages).is_empty());
    assert_eq!(
        persisted_custom_message_texts(&env.session),
        vec!["trigger", "d1", "d2"]
    );
    drop(env);
}

#[tokio::test]
async fn flush_pending_custom_messages_preserves_order_on_mid_flush_checkout() {
    use crate::extensions::runner::SendMessageOptions;

    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    env.session
        .is_agent_run_active
        .store(true, Ordering::Relaxed);
    for text in ["deferred-1", "deferred-2"] {
        env.session
            .send_custom_message(
                custom_payload(text),
                Some(SendMessageOptions {
                    deliver_as: None,
                    trigger_turn: Some(false),
                }),
            )
            .await
            .expect("queue deferred");
    }
    env.session
        .is_agent_run_active
        .store(false, Ordering::Relaxed);

    let held: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> = Arc::default();
    let held_sub = Arc::clone(&held);
    let sess_sub = Arc::clone(&env.session);
    let unsub = env.session.subscribe(Arc::new(move |event| {
        if matches!(event, AgentSessionEvent::MessageEnd { .. }) && lock(&held_sub).is_none() {
            *lock(&held_sub) = Some(sess_sub.session_manager.checkout().expect("checkout"));
        }
    }));
    assert_eq!(
        env.session
            .flush_pending_custom_messages()
            .expect_err("second message must see checkout"),
        ManagerAccessError::CheckedOut
    );
    unsub();
    assert_eq!(lock(&env.session.pending_custom_messages).len(), 1);
    adopt_if_held(lock(&held).take());
    assert_eq!(
        persisted_custom_message_texts(&env.session),
        vec!["deferred-1"]
    );
    env.session
        .flush_pending_custom_messages()
        .expect("remaining message flushes after adopt");
    assert!(lock(&env.session.pending_custom_messages).is_empty());
    assert_eq!(
        persisted_custom_message_texts(&env.session),
        vec!["deferred-1", "deferred-2"]
    );
    drop(env);
}

#[tokio::test]
async fn scoped_model_cycling_persists_and_rejects_checked_out_manager() {
    use crate::model_resolver::ScopedModel;

    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    // With 0 available models (no credentials), cycle_model returns Ok(None).
    assert_eq!(
        env.session
            .cycle_model(CycleDirection::Forward, ModelMutationOptions::default())
            .expect("empty cycle"),
        None
    );

    env.session
        .model_runtime()
        .set_runtime_api_key("anthropic", "test-key".to_owned(), None)
        .await
        .expect("api key");
    let available = env.session.model_runtime().get_available_snapshot();
    assert!(available.len() >= 2, "need at least 2 builtin models");

    let settings = env.session.settings_manager();
    let assert_default_model = |model: &Model| {
        assert_eq!(
            lock(&settings).get_default_provider().as_deref(),
            Some(model.provider.0.as_str())
        );
        assert_eq!(
            lock(&settings).get_default_model().as_deref(),
            Some(model.id.as_str())
        );
    };

    // Available cycling with persist: true updates default model and records a model_change entry.
    let cycled = env
        .session
        .cycle_model(
            CycleDirection::Forward,
            ModelMutationOptions { persist: true },
        )
        .expect("available cycle")
        .expect("cycled model");
    assert!(!cycled.is_scoped);
    assert_default_model(&cycled.model);
    assert_eq!(
        persisted_model_changes(&env.session),
        vec![(cycled.model.provider.0.clone(), cycled.model.id.clone())]
    );

    // Scoped cycling across 2 available models with persist: true and checked-out negative control.
    env.session.set_scoped_models(vec![
        ScopedModel {
            model: available[0].clone(),
            thinking_level: Some(ThinkingLevel::Low),
        },
        ScopedModel {
            model: available[1].clone(),
            thinking_level: Some(ThinkingLevel::High),
        },
    ]);
    let scoped = env
        .session
        .cycle_model(
            CycleDirection::Forward,
            ModelMutationOptions { persist: true },
        )
        .expect("scoped cycle")
        .expect("scoped result");
    assert!(scoped.is_scoped);
    assert_default_model(&scoped.model);
    assert_eq!(
        persisted_model_changes(&env.session),
        vec![
            (cycled.model.provider.0, cycled.model.id),
            (scoped.model.provider.0, scoped.model.id),
        ]
    );

    let (lease, mgr) = env.session.session_manager.checkout().expect("checkout");
    assert_eq!(
        env.session
            .cycle_model(CycleDirection::Forward, ModelMutationOptions::default())
            .expect_err("checked out scoped cycle"),
        ManagerAccessError::CheckedOut
    );
    lease.adopt(mgr).expect("adopt");
    drop(env);
}

fn tree_hook_extension(
    checkout_flag: Arc<AtomicBool>,
    session_slot: Arc<Mutex<Option<Arc<Session>>>>,
    held_slot: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>>,
) -> InlineExtension {
    use crate::extensions::results::{ExtensionBranchSummary, SessionBeforeResult};

    InlineExtension {
        name: Some("tree-hook".into()),
        hidden: false,
        factory: Arc::new(move |api: Arc<ExtensionApi>| {
            let checkout_flag = Arc::clone(&checkout_flag);
            let session_slot = Arc::clone(&session_slot);
            let held_slot = Arc::clone(&held_slot);
            Box::pin(async move {
                api.on(
                    "session_before_tree",
                    Arc::new(move |_event, _ctx| {
                        let checkout_flag = Arc::clone(&checkout_flag);
                        let session_slot = Arc::clone(&session_slot);
                        let held_slot = Arc::clone(&held_slot);
                        Box::pin(async move {
                            if checkout_flag.load(Ordering::SeqCst) {
                                let lease = {
                                    let current = lock(&session_slot).clone();
                                    current.map(|s| s.session_manager.checkout().expect("checkout"))
                                };
                                if let Some(lease) = lease {
                                    *lock(&held_slot) = Some(lease);
                                }
                                return HandlerResult::None;
                            }
                            HandlerResult::SessionBefore(SessionBeforeResult::Tree {
                                cancel: false,
                                summary: Some(ExtensionBranchSummary {
                                    summary: "ext summary".into(),
                                    details: Some(serde_json::json!({"source": "ext"})),
                                    usage: None,
                                }),
                                custom_instructions: None,
                                replace_instructions: None,
                                label: None,
                            })
                        })
                    }),
                )
                .expect("register session_before_tree");
                Ok(())
            })
        }),
    }
}

#[tokio::test]
async fn tree_navigation_honors_checked_out_manager_and_extension_summary() {
    use crate::core::agent_session::NavigateTreeOptions;

    let checkout_in_tree = Arc::new(AtomicBool::new(false));
    let session_slot: Arc<Mutex<Option<Arc<Session>>>> = Arc::default();
    let held_slot: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> = Arc::default();
    let tree_ext = tree_hook_extension(
        Arc::clone(&checkout_in_tree),
        Arc::clone(&session_slot),
        Arc::clone(&held_slot),
    );
    let env = TestEnv::with_extensions(vec![tree_ext], None).await;
    *lock(&session_slot) = Some(Arc::clone(&env.session));
    env.bind().await;
    let (_id1, id2, _id3) = env
        .session
        .manager_update(|manager| {
            let mut add = |text: &str, ts: i64| {
                manager
                    .append_message(AgentMessage::Standard(Message::User(UserMessage {
                        content: UserContent::Text(text.into()),
                        timestamp: ts,
                    })))
                    .expect("append user")
            };
            (add("one", 1), add("two", 2), add("three", 3))
        })
        .expect("seed tree");

    let (lease, mgr) = env.session.session_manager.checkout().expect("checkout");
    assert!(
        env.session
            .navigate_tree(&id2, NavigateTreeOptions::default())
            .await
            .expect_err("checked out tree")
            .contains("checked out")
    );
    lease.adopt(mgr).expect("adopt");

    assert!(
        env.session
            .navigate_tree("nonexistent-id", NavigateTreeOptions::default())
            .await
            .expect_err("missing target")
            .contains("not found")
    );

    checkout_in_tree.store(true, Ordering::SeqCst);
    assert!(
        env.session
            .navigate_tree(&id2, NavigateTreeOptions::default())
            .await
            .expect_err("mid-tree checkout")
            .contains("checked out")
    );
    assert!(lock(&env.session.branch_summary_abort).is_none());
    adopt_if_held(lock(&held_slot).take());
    checkout_in_tree.store(false, Ordering::SeqCst);

    let plain = env
        .session
        .navigate_tree(
            &id2,
            NavigateTreeOptions {
                summarize: false,
                label: Some("lbl-plain".into()),
                ..NavigateTreeOptions::default()
            },
        )
        .await
        .expect("plain branch");
    assert!(!plain.cancelled);
    let summarized = env
        .session
        .navigate_tree(
            &id2,
            NavigateTreeOptions {
                summarize: true,
                label: Some("lbl-sum".into()),
                ..NavigateTreeOptions::default()
            },
        )
        .await
        .expect("summarized branch");
    assert_eq!(
        summarized
            .summary_entry
            .as_ref()
            .map(|s| s.summary.as_str()),
        Some("ext summary")
    );
    drop(env);
}

#[tokio::test]
async fn compaction_rejects_checked_out_manager_at_entry_mid_auth_and_without_model() {
    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    let (lease, mgr) = env.session.session_manager.checkout().expect("checkout");
    assert!(
        env.session
            .compact(None)
            .await
            .expect_err("checked out compact")
            .contains("checked out")
    );
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("compact", ManagerAccessError::CheckedOut))
    );
    lease.adopt(mgr).expect("adopt");

    let auth_model = test_model("compact-auth", "compact-m", true);
    let auth_handle =
        BarrierAuthHandle::register(&env.session, "compact-auth", vec![auth_model.clone()], true)
            .await;
    env.session.agent.set_model(auth_model);
    let (compact_res, compact_held) = Box::pin(auth_handle.run_at_resolve_barrier(
        &env.session,
        Unavailability::CheckedOut,
        env.session.compact(None),
    ))
    .await;
    assert!(
        compact_res
            .expect_err("mid-auth compact checkout")
            .contains("checked out")
    );
    assert!(lock(&env.session.compaction_abort).is_none());
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("compact", ManagerAccessError::CheckedOut))
    );
    adopt_if_held(compact_held);

    env.session.agent.state().model = Agent::new(AgentOptions::default()).state().model.clone();
    assert!(
        env.session.model().is_none(),
        "unset placeholder model must map to None"
    );
    let no_model_err = env
        .session
        .compact(None)
        .await
        .expect_err("unset model must reject compaction");
    assert_eq!(
        no_model_err,
        crate::auth_guidance::format_no_model_selected_message()
    );
    assert!(no_model_err.contains("No model selected"), "{no_model_err}");
    drop(env);
}

#[tokio::test]
async fn bash_exports_tools_and_share_reject_checked_out_manager() {
    use crate::core::agent_session::BashExecutionOptions;
    use crate::extensions::types::ToolDefinition;
    use crate::modes::interactive::session_share::ShareSessionSource;
    use crate::tools::bash::{BashExecOutcome, BashOperations};

    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    let dummy_tool = env.session.definition_to_agent_tool(&ToolDefinition {
        name: "probe".into(),
        label: "probe".into(),
        description: "probe".into(),
        prompt_snippet: None,
        prompt_guidelines: None,
        parameters: serde_json::json!({"type": "object"}),
        constrained_sampling: None,
        render_shell: None,
        prepare_arguments: None,
        execution_mode: None,
        render_call: None,
        render_result: None,
        execute: Arc::new(|_, _, _, _, _| {
            Box::pin(async {
                Ok(pi_agent_core::types::AgentToolResult {
                    content: Vec::new(),
                    details: serde_json::Value::Null,
                    usage: None,
                    added_tool_names: None,
                    terminate: None,
                })
            })
        }),
    });

    let (lease, mgr) = env.session.session_manager.checkout().expect("checkout");
    assert!(
        env.session
            .execute_bash("echo hi", None, None)
            .await
            .expect_err("bash checked out")
            .contains("checked out")
    );
    let html_err =
        AgentSession::export_to_html(&env.session, None, None, &crate::export_html::NoThemeSource)
            .expect_err("html checked out");
    assert!(html_err.to_string().contains("checked out"));
    let jsonl_err = env
        .session
        .export_to_jsonl(None)
        .expect_err("jsonl checked out");
    assert!(jsonl_err.to_string().contains("checked out"));
    assert_eq!(
        env.session
            .session_manager()
            .expect_err("share checked out"),
        ManagerAccessError::CheckedOut
    );
    let tool_err = (dummy_tool.execute)("call-1", &serde_json::json!({}), None, None)
        .await
        .expect_err("tool checked out");
    assert!(tool_err.to_string().contains("checked out"), "{tool_err}");
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("tool_context", ManagerAccessError::CheckedOut))
    );
    assert!(
        env.session
            .bind_extensions(env.bindings())
            .await
            .expect_err("bind checked out")
            .contains("checked out")
    );
    lease.adopt(mgr).expect("adopt");

    let bash_held: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> = Arc::default();
    let bash_held_op = Arc::clone(&bash_held);
    let bash_session = Arc::clone(&env.session);
    let ops = BashOperations {
        exec: Arc::new(move |_cmd, _cwd, _opts| {
            let held = Arc::clone(&bash_held_op);
            let s = Arc::clone(&bash_session);
            Box::pin(async move {
                *lock(&held) = Some(s.session_manager.checkout().expect("mid-bash checkout"));
                Ok(BashExecOutcome { exit_code: Some(0) })
            })
        }),
    };
    let mid_bash_err = env
        .session
        .execute_bash(
            "echo ok",
            None,
            Some(BashExecutionOptions {
                exclude_from_context: false,
                id: None,
                operations: Some(ops),
            }),
        )
        .await
        .expect_err("record_bash_result must fail after checkout");
    assert!(mid_bash_err.contains("checked out"), "{mid_bash_err}");
    adopt_if_held(lock(&bash_held).take());
    drop(env);
}

fn assert_single_checked_out_error(errs: &Mutex<Vec<RecordedError>>, operation: &'static str) {
    let recorded = std::mem::take(&mut *lock(errs));
    assert_eq!(recorded.len(), 1, "{recorded:?}");
    assert_eq!(recorded[0].extension_path, "");
    assert_eq!(recorded[0].event, operation);
    assert_eq!(
        recorded[0].error,
        ManagerAccessError::CheckedOut.to_string()
    );
    Unavailability::CheckedOut.assert_notice(operation, &recorded[0].notice_at_callback);
}

async fn assert_checked_out_extension_actions(
    env: &TestEnv,
    ext_actions: &crate::extensions::runner::ExtensionActions,
    entry_id: &str,
    runner_errs: &Mutex<Vec<RecordedError>>,
    err_notify: &Notify,
) {
    let (lease, mgr) = env.session.session_manager.checkout().expect("checkout");
    assert!(
        (ext_actions.set_label)(entry_id.to_owned(), Some("lbl".into()))
            .expect_err("set_label checked out")
            .contains("checked out")
    );
    assert_single_checked_out_error(runner_errs, "set_label");

    let mut notices = env.lifecycle.terminal().subscribe();
    (ext_actions.send_message)(custom_payload("a"), None);
    for (trigger_second, operation) in [(false, "send_message"), (true, "send_user_message")] {
        if trigger_second {
            (ext_actions.send_user_message)(UserContent::Text("u".into()), None);
        }
        tokio::time::timeout(TIMEOUT, notices.changed())
            .await
            .expect("manager failure notice")
            .expect("watch live");
        tokio::time::timeout(TIMEOUT, wait_for_len(runner_errs, err_notify, 1))
            .await
            .expect("manager failure error sink");
        assert_eq!(
            env.lifecycle.last_manager_access_failure(),
            Some((operation, ManagerAccessError::CheckedOut))
        );
        assert_single_checked_out_error(runner_errs, operation);
    }
    lease.adopt(mgr).expect("adopt");
}

#[tokio::test]
async fn extension_and_context_actions_cover_checked_out_operation_errors_and_drop() {
    use crate::extensions::runner::SendUserMessageOptions;

    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    let runner_errs: Arc<Mutex<Vec<RecordedError>>> = Arc::default();
    let err_notify = Arc::new(Notify::new());
    let sink = Arc::clone(&runner_errs);
    let wake = Arc::clone(&err_notify);
    let lifecycle_for_sink = env.lifecycle.clone();
    env.session
        .bind_extensions(ExtensionBindings {
            on_error: Some(Arc::new(move |err| {
                let notice = lifecycle_for_sink.terminal().subscribe().borrow().clone();
                lock(&sink).push(RecordedError {
                    extension_path: err.extension_path.clone(),
                    event: err.event.clone(),
                    error: err.error.clone(),
                    notice_at_callback: notice,
                });
                wake.notify_one();
            })),
            ..ExtensionBindings::default()
        })
        .await
        .expect("bind");
    let entry_id = env
        .session
        .manager_update(|m| {
            m.append_message(AgentMessage::Standard(Message::User(UserMessage {
                content: UserContent::Text("seed".into()),
                timestamp: 1,
            })))
            .expect("seed")
        })
        .expect("seed");
    let ext_actions = env.session.extension_actions();
    let ctx_actions = env.session.context_actions();

    assert_checked_out_extension_actions(&env, &ext_actions, &entry_id, &runner_errs, &err_notify)
        .await;

    (ext_actions.set_label)(entry_id.clone(), Some("ok-label".into())).expect("set_label ok");
    assert_eq!(
        env.session
            .manager_read(|m| m.get_label(&entry_id).map(str::to_owned))
            .expect("read persisted label"),
        Some("ok-label".to_owned())
    );

    // Real pre-run Operation refusal on send_user_message emits one exact runtime diagnostic.
    env.session
        .is_agent_run_active
        .store(true, Ordering::Relaxed);
    (ext_actions.send_user_message)(
        UserContent::Text("fail-user".into()),
        Some(SendUserMessageOptions::default()),
    );
    tokio::time::timeout(TIMEOUT, wait_for_len(&runner_errs, &err_notify, 1))
        .await
        .expect("send_user_message operation error reported");
    let op_errs = std::mem::take(&mut *lock(&runner_errs));
    assert_eq!(op_errs.len(), 1, "{op_errs:?}");
    assert_eq!(op_errs[0].extension_path, "<runtime>");
    assert_eq!(op_errs[0].event, "send_user_message");
    assert_eq!(op_errs[0].error, STREAMING_BUSY_ERROR);
    env.session
        .is_agent_run_active
        .store(false, Ordering::Relaxed);

    let compact_done = Arc::new(Notify::new());
    let compact_wake = Arc::clone(&compact_done);
    let unsub = env.session.subscribe(Arc::new(move |event| {
        if matches!(event, AgentSessionEvent::CompactionEnd { .. }) {
            compact_wake.notify_one();
        }
    }));
    let compact_action = ctx_actions.compact.expect("compact action");
    let compact_notified = compact_done.notified();
    tokio::pin!(compact_notified);
    compact_notified.as_mut().enable();
    compact_action(None).expect("compact spawned");
    tokio::time::timeout(TIMEOUT, compact_notified)
        .await
        .expect("spawned compact finished");
    unsub();
    let weak_session = Arc::downgrade(&env.session);
    drop(env);
    tokio::time::timeout(TIMEOUT, async {
        while weak_session.strong_count() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("spawned compact released session");
    assert_eq!(
        compact_action(None).expect_err("dropped session"),
        "the session is gone"
    );
}

#[tokio::test]
async fn retry_cancellation_and_state_events_cover_checked_out_and_custom_persistence() {
    let env = TestEnv::minimal(anthropic_reasoning_model()).await;
    env.bind().await;

    // prepare_retry cancelled via abort_retry exercises retry cancellation and fallback "Unknown error".
    let mut err_assistant = assistant_stop_message(&anthropic_reasoning_model(), "");
    err_assistant.stop_reason = StopReason::Error;
    err_assistant.error_message = None;
    {
        let retry_fut = env.session.prepare_retry(&err_assistant);
        tokio::pin!(retry_fut);
        assert!(futures_util::poll!(&mut retry_fut).is_pending());
        env.session.abort_retry();
        assert!(!retry_fut.await.expect("cancelled retry returns Ok(false)"));
    }

    // MessageEnd with AgentMessage::Custom (role == "custom") persists custom entry.
    let custom_msg = super::helpers::custom_message(
        "custom-kind".into(),
        UserContent::Text("hello custom".into()),
        true,
        Some(serde_json::json!({"ok": 1})),
    );
    env.session
        .handle_agent_event(AgentEvent::MessageEnd {
            message: custom_msg.clone(),
        })
        .await;
    assert_eq!(env.session.branch_entries().expect("entries").len(), 1);

    // MessageStart queue dequeue and TurnEnd flush report CheckedOut without panicking.
    lock(&env.session.steering_messages).push("steer-1".into());
    let (lease, mgr) = env.session.session_manager.checkout().expect("checkout");
    env.session
        .handle_agent_event(AgentEvent::MessageStart {
            message: AgentMessage::Standard(Message::User(UserMessage {
                content: UserContent::Text("steer-1".into()),
                timestamp: 2,
            })),
        })
        .await;
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("message_start_queue", ManagerAccessError::CheckedOut))
    );
    env.session
        .handle_agent_event(AgentEvent::TurnEnd {
            message: custom_msg,
            tool_results: Vec::new(),
        })
        .await;
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some((
            "flush_pending_custom_messages",
            ManagerAccessError::CheckedOut
        ))
    );
    lease.adopt(mgr).expect("adopt");

    // AutoRetryEnd subscriber checking out manager exercises message_end_retry error reporting.
    let held: Arc<Mutex<Option<(SessionManagerLease, SessionManager)>>> = Arc::default();
    let held_sub = Arc::clone(&held);
    let sess_sub = Arc::clone(&env.session);
    let unsub = env.session.subscribe(Arc::new(move |event| {
        if matches!(event, AgentSessionEvent::AutoRetryEnd { success: true, .. }) {
            *lock(&held_sub) = Some(sess_sub.session_manager.checkout().expect("checkout"));
        }
    }));
    env.session.retry_attempt.store(1, Ordering::Relaxed);
    let ok_assistant = AssistantMessage {
        stop_reason: StopReason::Stop,
        ..err_assistant
    };
    env.session
        .handle_agent_event(AgentEvent::MessageEnd {
            message: AgentMessage::Standard(Message::Assistant(ok_assistant)),
        })
        .await;
    unsub();
    assert_eq!(
        env.lifecycle.last_manager_access_failure(),
        Some(("message_end_retry", ManagerAccessError::CheckedOut))
    );
    adopt_if_held(lock(&held).take());
    drop(env);
}
