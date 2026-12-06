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
use pi_ai::auth::types::{ApiKeyAuth, AuthCheck, AuthType, ProviderAuth};
use pi_ai::models::{Provider, ProviderModelError};
use pi_ai::types::{
    Api, AssistantBlock, AssistantMessage, Context, Message, Modality, Model, ModelCost,
    ModelCostRates, ProviderId, SimpleStreamOptions, StopReason, StreamOptions, TextContent, Usage,
    UserContent, UserMessage,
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

#[derive(Clone, Debug)]
struct RecordedError {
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
            event: error.event.clone(),
            error: error.error.clone(),
            notice_at_callback: notice,
        });
    })
}

fn test_model(provider: &str, id: &str, reasoning: bool) -> Model {
    Model {
        id: id.to_owned(),
        name: id.to_owned(),
        api: Api::from("openai-completions"),
        provider: ProviderId(provider.to_owned()),
        base_url: "https://example.test/v1".to_owned(),
        reasoning,
        thinking_level_map: None,
        input: vec![Modality::Text],
        cost: ModelCost {
            rates: ModelCostRates {
                input: 0.0,
                output: 0.0,
                cache_read: 0.0,
                cache_write: 0.0,
            },
            tiers: None,
        },
        context_window: 100_000,
        max_tokens: 4_096,
        sampling_params: None,
        headers: None,
        compat: None,
    }
}

fn anthropic_reasoning_model() -> Model {
    pi_ai::providers::catalog::get_builtin_model("anthropic", "claude-sonnet-4-5")
        .expect("pinned builtin model")
}

struct BarrierAuthState {
    token: u64,
    authorized: AtomicBool,
    gate: Mutex<Option<Barrier>>,
    background_checks_tx: watch::Sender<usize>,
    foreground_gated_entered: AtomicUsize,
    foreground_gated_completed: AtomicUsize,
    foreground_ungated: AtomicUsize,
}

impl BarrierAuthState {
    async fn check_auth(&self) -> Result<Option<AuthCheck>, pi_ai::auth::types::AuthError> {
        let is_foreground = FOREGROUND_MODEL_AUTH
            .try_with(|active| *active == self.token)
            .unwrap_or(false);
        let barrier = if is_foreground {
            lock(&self.gate).take()
        } else {
            None
        };
        let gated = barrier.is_some();
        if let Some(barrier) = barrier {
            self.foreground_gated_entered.fetch_add(1, Ordering::SeqCst);
            barrier.enter_and_wait().await;
            self.foreground_gated_completed
                .fetch_add(1, Ordering::SeqCst);
        }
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
            gate: Mutex::new(None),
            background_checks_tx,
            foreground_gated_entered: AtomicUsize::new(0),
            foreground_gated_completed: AtomicUsize::new(0),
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
        assert_eq!(state.foreground_gated_entered.load(Ordering::SeqCst), 0);
        assert_eq!(state.foreground_gated_completed.load(Ordering::SeqCst), 0);
        assert_eq!(state.foreground_ungated.load(Ordering::SeqCst), 0);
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

    async fn run_at_auth_barrier<F: Future>(
        &self,
        session: &Session,
        mode: Unavailability,
        future: F,
    ) -> (F::Output, Option<(SessionManagerLease, SessionManager)>) {
        let entered_before = self.state.foreground_gated_entered.load(Ordering::SeqCst);
        let completed_before = self.state.foreground_gated_completed.load(Ordering::SeqCst);
        let barrier = Barrier::new();
        assert!(
            lock(&self.state.gate).replace(barrier.clone()).is_none(),
            "foreground auth barrier must not already be armed"
        );

        let (output, held) = self
            .run_foreground(run_at_barrier_with(&barrier, session, mode, future, || {
                assert!(
                    lock(&self.state.gate).is_none(),
                    "foreground auth check must consume the armed barrier"
                );
                assert_eq!(
                    self.state.foreground_gated_entered.load(Ordering::SeqCst),
                    entered_before + 1,
                    "foreground setter must enter auth before ownership transfer"
                );
                assert_eq!(
                    self.state.foreground_gated_completed.load(Ordering::SeqCst),
                    completed_before,
                    "foreground setter must remain suspended in auth during transfer"
                );
            }))
            .await;

        assert_eq!(
            self.state.foreground_gated_completed.load(Ordering::SeqCst),
            completed_before + 1,
            "foreground auth check must resume and finish after barrier release"
        );
        assert_eq!(self.state.foreground_ungated.load(Ordering::SeqCst), 0);
        assert_eq!(
            *self.background_checks.borrow(),
            BACKGROUND_REFRESH_AUTH_CHECKS,
            "no extra background refresh auth pass may compete after drain"
        );
        (output, held)
    }

    fn assert_foreground_ungated_checks(&self, expected: usize) {
        assert_eq!(
            self.state.foreground_ungated.load(Ordering::SeqCst),
            expected
        );
        assert_eq!(
            self.state.foreground_gated_entered.load(Ordering::SeqCst),
            0
        );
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
        let auth = ProviderAuth {
            api_key: Some(ApiKeyAuth {
                name: "Barrier test key".to_owned(),
                login: None,
                check: Some(Arc::new(move |_input| {
                    let state = Arc::clone(&state);
                    Box::pin(async move { state.check_auth().await })
                })),
                resolve: Arc::new(|_input| Box::pin(async { Ok(None) })),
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
                            let barrier = lock(&gate).take();
                            if let Some(barrier) = barrier {
                                barrier.enter_and_wait().await;
                            }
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
                            let barrier = lock(&gate).take();
                            if let Some(barrier) = barrier {
                                barrier.enter_and_wait().await;
                            }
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
                                let barrier = lock(&gate).take();
                                if let Some(barrier) = barrier {
                                    barrier.enter_and_wait().await;
                                }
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
    let actions = env.session.extension_actions();
    assert_eq!(
        (actions.append_entry)("k".to_owned(), None),
        Err(expected_msg.clone())
    );
    env.assert_single_reported_error(mode, "append_entry");
    assert_eq!(
        (actions.set_session_name)("blocked".to_owned()),
        Err(expected_msg.clone())
    );
    env.assert_single_reported_error(mode, "set_session_name");
    assert_eq!((actions.get_session_name)(), Err(expected_msg.clone()));
    env.assert_single_reported_error(mode, "get_session_name");
    assert_eq!(
        (actions.set_label)(seed_entry.to_owned(), Some("label".to_owned())),
        Err(expected_msg.clone())
    );
    env.assert_single_reported_error(mode, "set_label");
    assert_eq!(
        (actions.set_thinking_level)(ThinkingLevel::High),
        Err(expected_msg.clone())
    );
    env.assert_single_reported_error(mode, "set_thinking_level");
    assert_eq!(
        (actions.set_model)(model.clone()).await,
        Err(expected_msg.clone())
    );
    env.assert_single_reported_error(mode, "set_model");

    let context = env.session.context_actions();
    assert_eq!(
        context.get_context_usage.as_ref().expect("usage")(),
        Err(expected_msg.clone())
    );
    env.assert_single_reported_error(mode, "context_usage");
    assert_eq!(
        context.compact.as_ref().expect("compact")(None),
        Err(expected_msg)
    );
    env.assert_single_reported_error(mode, "compact");
}

#[tokio::test]
async fn installed_session_access_reports_manager_unavailability() {
    for mode in Unavailability::ALL {
        let model = anthropic_reasoning_model();
        let env = TestEnv::build(
            Vec::new(),
            None,
            model.clone(),
            ThinkingLevel::Low,
            Settings::new(),
        )
        .await;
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
    let env = TestEnv::build(
        Vec::new(),
        None,
        initial.clone(),
        ThinkingLevel::Low,
        Settings::new(),
    )
    .await;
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

    if let Some((lease, manager)) = held {
        lease.adopt(manager).expect("adopt");
        assert_eq!(
            env.session
                .manager_read(|manager| manager.entries().len())
                .expect("entries"),
            entry_count_before
        );
    }
    drop(env);
}

#[tokio::test]
async fn unavailable_model_and_thinking_mutations_have_no_side_effects() {
    let initial = anthropic_reasoning_model();
    let plain = test_model("barrier-provider", "barrier-plain", false);
    let reasoning = test_model("barrier-provider", "barrier-reasoning", true);
    let env = TestEnv::build(
        Vec::new(),
        None,
        initial.clone(),
        ThinkingLevel::Low,
        Settings::new(),
    )
    .await;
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
    let env = TestEnv::build(
        Vec::new(),
        None,
        anthropic_reasoning_model(),
        ThinkingLevel::Low,
        Settings::new(),
    )
    .await;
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

    let held = lock(&held_slot).take();
    if let Some((lease, manager)) = held {
        lease.adopt(manager).expect("adopt");
    }
    drop(env);
}

#[tokio::test]
async fn queue_update_listener_transfer_keeps_display_commit_and_rejects_agent_admission() {
    let env = TestEnv::build(
        Vec::new(),
        None,
        anthropic_reasoning_model(),
        ThinkingLevel::Low,
        Settings::new(),
    )
    .await;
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
        let env = TestEnv::build(
            Vec::new(),
            None,
            model.clone(),
            ThinkingLevel::Low,
            Settings::new(),
        )
        .await;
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

        let held = lock(&held_slot).take();
        if let Some((lease, manager)) = held {
            lease.adopt(manager).expect("adopt");
            assert_eq!(
                env.session
                    .manager_read(|manager| manager.entries().len())
                    .expect("entries"),
                entry_count_before
            );
        }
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
    let env = TestEnv::build(
        vec![handled_input_extension(Arc::clone(&gate))],
        None,
        anthropic_reasoning_model(),
        ThinkingLevel::Low,
        Settings::new(),
    )
    .await;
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
    if let Some((lease, manager)) = held {
        lease.adopt(manager).expect("adopt");
    }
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

    let env = TestEnv::build(
        vec![lifecycle_barrier_extension(
            Arc::clone(&start_gate),
            Arc::clone(&discover_gate),
            Arc::clone(&discover_calls),
            Arc::clone(&discovered_skills),
            register_discover,
        )],
        None,
        anthropic_reasoning_model(),
        ThinkingLevel::Low,
        Settings::new(),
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
    assert_eq!(
        env.session
            .with_resource_loader(|loader| loader.get_skills().skills.len()),
        skills_before
    );
    assert_eq!(env.session.system_prompt(), prompt_before);
    assert_eq!(*lock(&env.session.base_system_prompt), base_prompt_before);
    assert!(!env.session.system_prompt().contains("discovered-skill"));

    if let Some((lease, manager)) = held {
        lease.adopt(manager).expect("adopt");
    }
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

    let env = TestEnv::build(
        vec![lifecycle_barrier_extension(
            start_gate,
            discover_gate,
            discover_calls,
            Arc::clone(&discovered_skills),
            true,
        )],
        Some(skills_override),
        anthropic_reasoning_model(),
        ThinkingLevel::Low,
        Settings::new(),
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
    assert_eq!(
        env.session
            .with_resource_loader(|loader| loader.get_skills().skills.len()),
        0
    );
    assert_eq!(env.session.system_prompt(), prompt_before);
    assert_eq!(*lock(&env.session.base_system_prompt), base_prompt_before);
    assert!(!env.session.system_prompt().contains("discovered-skill"));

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
    let env = TestEnv::build(
        vec![extension],
        None,
        anthropic_reasoning_model(),
        ThinkingLevel::Low,
        Settings::new(),
    )
    .await;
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
    let held = lock(&held_slot).take();
    if let Some((lease, manager)) = held {
        lease.adopt(manager).expect("adopt");
    }
    drop(env);
}
