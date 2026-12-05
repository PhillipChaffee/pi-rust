#![expect(clippy::expect_used, reason = "scripted outcomes must be present")]

use std::collections::VecDeque;
use tokio::sync::Mutex;

use pi_tui::terminal::{InputHandler, ResizeHandler, Terminal};
use pi_tui::tui::TuiConfig;
use pi_tui::tui_main_screen::{TuiMainScreen, TuiMainScreenConfig};

use super::*;
use crate::settings_manager::{Settings, SettingsManagerCreateOptions};

static LOCK: std::sync::LazyLock<Mutex<()>> = std::sync::LazyLock::new(|| Mutex::new(()));

struct Fixture {
    ui: Rc<Tui>,
    stops: Rc<Cell<usize>>,
    output: Rc<RefCell<String>>,
}

struct ScriptedTerminal {
    input: Option<InputHandler>,
    keys: VecDeque<&'static str>,
    stops: Rc<Cell<usize>>,
    output: Rc<RefCell<String>>,
}

impl Terminal for ScriptedTerminal {
    fn start(&mut self, on_input: InputHandler, _: ResizeHandler) {
        self.input = Some(on_input);
    }
    fn stop(&mut self) {
        self.stops.set(self.stops.get() + 1);
    }
    fn drain_input(&mut self, _: u64, _: u64) {}
    fn write(&mut self, data: &str) {
        self.output.borrow_mut().push_str(data);
    }
    fn columns(&self) -> u16 {
        80
    }
    fn rows(&self) -> u16 {
        24
    }
    fn is_kitty_protocol_active(&self) -> bool {
        false
    }
    fn move_by(&mut self, _: i32) {}
    fn hide_cursor(&mut self) {}
    fn show_cursor(&mut self) {
        self.write("<cursor restored>");
    }
    fn clear_line(&mut self) {}
    fn clear_from_cursor(&mut self) {}
    fn clear_screen(&mut self) {}
    fn set_title(&mut self, _: &str) {}
    fn set_progress(&mut self, _: bool) {}
    fn poll(&mut self, _: Duration) {
        let key = self
            .keys
            .pop_front()
            .expect("picker exhausted its scripted input");
        if let Some(input) = &mut self.input {
            input(key.to_string());
        }
    }
}

fn session(path: &str) -> SessionInfo {
    SessionInfo {
        path: path.to_string(),
        id: path.to_string(),
        cwd: "/project".to_string(),
        name: None,
        parent_session_path: None,
        created: None,
        modified: 0,
        message_count: 0,
        first_message: "(no messages)".to_string(),
        all_messages_text: String::new(),
    }
}

fn loader(path: &str, calls: &Rc<Cell<usize>>) -> SessionsLoader {
    let path = path.to_string();
    let calls = Rc::clone(calls);
    Rc::new(move |progress| {
        calls.set(calls.get() + 1);
        let sessions = vec![session(&path)];
        Box::pin(async move {
            progress(1, 1);
            Ok(sessions)
        })
    })
}

fn fixture(keys: &[&'static str]) -> Fixture {
    crate::modes::interactive::theme::theme::init_theme(Some("dark"), false);
    pi_tui::keybindings::set_keybindings(pi_tui::keybindings::KeybindingsManager::new(
        crate::core::keybindings::keybindings(),
    ));
    let stops = Rc::new(Cell::new(0));
    let output = Rc::new(RefCell::new(String::new()));
    let ui = Tui::new(TuiConfig {
        terminal: Some(Box::new(ScriptedTerminal {
            input: None,
            keys: keys.iter().copied().collect(),
            stops: Rc::clone(&stops),
            output: Rc::clone(&output),
        })),
        renderer: Some(Box::new(TuiMainScreen::new(TuiMainScreenConfig::default()))),
        ..TuiConfig::default()
    });
    Fixture { ui, stops, output }
}

fn settings() -> SettingsManager<crate::settings_manager::InMemorySettingsStorage> {
    let mut settings = Settings::new();
    settings.insert("theme".to_string(), serde_json::json!("dark"));
    SettingsManager::in_memory(&settings, SettingsManagerCreateOptions::default())
}

async fn run(
    keys: &[&'static str],
    current: SessionsLoader,
    all: SessionsLoader,
) -> (PickerOutcome, usize, String) {
    let fixture = fixture(keys);
    let outcome = select_session_on(&fixture.ui, current, all, &settings()).await;
    let output = fixture.output.borrow().clone();
    (outcome, fixture.stops.get(), output)
}

#[tokio::test]
async fn selects_current_without_loading_all_and_restores_terminal() {
    let _lock = LOCK.lock().await;
    let current = Rc::new(Cell::new(0));
    let all = Rc::new(Cell::new(0));
    let (result, stops, output) =
        run(&["\r"], loader("/current", &current), loader("/all", &all)).await;
    assert_eq!(result, PickerOutcome::Selected("/current".to_string()));
    assert_eq!(current.get(), 1);
    assert_eq!(all.get(), 0);
    assert_eq!(stops, 1);
    assert!(output.contains("<cursor restored>"));
    assert!(!output.contains("rename"));
}

#[tokio::test]
async fn all_scope_loads_lazily_and_is_cached_across_toggles() {
    let _lock = LOCK.lock().await;
    let current = Rc::new(Cell::new(0));
    let all = Rc::new(Cell::new(0));
    let (result, stops, _) = run(
        &["\t", "\t", "\t", "\r"],
        loader("/current", &current),
        loader("/all", &all),
    )
    .await;
    assert_eq!(result, PickerOutcome::Selected("/all".to_string()));
    assert_eq!(current.get(), 1);
    assert_eq!(all.get(), 1);
    assert_eq!(stops, 1);
}

#[tokio::test]
async fn escape_cancels_even_while_discovery_is_pending() {
    let _lock = LOCK.lock().await;
    let pending: SessionsLoader = Rc::new(|_| Box::pin(std::future::pending()));
    let (result, stops, _) = run(&["\x1b"], pending.clone(), pending).await;
    assert_eq!(result, PickerOutcome::Cancelled);
    assert_eq!(stops, 1);
}

#[tokio::test]
async fn returning_to_current_does_not_wait_for_pending_all_discovery() {
    let _lock = LOCK.lock().await;
    let current = Rc::new(Cell::new(0));
    let pending: SessionsLoader = Rc::new(|_| Box::pin(std::future::pending()));
    let (result, stops, _) = run(&["\t", "\t", "\r"], loader("/current", &current), pending).await;
    assert_eq!(result, PickerOutcome::Selected("/current".to_string()));
    assert_eq!(current.get(), 1);
    assert_eq!(stops, 1);
}

#[tokio::test]
async fn returning_to_pending_current_discovery_keeps_loading_visible() {
    let _lock = LOCK.lock().await;
    let fixture = fixture(&[]);
    let picker = Picker::new(&fixture.ui);
    let pending: SessionsLoader = Rc::new(|_| Box::pin(std::future::pending()));
    let _load = load_scope(&picker.selector, &pending, SessionScope::Current);
    let list = picker.selector.get_session_list();
    list.handle_input("\t");
    picker.selector.set_all_sessions(vec![session("/all")]);
    list.handle_input("\t");
    assert_eq!(picker.selector.scope(), SessionScope::Current);
    assert!(picker.selector.render(120).join("\n").contains("Loading"));
    picker
        .selector
        .set_current_sessions(vec![session("/current")]);
    assert!(!picker.selector.render(120).join("\n").contains("Loading"));
}

#[tokio::test]
async fn deleting_a_session_reloads_only_the_visible_scope() {
    let _lock = LOCK.lock().await;
    for all_scope in [false, true] {
        let dir = tempfile::tempdir().expect("session directory");
        let path = dir.path().join("session.jsonl");
        std::fs::write(&path, "").expect("session fixture");
        let calls = Rc::new(Cell::new(0));
        let discovery: SessionsLoader = Rc::new({
            let calls = Rc::clone(&calls);
            let path = path.clone();
            move |progress| {
                calls.set(calls.get() + 1);
                let sessions = if path.exists() {
                    vec![session(&path.to_string_lossy())]
                } else {
                    Vec::new()
                };
                Box::pin(async move {
                    progress(1, 1);
                    Ok(sessions)
                })
            }
        });
        let unused_calls = Rc::new(Cell::new(0));
        let (current, all, keys) = if all_scope {
            (
                loader("/current", &unused_calls),
                discovery,
                vec!["\t", "\x04", "\r", "\x1b"],
            )
        } else {
            (
                discovery,
                loader("/all", &unused_calls),
                vec!["\x04", "\r", "\x1b"],
            )
        };
        let (result, stops, _) = run(&keys, current, all).await;
        assert_eq!(result, PickerOutcome::Cancelled);
        assert!(!path.exists());
        assert_eq!(calls.get(), 2);
        assert_eq!(unused_calls.get(), usize::from(all_scope));
        assert_eq!(stops, 1);
    }
}

#[tokio::test]
async fn picker_diagnostics_report_the_visible_scope() {
    let _lock = LOCK.lock().await;
    let fixture = fixture(&[]);
    let picker = Picker::new(&fixture.ui);
    assert!(format!("{:?}", picker.selector).contains("scope: Cell { value: Current }"));
    let list = picker.selector.get_session_list();
    let diagnostic = format!("{list:?}");
    assert!(diagnostic.contains("all_sessions: 0"));
    assert!(diagnostic.contains("sort_mode: Cell { value: Threaded }"));
    list.handle_input("\t");
    assert!(format!("{:?}", picker.selector).contains("scope: Cell { value: All }"));
}

#[tokio::test]
async fn loader_errors_leave_picker_available_for_cancel() {
    let _lock = LOCK.lock().await;
    let failed: SessionsLoader =
        Rc::new(|_| Box::pin(async { Err("discovery failed".to_string()) }));
    let (result, stops, output) = run(&["", "\t", "", "\x1b"], failed.clone(), failed).await;
    assert_eq!(result, PickerOutcome::Cancelled);
    assert_eq!(stops, 1);
    assert!(output.contains("Failed to load sessions"));
}

#[tokio::test]
async fn dropping_a_pending_picker_restores_the_terminal() {
    let _lock = LOCK.lock().await;
    let fixture = fixture(&[]);
    let pending: SessionsLoader = Rc::new(|_| Box::pin(std::future::pending()));
    let settings = settings();
    let mut picker = Box::pin(select_session_on(
        &fixture.ui,
        pending.clone(),
        pending,
        &settings,
    ));
    assert!(futures_util::poll!(picker.as_mut()).is_pending());
    assert!(!fixture.ui.is_stopped());
    drop(picker);
    assert!(fixture.ui.is_stopped());
    assert_eq!(fixture.stops.get(), 1);
    assert!(fixture.output.borrow().contains("<cursor restored>"));
}

#[tokio::test]
async fn selection_and_cancel_settle_once_but_exit_is_unconditional() {
    let _lock = LOCK.lock().await;
    for first in [
        PickerOutcome::Cancelled,
        PickerOutcome::Exit,
        PickerOutcome::Selected("/chosen".to_string()),
    ] {
        let fixture = fixture(&[]);
        let picker = Picker::new(&fixture.ui);
        let list = picker.selector.get_session_list();
        let terminal = StartupTerminalGuard(&fixture.ui);
        fixture.ui.start();
        let expected = first.clone();
        match first {
            PickerOutcome::Selected(path) => {
                list.on_select.borrow().as_ref().expect("select")(&path);
            }
            PickerOutcome::Cancelled => list.on_cancel.borrow().as_ref().expect("cancel")(),
            PickerOutcome::Exit => list.on_exit.borrow().as_ref().expect("exit")(),
        }
        list.on_select.borrow().as_ref().expect("select")("/later");
        assert_eq!(picker.result.borrow().as_ref(), Some(&expected));
        list.on_exit.borrow().as_ref().expect("exit")();
        assert_eq!(picker.result.borrow().as_ref(), Some(&PickerOutcome::Exit));
        drop(terminal);
        assert!(fixture.ui.is_stopped());
        assert_eq!(fixture.stops.get(), 1);
    }
}
