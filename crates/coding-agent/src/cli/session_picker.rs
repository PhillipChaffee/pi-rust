use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use futures_util::future::LocalBoxFuture;
use pi_tui::tui::{Component, Tui};

use super::startup_ui::{StartupTerminalGuard, create_startup_tui, start_startup_tui};
use crate::modes::interactive::components::session_selector::{
    SessionScope, SessionSelectorComponent, SessionSelectorOptions,
};
use crate::session_manager::SessionInfo;
use crate::settings_manager::{SettingsManager, SettingsStorage};

/// Discovery reports `(loaded, total)` from its actual backend.
pub type SessionProgress = Rc<dyn Fn(u64, u64)>;

/// A repeatable current-folder or all-folders discovery operation.
pub type SessionsLoader =
    Rc<dyn Fn(SessionProgress) -> LocalBoxFuture<'static, Result<Vec<SessionInfo>, String>>>;

/// The startup session-picker settlement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickerOutcome {
    /// A session file path was selected.
    Selected(String),
    /// The user cancelled selection (Esc).
    Cancelled,
    /// The user asked to exit the picker immediately (Ctrl+C / Ctrl+D).
    Exit,
}

/// Show the startup session picker and return its [`PickerOutcome`] without
/// exiting the process, allowing the CLI entry to run cleanup guards cleanly.
pub async fn select_session_outcome<S: SettingsStorage>(
    current_sessions_loader: SessionsLoader,
    all_sessions_loader: SessionsLoader,
    settings_manager: &SettingsManager<S>,
) -> PickerOutcome {
    let ui = create_startup_tui(settings_manager).await;
    select_session_on(
        &ui,
        current_sessions_loader,
        all_sessions_loader,
        settings_manager,
    )
    .await
}

/// Return the chosen path, or `None` when dismissed.
pub async fn select_session<S: SettingsStorage>(
    current_sessions_loader: SessionsLoader,
    all_sessions_loader: SessionsLoader,
    settings_manager: &SettingsManager<S>,
) -> Option<String> {
    match select_session_outcome(
        current_sessions_loader,
        all_sessions_loader,
        settings_manager,
    )
    .await
    {
        PickerOutcome::Selected(path) => Some(path),
        PickerOutcome::Cancelled => None,
        PickerOutcome::Exit => std::process::exit(0),
    }
}

fn settle(result: &RefCell<Option<PickerOutcome>>, outcome: PickerOutcome) {
    let mut result = result.borrow_mut();
    if matches!(outcome, PickerOutcome::Exit) || result.is_none() {
        *result = Some(outcome);
    }
}

async fn select_session_on<S: SettingsStorage>(
    ui: &Rc<Tui>,
    current_loader: SessionsLoader,
    all_loader: SessionsLoader,
    settings: &SettingsManager<S>,
) -> PickerOutcome {
    let Picker {
        selector,
        result,
        load_all,
        refresh,
    } = Picker::new(ui);
    let _terminal = StartupTerminalGuard(ui);
    start_startup_tui(ui, settings);

    let mut current = Some(load_scope(
        &selector,
        &current_loader,
        SessionScope::Current,
    ));
    let mut all = None;
    loop {
        if let Some(value) = result.borrow_mut().take() {
            return value;
        }
        if load_all.replace(false) {
            all = Some(load_scope(&selector, &all_loader, SessionScope::All));
        }
        if refresh.replace(false) {
            match selector.scope() {
                SessionScope::Current => {
                    current = Some(load_scope(
                        &selector,
                        &current_loader,
                        SessionScope::Current,
                    ));
                }
                SessionScope::All => {
                    all = Some(load_scope(&selector, &all_loader, SessionScope::All));
                }
            }
        }
        tokio::select! {
            () = poll_load(&mut current) => current = None,
            () = poll_load(&mut all) => all = None,
            () = tokio::time::sleep(Duration::from_millis(16)) => ui.poll(Duration::ZERO),
        }
    }
}

struct Picker {
    selector: Rc<SessionSelectorComponent>,
    result: Rc<RefCell<Option<PickerOutcome>>>,
    load_all: Rc<Cell<bool>>,
    refresh: Rc<Cell<bool>>,
}

impl Picker {
    fn new(ui: &Rc<Tui>) -> Self {
        let result = Rc::new(RefCell::new(None));
        let load_all = Rc::new(Cell::new(false));
        let refresh = Rc::new(Cell::new(false));
        let selector = SessionSelectorComponent::new(SessionSelectorOptions {
            current_sessions: Vec::new(),
            current_session_path: None,
            on_select: Rc::new({
                let result = Rc::clone(&result);
                move |path| {
                    settle(&result, PickerOutcome::Selected(path.to_string()));
                }
            }),
            on_cancel: Rc::new({
                let result = Rc::clone(&result);
                move || {
                    settle(&result, PickerOutcome::Cancelled);
                }
            }),
            on_request_all_sessions: Rc::new({
                let load_all = Rc::clone(&load_all);
                move || load_all.set(true)
            }),
            on_refresh_sessions: Rc::new({
                let refresh = Rc::clone(&refresh);
                move || refresh.set(true)
            }),
            request_render: Rc::new({
                let ui = Rc::downgrade(ui);
                move || {
                    if let Some(ui) = ui.upgrade() {
                        ui.request_render(false);
                    }
                }
            }),
            rename_session: None,
            show_rename_hint: Some(false),
        });
        *selector.get_session_list().on_exit.borrow_mut() = Some(Rc::new({
            let result = Rc::clone(&result);
            move || settle(&result, PickerOutcome::Exit)
        }));
        let child: Rc<dyn Component> = selector.clone();
        ui.add_child(child);
        let focus: Rc<dyn Component> = selector.get_session_list();
        ui.set_focus(Some(focus));
        Self {
            selector,
            result,
            load_all,
            refresh,
        }
    }
}

async fn poll_load(load: &mut Option<LocalBoxFuture<'static, ()>>) {
    match load {
        Some(load) => load.await,
        None => std::future::pending().await,
    }
}

fn load_scope(
    selector: &Rc<SessionSelectorComponent>,
    loader: &SessionsLoader,
    scope: SessionScope,
) -> LocalBoxFuture<'static, ()> {
    selector.begin_load(scope);
    let weak = Rc::downgrade(selector);
    let progress: SessionProgress = Rc::new(move |loaded, total| {
        if let Some(selector) = weak.upgrade()
            && selector.scope() == scope
        {
            selector.set_progress(loaded, total);
        }
    });
    let load = loader(progress);
    let selector = Rc::clone(selector);
    Box::pin(async move {
        match load.await {
            Ok(sessions) => match scope {
                SessionScope::Current => selector.set_current_sessions(sessions),
                SessionScope::All => selector.set_all_sessions(sessions),
            },
            Err(message) => selector.set_load_error(scope, &message),
        }
    })
}

#[cfg(test)]
mod tests;
