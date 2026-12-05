#![expect(
    clippy::expect_used,
    reason = "scripted terminal tests panic on exhaustion"
)]

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pi_tui::terminal::{InputHandler, ResizeHandler, Terminal};

use super::*;
use crate::package_manager::{
    PathMetadata, ResolvedPaths, ResolvedResource, ResourceOrigin, SourceScope,
};
use crate::settings_manager::{Settings, SettingsManager, SettingsManagerCreateOptions};

struct ScriptedTerminal {
    input: Option<InputHandler>,
    keys: VecDeque<&'static str>,
    stops: Rc<Cell<usize>>,
    writes: Rc<RefCell<String>>,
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
        self.writes.borrow_mut().push_str(data);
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
    fn show_cursor(&mut self) {}
    fn clear_line(&mut self) {}
    fn clear_from_cursor(&mut self) {}
    fn clear_screen(&mut self) {}
    fn set_title(&mut self, _: &str) {}
    fn set_progress(&mut self, _: bool) {}
    fn poll(&mut self, _: Duration) {
        let key = self
            .keys
            .pop_front()
            .expect("config selector exhausted scripted input");
        if let Some(input) = &mut self.input {
            input(key.to_owned());
        }
    }
}

fn empty_paths(skill_path: &str) -> ScopedResolvedPaths {
    let paths = ResolvedPaths {
        extensions: Vec::new(),
        skills: vec![ResolvedResource {
            path: skill_path.to_owned(),
            enabled: true,
            metadata: PathMetadata {
                source: "auto".to_owned(),
                scope: SourceScope::User,
                origin: ResourceOrigin::TopLevel,
                base_dir: None,
            },
        }],
        prompts: Vec::new(),
        themes: Vec::new(),
    };
    ScopedResolvedPaths {
        global: paths.clone(),
        project: paths,
    }
}

#[test]
fn select_config_with_terminal_toggles_renders_and_closes_on_escape_and_ctrl_c() {
    let temp = tempfile::tempdir().expect("tempdir");
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&agent_dir).expect("agent dir");
    std::fs::create_dir_all(&project_dir).expect("project dir");
    let skill_path = agent_dir.join("skills").join("demo.md");

    for keys in [vec![" ", "\x1b"], vec!["\x03"]] {
        let settings = Arc::new(Mutex::new(SettingsManager::in_memory(
            &Settings::new(),
            SettingsManagerCreateOptions::default(),
        )));
        let options = ConfigSelectorOptions {
            resolved_paths: empty_paths(&skill_path.display().to_string()),
            settings_manager: settings,
            cwd: project_dir.display().to_string(),
            agent_dir: agent_dir.display().to_string(),
            write_scope: ConfigWriteScope::Global,
            project_mode_available: true,
        };
        let debug = format!("{options:?}");
        assert!(debug.contains("ConfigSelectorOptions"));
        assert!(debug.contains("project_mode_available: true"));

        let stops = Rc::new(Cell::new(0));
        let writes = Rc::new(RefCell::new(String::new()));
        let terminal = Box::new(ScriptedTerminal {
            input: None,
            keys: keys.into_iter().collect(),
            stops: Rc::clone(&stops),
            writes: Rc::clone(&writes),
        });
        select_config_with_terminal(options, terminal);
        assert_eq!(stops.get(), 1);
        assert!(!writes.borrow().is_empty());
    }
}
