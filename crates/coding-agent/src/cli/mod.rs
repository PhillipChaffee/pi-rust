//! CLI command surfaces, upstream's `src/cli/` modules.

pub mod args;
pub mod auth_check;
pub mod auth_command;
pub mod config_selector;
pub mod credential_print;
pub mod entry;
pub mod file_processor;
pub mod initial_message;
pub mod list_models;
/// Startup project-trust prompts.
pub mod project_trust;
/// Startup session selection for `--resume`.
pub mod session_picker;
pub mod startup_ui;
