//! Real-binary CLI entry acceptance tests: stdout cleanliness (port of
//! `packages/coding-agent/test/stdout-cleanliness.test.ts` over a supported
//! git package + fake git chatter), migration routing, dispatch/exit
//! precedence, validation gates, and end-to-end loopback provider execution.

#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "subprocess acceptance tests assert exact CLI contracts and fail fast on fixture errors"
)]

mod common;

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};

use pi_coding_agent::config::{ENV_AGENT_DIR, ENV_SESSION_DIR, VERSION};
use pi_coding_agent::session_manager::{NewSessionOptions, SessionManager};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const PI_BIN: &str = env!("CARGO_BIN_EXE_pi");

/// Provider and pi-specific env variables stripped from subprocess fixtures so
/// ambient runner credentials never leak into hermetic tests while keeping
/// `LLVM_PROFILE_FILE` and standard OS variables intact for CI coverage.
const STRIPPED_ENV_VARS: &[&str] = &[
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_OAUTH_TOKEN",
    "ANT_LING_API_KEY",
    "OPENAI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "NVIDIA_API_KEY",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "CEREBRAS_API_KEY",
    "XAI_API_KEY",
    "FIREWORKS_API_KEY",
    "TOGETHER_API_KEY",
    "BASETEN_API_KEY",
    "OPENROUTER_API_KEY",
    "AI_GATEWAY_API_KEY",
    "ZAI_API_KEY",
    "ZAI_CODING_CN_API_KEY",
    "MISTRAL_API_KEY",
    "MINIMAX_API_KEY",
    "MOONSHOT_API_KEY",
    "OPENCODE_API_KEY",
    "KIMI_API_KEY",
    "CLOUDFLARE_API_KEY",
    "QWEN_TOKEN_PLAN_API_KEY",
    "QWEN_TOKEN_PLAN_CN_API_KEY",
    "XIAOMI_API_KEY",
    "XIAOMI_TOKEN_PLAN_CN_API_KEY",
    "XIAOMI_TOKEN_PLAN_AMS_API_KEY",
    "XIAOMI_TOKEN_PLAN_SGP_API_KEY",
    "AWS_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_BEARER_TOKEN_BEDROCK",
    "PI_OFFLINE",
    "PI_SKIP_VERSION_CHECK",
    "PI_STARTUP_BENCHMARK",
    "PI_TIMING",
    ENV_SESSION_DIR,
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
];

struct CliOutput {
    code: i32,
    stdout: String,
    stderr: String,
}

fn pi_command(cwd: &Path, agent_dir: &Path) -> Command {
    let mut cmd = Command::new(PI_BIN);
    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for var in STRIPPED_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.env(ENV_AGENT_DIR, agent_dir);
    cmd
}

fn run_pi(cwd: &Path, agent_dir: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> CliOutput {
    let mut cmd = pi_command(cwd, agent_dir);
    cmd.args(args);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn pi binary");
    CliOutput {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn run_pi_with_stdin(
    cwd: &Path,
    agent_dir: &Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
    stdin_data: &str,
) -> CliOutput {
    let mut cmd = pi_command(cwd, agent_dir);
    cmd.args(args).stdin(Stdio::piped());
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn pi binary");
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(stdin_data.as_bytes())
            .expect("write piped stdin");
    }
    let out = child.wait_with_output().expect("wait pi binary");
    CliOutput {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

#[cfg(unix)]
fn install_fake_git(bin_dir: &Path) {
    use std::os::unix::fs::PermissionsExt;

    std::fs::create_dir_all(bin_dir).expect("bin dir");
    let git_path = bin_dir.join("git");
    let script = r#"#!/bin/sh
echo "fake git chatter: cloning package"
echo "fake git chatter: done"
if [ "$1" = "clone" ] && [ -n "$3" ]; then
  mkdir -p "$3"
fi
exit 0
"#;
    std::fs::write(&git_path, script).expect("write fake git");
    std::fs::set_permissions(&git_path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod fake git");
}

#[cfg(unix)]
#[test]
fn stdout_cleanliness_routes_plain_help_to_stdout_and_json_help_plus_git_chatter_to_stderr() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    let fake_bin = temp.path().join("fake-bin");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(project_dir.join(".pi")).unwrap();
    install_fake_git(&fake_bin);

    std::fs::write(
        project_dir.join(".pi/settings.json"),
        serde_json::to_string_pretty(&json!({
            "packages": ["git:https://example.invalid/acme/fake-pkg.git"]
        }))
        .unwrap(),
    )
    .unwrap();

    let path_env = format!(
        "{}:{}",
        fake_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    let plain = run_pi(
        &project_dir,
        &agent_dir,
        &["--help"],
        &[("PATH", &path_env)],
    );
    assert_eq!(plain.code, 0, "stderr: {}", plain.stderr);
    assert!(plain.stdout.contains("Usage:"), "stdout: {}", plain.stdout);
    assert!(!plain.stderr.contains("Usage:"), "stderr: {}", plain.stderr);
    assert!(
        !plain.stderr.contains("fake git chatter"),
        "untrusted project must not run git clone: {}",
        plain.stderr
    );

    let json_help = run_pi(
        &project_dir,
        &agent_dir,
        &["--mode", "json", "--help", "--approve"],
        &[("PATH", &path_env)],
    );
    assert_eq!(json_help.code, 0, "stderr: {}", json_help.stderr);
    assert_eq!(
        json_help.stdout, "",
        "JSON mode stdout must remain completely empty"
    );
    assert!(
        json_help
            .stderr
            .contains("fake git chatter: cloning package"),
        "stderr: {}",
        json_help.stderr
    );
    assert!(
        json_help.stderr.contains("fake git chatter: done"),
        "stderr: {}",
        json_help.stderr
    );
    assert!(
        json_help.stderr.contains("Usage:"),
        "stderr: {}",
        json_help.stderr
    );
}

#[test]
fn migrations_route_to_stderr_under_stdout_reservation_and_migrate_keybindings() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(agent_dir.join("commands")).unwrap();
    std::fs::write(agent_dir.join("commands/hello.md"), "# hello\n").unwrap();
    std::fs::write(
        agent_dir.join("keybindings.json"),
        r#"{"interrupt": "escape"}"#,
    )
    .unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();

    let out = run_pi(&project_dir, &agent_dir, &["--mode", "json", "--help"], &[]);
    assert_eq!(out.code, 0, "stderr: {}", out.stderr);
    assert_eq!(out.stdout, "", "JSON mode stdout must stay clean");
    assert!(
        out.stderr.contains("Migrated Global commands/ → prompts/"),
        "stderr: {}",
        out.stderr
    );
    assert!(out.stderr.contains("Usage:"), "stderr: {}", out.stderr);
    assert!(agent_dir.join("prompts/hello.md").exists());

    let migrated_kb: Value =
        serde_json::from_str(&std::fs::read_to_string(agent_dir.join("keybindings.json")).unwrap())
            .unwrap();
    assert_eq!(migrated_kb["app.interrupt"], "escape");
    assert!(migrated_kb.get("interrupt").is_none());
}

#[test]
fn dispatch_precedence_auth_package_config_version_and_export() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();

    let version = run_pi(&project_dir, &agent_dir, &["--version"], &[]);
    assert_eq!(version.code, 0);
    assert_eq!(version.stdout.trim(), VERSION);

    let auth_help = run_pi(&project_dir, &agent_dir, &["auth", "--help"], &[]);
    assert_eq!(auth_help.code, 0);
    assert!(auth_help.stdout.contains("pi auth check"));

    let auth_unknown = run_pi(&project_dir, &agent_dir, &["auth", "bogus"], &[]);
    assert_eq!(auth_unknown.code, 1);
    assert!(auth_unknown.stderr.contains("Unknown auth command"));

    let auth_check_missing = run_pi(
        &project_dir,
        &agent_dir,
        &["auth", "check", "--provider", "nonexistent-prov", "--json"],
        &[],
    );
    assert_eq!(auth_check_missing.code, 1);
    let parsed: Value = serde_json::from_str(auth_check_missing.stdout.trim()).unwrap();
    assert_eq!(parsed["status"], "not_ready");
    assert_eq!(parsed["provider"], "nonexistent-prov");
    assert_eq!(parsed["reason"], "provider_not_found");

    let auth_check_ready = run_pi(
        &project_dir,
        &agent_dir,
        &[
            "auth",
            "check",
            "--provider",
            "openai",
            "--json",
            "--credentials",
        ],
        &[("OPENAI_API_KEY", "sk-entry-check")],
    );
    assert_eq!(
        auth_check_ready.code, 0,
        "stderr: {}",
        auth_check_ready.stderr
    );
    let parsed: Value = serde_json::from_str(auth_check_ready.stdout.trim()).unwrap();
    assert_eq!(parsed["status"], "ready");
    assert_eq!(parsed["provider"], "openai");
    assert_eq!(parsed["authType"], "api_key");
    assert_eq!(parsed["credentials"], "sk-entry-check");

    let print_key = run_pi(
        &project_dir,
        &agent_dir,
        &["auth", "print-api-key", "--provider", "openai"],
        &[("OPENAI_API_KEY", "sk-printed")],
    );
    assert_eq!(print_key.code, 0, "stderr: {}", print_key.stderr);
    assert_eq!(print_key.stdout.trim(), "sk-printed");

    let cfg_help = run_pi(&project_dir, &agent_dir, &["config", "--help"], &[]);
    assert_eq!(cfg_help.code, 0);
    assert!(cfg_help.stdout.contains("pi config [-l]"));
    assert!(cfg_help.stderr.is_empty());

    let list_cmd = run_pi(&project_dir, &agent_dir, &["list"], &[]);
    assert_eq!(list_cmd.code, 0);
    assert!(list_cmd.stdout.contains("No packages installed."));

    let session_dir = temp.path().join("sessions");
    let session_file = seed_session(&project_dir, &session_dir, "export-sess-1", "Export Demo");
    let html_out = temp.path().join("exported.html");
    let exported = run_pi(
        &project_dir,
        &agent_dir,
        &["--export", &session_file, &html_out.display().to_string()],
        &[],
    );
    assert_eq!(exported.code, 0, "stderr: {}", exported.stderr);
    assert!(exported.stdout.contains("Exported to:"));
    assert!(html_out.exists());

    let export_missing = run_pi(&project_dir, &agent_dir, &["--export", "nope.jsonl"], &[]);
    assert_eq!(export_missing.code, 1);
    assert!(export_missing.stderr.contains("Error:"));
}

fn flush_assistant_message() -> pi_agent_core::types::AgentMessage {
    pi_agent_core::types::AgentMessage::Standard(pi_ai::types::Message::Assistant(
        pi_ai::types::AssistantMessage {
            content: vec![pi_ai::types::AssistantBlock::Text(
                pi_ai::types::TextContent {
                    text: "seeded".to_owned(),
                    text_signature: None,
                },
            )],
            api: pi_ai::types::Api::from("openai-completions"),
            provider: pi_ai::types::ProviderId::from("openai"),
            model: "test-model".to_owned(),
            response_model: None,
            response_id: None,
            provider_thinking_level: None,
            diagnostics: None,
            usage: pi_ai::types::Usage::default(),
            stop_reason: pi_ai::types::StopReason::Stop,
            deferred: None,
            error_message: None,
            raw_stop_reason: None,
            end_turn: None,
            timestamp: 1,
        },
    ))
}

fn seed_session(project_dir: &Path, session_dir: &Path, id: &str, name: &str) -> String {
    std::fs::create_dir_all(session_dir).unwrap();
    let mut sm = SessionManager::create(
        &project_dir.display().to_string(),
        Some(&session_dir.display().to_string()),
        Some(NewSessionOptions {
            id: Some(id.to_owned()),
            parent_session: None,
        }),
    )
    .unwrap();
    sm.append_session_info(name).unwrap();
    sm.append_message(flush_assistant_message()).unwrap();
    sm.session_file().unwrap().to_owned()
}

#[test]
fn validation_gates_reject_bad_flags_conflicts_missing_cwd_and_missing_models() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();

    let parse_err = run_pi(&project_dir, &agent_dir, &["-z"], &[]);
    assert_eq!(parse_err.code, 1);
    assert!(parse_err.stderr.contains("Unknown option"));

    let rpc_file = run_pi(&project_dir, &agent_dir, &["--mode", "rpc", "@a.txt"], &[]);
    assert_eq!(rpc_file.code, 1);
    assert!(
        rpc_file
            .stderr
            .contains("@file arguments are not supported in RPC mode")
    );

    let fork_conflict = run_pi(
        &project_dir,
        &agent_dir,
        &["--fork", "existing-fork-id", "--continue"],
        &[],
    );
    assert_eq!(fork_conflict.code, 1);
    assert!(fork_conflict.stderr.contains("--fork cannot be combined"));

    let id_conflict = run_pi(
        &project_dir,
        &agent_dir,
        &["--session-id", "abc", "--continue"],
        &[],
    );
    assert_eq!(id_conflict.code, 1);
    assert!(
        id_conflict
            .stderr
            .contains("--session-id cannot be combined")
    );

    let bad_name = run_pi(
        &project_dir,
        &agent_dir,
        &["--no-session", "--name", "   ", "--help"],
        &[],
    );
    assert_eq!(bad_name.code, 1);
    assert!(
        bad_name
            .stderr
            .contains("--name requires a non-empty value")
    );
}

#[test]
fn missing_session_cwd_and_fork_collision_fail_in_non_interactive_mode() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    let session_dir = temp.path().join("sessions");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();
    seed_session(&project_dir, &session_dir, "existing-fork-id", "Existing");

    let fork_collision = run_pi(
        &project_dir,
        &agent_dir,
        &[
            "--session-dir",
            &session_dir.display().to_string(),
            "--fork",
            "existing-fork-id",
            "--session-id",
            "existing-fork-id",
        ],
        &[],
    );
    assert_eq!(fork_collision.code, 1);
    assert!(
        fork_collision
            .stderr
            .contains("Session already exists with id 'existing-fork-id'")
    );

    let stale_session = temp.path().join("stale-cwd.jsonl");
    std::fs::write(
        &stale_session,
        r#"{"type":"session","version":3,"id":"stale-1","timestamp":"2026-01-01T00:00:00Z","cwd":"/nonexistent/pi-rust-missing-cwd-185"}"#,
    )
    .unwrap();
    let missing_cwd = run_pi(
        &project_dir,
        &agent_dir,
        &[
            "--session",
            &stale_session.display().to_string(),
            "-p",
            "hi",
        ],
        &[],
    );
    assert_eq!(missing_cwd.code, 1);
    assert!(
        missing_cwd
            .stderr
            .contains("Stored session working directory does not exist"),
        "stderr: {}",
        missing_cwd.stderr
    );
}

#[test]
fn diagnostics_ordered_flags_attachments_metadata_and_benchmark_guards() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();

    let ordered_flags = run_pi(
        &project_dir,
        &agent_dir,
        &["--no-session", "-p", "--zeta", "--alpha", "hi"],
        &[],
    );
    assert_eq!(ordered_flags.code, 1);
    assert!(
        ordered_flags
            .stderr
            .contains("Unknown options: --zeta, --alpha"),
        "stderr: {}",
        ordered_flags.stderr
    );

    let api_key_no_model = run_pi(
        &project_dir,
        &agent_dir,
        &["--no-session", "--api-key", "sk-x", "-p", "hi"],
        &[],
    );
    assert_eq!(api_key_no_model.code, 1);
    assert!(
        api_key_no_model
            .stderr
            .contains("--api-key requires a model")
    );

    let missing_file = run_pi(
        &project_dir,
        &agent_dir,
        &["--no-session", "-p", "@missing-attachment.txt"],
        &[],
    );
    assert_eq!(missing_file.code, 1);
    assert!(missing_file.stderr.contains("File not found"));

    let no_models = run_pi(&project_dir, &agent_dir, &["--no-session", "-p", "hi"], &[]);
    assert_eq!(no_models.code, 1);
    assert!(
        no_models.stderr.contains("No models available"),
        "stderr: {}",
        no_models.stderr
    );

    let list_models = run_pi_with_stdin(
        &project_dir,
        &agent_dir,
        &["--list-models"],
        &[],
        "ignored piped stdin",
    );
    assert_eq!(list_models.code, 0, "stderr: {}", list_models.stderr);
    assert!(list_models.stdout.contains("No models available"));

    let bench_err = run_pi(
        &project_dir,
        &agent_dir,
        &["--no-session", "-p", "hi"],
        &[
            ("OPENAI_API_KEY", "sk-bench"),
            ("PI_STARTUP_BENCHMARK", "1"),
        ],
    );
    assert_eq!(bench_err.code, 1);
    assert!(
        bench_err
            .stderr
            .contains("PI_STARTUP_BENCHMARK only supports interactive mode"),
        "stderr: {}",
        bench_err.stderr
    );
}

async fn spawn_loopback_openai_server(
    reply_text: &'static str,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&requests);

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let recorded = Arc::clone(&recorded);
            tokio::spawn(async move {
                let mut raw = Vec::new();
                let mut buf = [0_u8; 4096];
                let mut header_end = None;
                let mut content_length = 0_usize;
                loop {
                    let Ok(n) = socket.read(&mut buf).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if header_end.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let headers = String::from_utf8_lossy(&raw[..pos]);
                        for line in headers.lines() {
                            if let Some((name, value)) = line.split_once(':')
                                && name.eq_ignore_ascii_case("content-length")
                            {
                                content_length = value.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && raw.len() >= end + content_length
                    {
                        break;
                    }
                }
                recorded
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(String::from_utf8_lossy(&raw).into_owned());

                let chunk1 = json!({
                    "id": "chatcmpl-loopback",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "loopback-1",
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": reply_text },
                        "finish_reason": null
                    }]
                });
                let chunk2 = json!({
                    "id": "chatcmpl-loopback",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "loopback-1",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                });
                let sse_body = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_body}",
                    sse_body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });

    (format!("http://{addr}/v1"), requests)
}

fn write_loopback_models_json(agent_dir: &Path, base_url: &str) {
    std::fs::write(
        agent_dir.join("models.json"),
        serde_json::to_string_pretty(&json!({
            "providers": {
                "loopback": {
                    "baseUrl": base_url,
                    "api": "openai-completions",
                    "apiKey": "default-loopback-key",
                    "models": [{
                        "id": "loopback-1",
                        "name": "Loopback 1",
                        "reasoning": false,
                        "input": ["text"],
                        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
                        "contextWindow": 32768,
                        "maxTokens": 4096
                    }]
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();
}

#[tokio::test]
async fn real_binary_print_mode_combines_stdin_attachments_and_api_key_override_offline() {
    let (base_url, recorded_requests) = spawn_loopback_openai_server("hello from loopback").await;
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();
    write_loopback_models_json(&agent_dir, &base_url);
    std::fs::write(project_dir.join("attach.txt"), "attached-body").unwrap();

    let project_a = project_dir.clone();
    let agent_a = agent_dir.clone();
    let print_out = tokio::task::spawn_blocking(move || {
        run_pi_with_stdin(
            &project_a,
            &agent_a,
            &[
                "--offline",
                "--no-session",
                "--model",
                "loopback/loopback-1",
                "-p",
                "@attach.txt",
                "user-question",
            ],
            &[],
            "piped-prefix ",
        )
    })
    .await
    .unwrap();
    assert_eq!(print_out.code, 0, "stderr: {}", print_out.stderr);
    assert_eq!(print_out.stdout.trim(), "hello from loopback");

    let override_out = tokio::task::spawn_blocking(move || {
        run_pi(
            &project_dir,
            &agent_dir,
            &[
                "--offline",
                "--no-session",
                "--model",
                "loopback/loopback-1",
                "--api-key",
                "cli-override-secret",
                "-p",
                "ping",
            ],
            &[],
        )
    })
    .await
    .unwrap();
    assert_eq!(override_out.code, 0, "stderr: {}", override_out.stderr);
    assert_eq!(override_out.stdout.trim(), "hello from loopback");

    let requests = recorded_requests
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert!(
        requests.len() >= 2,
        "expected 2 requests, got {}",
        requests.len()
    );
    assert!(
        requests[0].contains("piped-prefix")
            && requests[0].contains("attached-body")
            && requests[0].contains("user-question"),
        "combined prompt missing from request: {}",
        requests[0]
    );
    assert!(
        requests[1]
            .to_ascii_lowercase()
            .contains("authorization: bearer cli-override-secret"),
        "CLI --api-key override missing from Authorization header: {}",
        requests[1]
    );
}

#[tokio::test]
async fn real_binary_json_and_rpc_modes_run_against_loopback_provider() {
    let (base_url, _recorded) = spawn_loopback_openai_server("hello from loopback").await;
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();
    write_loopback_models_json(&agent_dir, &base_url);

    let project_c = project_dir.clone();
    let agent_c = agent_dir.clone();
    let json_out = tokio::task::spawn_blocking(move || {
        run_pi(
            &project_c,
            &agent_c,
            &[
                "--offline",
                "--no-session",
                "--model",
                "loopback/loopback-1",
                "--mode",
                "json",
                "hello",
            ],
            &[],
        )
    })
    .await
    .unwrap();
    assert_eq!(json_out.code, 0, "stderr: {}", json_out.stderr);
    let json_lines: Vec<Value> = json_out
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("every JSON mode stdout line is valid JSON"))
        .collect();
    assert!(json_lines.iter().any(|line| {
        line["type"] == "message_end"
            && line["message"]["role"] == "assistant"
            && line["message"]["content"][0]["text"] == "hello from loopback"
    }));

    let rpc_out = tokio::task::spawn_blocking(move || {
        run_pi_with_stdin(
            &project_dir,
            &agent_dir,
            &[
                "--offline",
                "--no-session",
                "--model",
                "loopback/loopback-1",
                "--mode",
                "rpc",
            ],
            &[],
            "{\"id\":\"r1\",\"type\":\"get_state\"}\n",
        )
    })
    .await
    .unwrap();
    assert_eq!(rpc_out.code, 0, "stderr: {}", rpc_out.stderr);
    let rpc_lines: Vec<Value> = rpc_out
        .stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("every RPC stdout line is valid JSON"))
        .collect();
    let state = rpc_lines
        .iter()
        .find(|line| line["id"] == "r1" && line["command"] == "get_state")
        .expect("get_state response");
    assert_eq!(state["success"], true);
    assert_eq!(state["data"]["model"]["id"], "loopback-1");
}

#[test]
fn real_binary_covers_list_models_settings_errors_benchmark_and_session_flags() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    let session_dir = temp.path().join("sessions");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();
    write_loopback_models_json(&agent_dir, "http://127.0.0.1:9/v1");
    seed_session(&project_dir, &session_dir, "reuse-1", "Reuse");

    let list_all = run_pi(&project_dir, &agent_dir, &["--list-models"], &[]);
    assert_eq!(list_all.code, 0, "stderr: {}", list_all.stderr);
    assert!(list_all.stdout.contains("loopback-1"));

    let list_search = run_pi(
        &project_dir,
        &agent_dir,
        &["--list-models", "loopback"],
        &[],
    );
    assert_eq!(list_search.code, 0, "stderr: {}", list_search.stderr);
    assert!(list_search.stdout.contains("loopback-1"));

    let bench_err = run_pi(
        &project_dir,
        &agent_dir,
        &[
            "--offline",
            "--no-session",
            "--model",
            "loopback/loopback-1",
            "-p",
            "hi",
        ],
        &[("PI_STARTUP_BENCHMARK", "1")],
    );
    assert_eq!(bench_err.code, 1);
    assert!(
        bench_err
            .stderr
            .contains("PI_STARTUP_BENCHMARK only supports interactive mode")
    );

    let broken_ext = project_dir.join("broken-ext");
    std::fs::write(&broken_ext, "#!/bin/sh\nexit 1\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&broken_ext, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let broken_ext_run = run_pi(
        &project_dir,
        &agent_dir,
        &[
            "--offline",
            "--no-session",
            "-e",
            &broken_ext.display().to_string(),
            "-p",
            "hi",
        ],
        &[],
    );
    assert_eq!(broken_ext_run.code, 1, "stderr: {}", broken_ext_run.stderr);
    assert!(
        broken_ext_run
            .stderr
            .contains("Start without extensions using"),
        "stderr: {}",
        broken_ext_run.stderr
    );

    let bad_session_dir = run_pi(
        &project_dir,
        &agent_dir,
        &["--session-dir", "file://remote-host/sessions", "--help"],
        &[],
    );
    assert_eq!(
        bad_session_dir.code, 1,
        "stderr: {}",
        bad_session_dir.stderr
    );
}

#[test]
fn real_binary_covers_proxy_timeout_session_dir_env_and_online_rpc_refresh() {
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    let session_dir = temp.path().join("sessions");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();
    write_loopback_models_json(&agent_dir, "http://127.0.0.1:9/v1");
    seed_session(&project_dir, &session_dir, "reuse-1", "Reuse");

    std::fs::write(
        agent_dir.join("settings.json"),
        json!({ "httpProxy": "http://127.0.0.1:9999" }).to_string(),
    )
    .unwrap();
    let proxy_help = run_pi(&project_dir, &agent_dir, &["--no-session", "--help"], &[]);
    assert_eq!(proxy_help.code, 0, "stderr: {}", proxy_help.stderr);

    std::fs::write(
        agent_dir.join("settings.json"),
        json!({ "httpIdleTimeoutMs": -5 }).to_string(),
    )
    .unwrap();
    let bad_timeout = run_pi(&project_dir, &agent_dir, &["--no-session", "--help"], &[]);
    assert_eq!(bad_timeout.code, 1, "stderr: {}", bad_timeout.stderr);

    std::fs::write(agent_dir.join("settings.json"), "{}").unwrap();
    let named_help = run_pi(
        &project_dir,
        &agent_dir,
        &["--name", "Valid Name", "--continue", "--help"],
        &[(ENV_SESSION_DIR, &session_dir.display().to_string())],
    );
    assert_eq!(named_help.code, 0, "stderr: {}", named_help.stderr);

    std::fs::create_dir_all(agent_dir.join("prompts")).unwrap();
    std::fs::write(
        agent_dir.join("prompts/demo.md"),
        "---\ndescription: Demo prompt\n---\nHello prompt",
    )
    .unwrap();
    std::fs::create_dir_all(agent_dir.join("skills/demo-skill")).unwrap();
    std::fs::write(
        agent_dir.join("skills/demo-skill/SKILL.md"),
        "---\nname: demo-skill\ndescription: Demo skill\n---\nBody",
    )
    .unwrap();

    let online_rpc = run_pi_with_stdin(
        &project_dir,
        &agent_dir,
        &[
            "--no-session",
            "--model",
            "loopback/loopback-1",
            "--thinking",
            "high",
            "--mode",
            "rpc",
        ],
        &[],
        "{\"id\":\"r-online\",\"type\":\"get_state\"}\n{\"id\":\"r-cmds\",\"type\":\"get_commands\"}\n",
    );
    assert_eq!(online_rpc.code, 0, "stderr: {}", online_rpc.stderr);
    assert!(online_rpc.stdout.contains("demo-skill"));
    assert!(online_rpc.stdout.contains("\"name\":\"demo\""));
}

async fn write_chunked_sse_frame(socket: &mut tokio::net::TcpStream, frame: &str) {
    let chunk = format!("{:x}\r\n{frame}\r\n", frame.len());
    let _ = socket.write_all(chunk.as_bytes()).await;
    let _ = socket.flush().await;
}

async fn spawn_streaming_openai_server(stall_after_first: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0_u8; 4096];
                let _ = socket.read(&mut buf).await;
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = socket.flush().await;

                if stall_after_first {
                    let first = json!({
                        "id": "chatcmpl-stall",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "loopback-1",
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "content": "partial" },
                            "finish_reason": null
                        }]
                    });
                    write_chunked_sse_frame(&mut socket, &format!("data: {first}\n\n")).await;
                    tokio::time::sleep(std::time::Duration::from_millis(1_200)).await;
                    let _ = socket.shutdown().await;
                    return;
                }

                for piece in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"] {
                    tokio::time::sleep(std::time::Duration::from_millis(70)).await;
                    let delta = json!({
                        "id": "chatcmpl-drip",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "loopback-1",
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "content": piece },
                            "finish_reason": null
                        }]
                    });
                    write_chunked_sse_frame(&mut socket, &format!("data: {delta}\n\n")).await;
                }
                let stop = json!({
                    "id": "chatcmpl-drip",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "loopback-1",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                });
                write_chunked_sse_frame(&mut socket, &format!("data: {stop}\n\ndata: [DONE]\n\n"))
                    .await;
                let _ = socket.write_all(b"0\r\n\r\n").await;
                let _ = socket.shutdown().await;
            });
        }
    });

    format!("http://{addr}/v1")
}

async fn run_loopback_prompt(project_dir: &Path, agent_dir: &Path, prompt: &str) -> CliOutput {
    let project_owned = project_dir.to_path_buf();
    let agent_owned = agent_dir.to_path_buf();
    let prompt_owned = prompt.to_owned();
    tokio::task::spawn_blocking(move || {
        run_pi(
            &project_owned,
            &agent_owned,
            &[
                "--offline",
                "--no-session",
                "--model",
                "loopback/loopback-1",
                "-p",
                &prompt_owned,
            ],
            &[],
        )
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn real_binary_http_idle_timeout_allows_continuous_sse_drip_and_rejects_mid_stream_stall() {
    let drip_url = spawn_streaming_openai_server(false).await;
    let stall_url = spawn_streaming_openai_server(true).await;

    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();

    write_loopback_models_json(&agent_dir, &drip_url);
    std::fs::write(
        agent_dir.join("settings.json"),
        json!({
            "httpIdleTimeoutMs": 350,
            "retry": { "enabled": false, "provider": { "maxRetries": 0 } }
        })
        .to_string(),
    )
    .unwrap();

    let drip_out = run_loopback_prompt(&project_dir, &agent_dir, "drip").await;
    assert_eq!(
        drip_out.code, 0,
        "healthy SSE drip longer than httpIdleTimeoutMs must succeed; stderr: {}",
        drip_out.stderr
    );
    assert_eq!(drip_out.stdout.trim(), "abcdefghij");

    write_loopback_models_json(&agent_dir, &stall_url);
    let stall_started = std::time::Instant::now();
    let stall_out = run_loopback_prompt(&project_dir, &agent_dir, "stall").await;
    assert_ne!(
        stall_out.code, 0,
        "mid-stream stall past httpIdleTimeoutMs must fail; stdout: {}",
        stall_out.stdout
    );
    assert!(
        stall_started.elapsed() < std::time::Duration::from_secs(3),
        "stalled response must fail promptly on inactivity"
    );

    write_loopback_models_json(&agent_dir, &drip_url);
    std::fs::write(
        agent_dir.join("settings.json"),
        json!({
            "httpIdleTimeoutMs": 5_000,
            "retry": {
                "enabled": false,
                "provider": { "timeoutMs": 250, "maxRetries": 0 }
            }
        })
        .to_string(),
    )
    .unwrap();
    let deadline_out = run_loopback_prompt(&project_dir, &agent_dir, "deadline").await;
    assert_ne!(
        deadline_out.code, 0,
        "explicit retry.provider.timeoutMs total request deadline must still expire on a slower drip"
    );
}

#[cfg(unix)]
fn run_pi_with_pty_stdin(
    cwd: &Path,
    agent_dir: &Path,
    args: &[&str],
    wait_marker: &str,
    input_bytes_hex: &str,
) -> CliOutput {
    let script = r#"
import fcntl, json, os, pty, select, subprocess, sys, termios, time, tty

wait_marker = sys.argv[1].encode("utf-8")
input_bytes = bytes.fromhex(sys.argv[2])
cmd = sys.argv[3:]

master_fd, slave_fd = pty.openpty()
tty.setraw(slave_fd)
proc = subprocess.Popen(
    cmd,
    stdin=slave_fd,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
os.close(slave_fd)

for pipe in (proc.stdout, proc.stderr):
    flags = fcntl.fcntl(pipe.fileno(), fcntl.F_GETFL)
    fcntl.fcntl(pipe.fileno(), fcntl.F_SETFL, flags | os.O_NONBLOCK)

stdout_buf = bytearray()
stderr_buf = bytearray()
sent = False
start = time.monotonic()
deadline = start + 8.0

while time.monotonic() < deadline:
    fds = []
    if not proc.stdout.closed:
        fds.append(proc.stdout)
    if not proc.stderr.closed:
        fds.append(proc.stderr)
    if fds:
        ready, _, _ = select.select(fds, [], [], 0.05)
        for fd in ready:
            chunk = os.read(fd.fileno(), 4096)
            if not chunk:
                fd.close()
            elif fd is proc.stdout:
                stdout_buf.extend(chunk)
            else:
                stderr_buf.extend(chunk)
    else:
        time.sleep(0.02)

    if not sent and (
        wait_marker in stdout_buf
        or wait_marker in stderr_buf
        or time.monotonic() - start > 3.0
    ):
        os.write(master_fd, input_bytes)
        sent = True

    if proc.poll() is not None and proc.stdout.closed and proc.stderr.closed:
        break

if proc.poll() is None:
    proc.kill()
    proc.wait()

os.close(master_fd)
print(json.dumps({
    "code": proc.returncode,
    "stdout": stdout_buf.decode("utf-8", errors="replace"),
    "stderr": stderr_buf.decode("utf-8", errors="replace"),
}))
"#;
    let mut cmd = Command::new("python3");
    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for var in STRIPPED_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.env(ENV_AGENT_DIR, agent_dir);
    cmd.arg("-c")
        .arg(script)
        .arg(wait_marker)
        .arg(input_bytes_hex)
        .arg(PI_BIN)
        .args(args);
    let output = cmd.output().expect("spawn python3 pty driver");
    assert!(
        output.status.success(),
        "pty driver failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: Value = serde_json::from_slice(&output.stdout).expect("pty driver json payload");
    CliOutput {
        code: i32::try_from(payload["code"].as_i64().unwrap_or(-1)).unwrap_or(-1),
        stdout: payload["stdout"].as_str().unwrap_or_default().to_owned(),
        stderr: payload["stderr"].as_str().unwrap_or_default().to_owned(),
    }
}

#[cfg(unix)]
#[tokio::test]
async fn real_binary_resume_picker_under_reserved_stdout_keeps_stdout_clean_on_cancel_and_select() {
    let (base_url, _recorded) = spawn_loopback_openai_server("resumed-ok").await;
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let project_dir = temp.path().join("project");
    let session_dir = temp.path().join("sessions");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();
    write_loopback_models_json(&agent_dir, &base_url);
    seed_session(&project_dir, &session_dir, "resume-sess-1", "Resume Target");

    let session_dir_str = session_dir.display().to_string();
    let project_cancel = project_dir.clone();
    let agent_cancel = agent_dir.clone();
    let dir_cancel = session_dir_str.clone();
    let cancel_out = tokio::task::spawn_blocking(move || {
        run_pi_with_pty_stdin(
            &project_cancel,
            &agent_cancel,
            &[
                "--offline",
                "--session-dir",
                &dir_cancel,
                "--model",
                "loopback/loopback-1",
                "--mode",
                "json",
                "--resume",
            ],
            "Resume Target",
            "1b",
        )
    })
    .await
    .unwrap();
    assert_eq!(cancel_out.code, 0, "stderr: {}", cancel_out.stderr);
    assert!(
        cancel_out.stdout.is_empty(),
        "cancelling --mode json --resume must keep stdout empty; got stdout={:?}",
        cancel_out.stdout
    );
    assert!(
        cancel_out.stderr.contains("No session selected"),
        "expected cancellation notice on stderr; got stderr={:?}",
        cancel_out.stderr
    );

    let select_out = tokio::task::spawn_blocking(move || {
        run_pi_with_pty_stdin(
            &project_dir,
            &agent_dir,
            &[
                "--offline",
                "--session-dir",
                &session_dir_str,
                "--model",
                "loopback/loopback-1",
                "--mode",
                "json",
                "--resume",
                "hello",
            ],
            "Resume Target",
            "0d",
        )
    })
    .await
    .unwrap();
    assert_eq!(select_out.code, 0, "stderr: {}", select_out.stderr);
    assert!(
        !select_out.stdout.contains('\x1b'),
        "selecting --mode json --resume must not write terminal escapes to stdout; got stdout={:?}",
        select_out.stdout
    );
    let json_lines: Vec<Value> = select_out
        .stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str(line)
                .expect("every stdout line after --mode json --resume must be valid JSON")
        })
        .collect();
    assert!(
        json_lines.iter().any(|line| {
            line["type"] == "message_end"
                && line["message"]["role"] == "assistant"
                && line["message"]["content"][0]["text"] == "resumed-ok"
        }),
        "expected resumed assistant reply in JSON stdout: {json_lines:?}"
    );
}

async fn read_rpc_lines_until(
    lines: &mut tokio::io::Lines<tokio::io::BufReader<tokio::process::ChildStdout>>,
    timeout: std::time::Duration,
    predicate: impl Fn(&Value) -> bool,
) -> Vec<Value> {
    let mut seen = Vec::new();
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(
            !remaining.is_zero(),
            "timed out waiting for RPC output; seen={seen:?}"
        );
        let next = tokio::time::timeout(remaining, lines.next_line())
            .await
            .expect("timed out waiting for RPC line")
            .expect("read RPC stdout line");
        let raw = next.expect("RPC stdout closed before predicate matched");
        if raw.trim().is_empty() {
            continue;
        }
        let parsed: Value = serde_json::from_str(&raw).expect("valid RPC JSON line");
        let matched = predicate(&parsed);
        seen.push(parsed);
        if matched {
            return seen;
        }
    }
}

fn seed_loopback_session(project_dir: &Path, session_dir: &Path, id: &str) -> String {
    std::fs::create_dir_all(session_dir).unwrap();
    let mut sm = SessionManager::create(
        &project_dir.display().to_string(),
        Some(&session_dir.display().to_string()),
        Some(NewSessionOptions {
            id: Some(id.to_owned()),
            parent_session: None,
        }),
    )
    .unwrap();
    sm.append_model_change("loopback", "loopback-1").unwrap();
    let mut seeded = flush_assistant_message();
    if let pi_agent_core::types::AgentMessage::Standard(pi_ai::types::Message::Assistant(
        ref mut assistant,
    )) = seeded
    {
        assistant.provider = pi_ai::types::ProviderId::from("loopback");
        "loopback-1".clone_into(&mut assistant.model);
    }
    sm.append_message(seeded).unwrap();
    sm.session_file().unwrap().to_owned()
}

fn spawn_rpc_loopback_child(cwd: &Path, agent_dir: &Path) -> tokio::process::Child {
    let mut cmd = tokio::process::Command::new(PI_BIN);
    cmd.current_dir(cwd)
        .args([
            "--offline",
            "--no-session",
            "--model",
            "loopback/loopback-1",
            "--mode",
            "rpc",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for var in STRIPPED_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.env(ENV_AGENT_DIR, agent_dir);
    cmd.spawn().expect("spawn pi rpc binary")
}

async fn send_rpc_json(stdin: &mut tokio::process::ChildStdin, payload: &Value) {
    let line = format!("{payload}\n");
    stdin
        .write_all(line.as_bytes())
        .await
        .expect("write RPC command");
    stdin.flush().await.expect("flush RPC command");
}

async fn run_rpc_prompt_and_get_assistant(
    stdin: &mut tokio::process::ChildStdin,
    lines: &mut tokio::io::Lines<tokio::io::BufReader<tokio::process::ChildStdout>>,
    id: &str,
    message: &str,
) -> Value {
    send_rpc_json(
        stdin,
        &json!({ "id": id, "type": "prompt", "message": message }),
    )
    .await;
    let events = read_rpc_lines_until(lines, std::time::Duration::from_secs(6), |l| {
        l["type"] == "agent_settled"
    })
    .await;
    events
        .into_iter()
        .find(|line| line["type"] == "message_end" && line["message"]["role"] == "assistant")
        .expect("assistant message_end")
}

#[tokio::test]
async fn real_binary_rpc_switch_session_applies_target_cwd_http_idle_timeout_without_restart() {
    use tokio::io::AsyncBufReadExt as _;

    let (stall_url, _) = common::sse_loopback::spawn_openai_sse_server(
        common::sse_loopback::OpenAiSseScript::StallThenResume {
            pause: std::time::Duration::from_millis(1_200),
        },
    )
    .await;

    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let cwd_a = temp.path().join("cwd-disabled");
    let cwd_b = temp.path().join("cwd-positive");
    let session_dir_b = temp.path().join("sessions-b");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&cwd_a).unwrap();
    std::fs::create_dir_all(cwd_b.join(".pi")).unwrap();

    write_loopback_models_json(&agent_dir, &stall_url);
    std::fs::write(
        agent_dir.join("settings.json"),
        json!({
            "httpIdleTimeoutMs": 0,
            "retry": { "enabled": false, "provider": { "maxRetries": 0 } }
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        cwd_b.join(".pi").join("settings.json"),
        json!({
            "httpIdleTimeoutMs": 200,
            "retry": { "enabled": false, "provider": { "maxRetries": 0 } }
        })
        .to_string(),
    )
    .unwrap();
    pi_coding_agent::trust_manager::ProjectTrustStore::new(&agent_dir.display().to_string())
        .set(&cwd_b.display().to_string(), Some(true))
        .expect("trust target project cwd");
    let session_b_path = seed_loopback_session(&cwd_b, &session_dir_b, "rpc-switch-target");
    assert!(Path::new(&session_b_path).exists());

    let mut child = spawn_rpc_loopback_child(&cwd_a, &agent_dir);
    let mut stdin = child.stdin.take().expect("rpc stdin");
    let mut lines = tokio::io::BufReader::new(child.stdout.take().expect("rpc stdout")).lines();

    let baseline_assistant =
        run_rpc_prompt_and_get_assistant(&mut stdin, &mut lines, "p1", "baseline").await;
    assert_eq!(
        baseline_assistant["message"]["stopReason"], "stop",
        "initial cwd with httpIdleTimeoutMs=0 must complete past pause; got {baseline_assistant}"
    );
    assert_eq!(
        baseline_assistant["message"]["content"][0]["text"],
        "partial-resumed"
    );

    send_rpc_json(
        &mut stdin,
        &json!({ "id": "sw1", "type": "switch_session", "sessionPath": session_b_path }),
    )
    .await;
    let switch_events = read_rpc_lines_until(&mut lines, std::time::Duration::from_secs(5), |l| {
        l["type"] == "response" && l["id"] == "sw1"
    })
    .await;
    let switch_response = switch_events.last().expect("switch_session response");
    assert_eq!(switch_response["success"], true, "{switch_response}");
    assert_eq!(
        switch_response["data"]["cancelled"], false,
        "{switch_response}"
    );

    let post_switch_assistant =
        run_rpc_prompt_and_get_assistant(&mut stdin, &mut lines, "p2", "after-switch").await;
    assert_eq!(
        post_switch_assistant["message"]["stopReason"], "error",
        "RPC switch_session into a trusted cwd with httpIdleTimeoutMs=200 must time out stalled HTTP stream without CLI restart; got {post_switch_assistant}"
    );

    drop(stdin);
    let output = tokio::time::timeout(std::time::Duration::from_secs(5), child.wait_with_output())
        .await
        .expect("rpc binary exits promptly after stdin EOF")
        .expect("wait rpc binary");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
