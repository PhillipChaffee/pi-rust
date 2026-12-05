//! `pi auth` subcommand dispatch for the CLI entry coordinator.

use std::io::Write;
use std::sync::Arc;

use pi_ai::auth::credential_store::CredentialStore;
use serde::Serialize;

use crate::auth_storage::{AuthStorage, ReadOnlyAuthStorage};
use crate::cli::args::{Args, UnknownFlagValue as ArgsUnknownFlagValue, parse_args};
use crate::cli::auth_check::{
    AuthCheckOptions, AuthCheckReason, AuthCheckResult, AuthCheckStatus, check_provider_auth,
    create_auth_check_model_runtime, get_provider_credential,
};
use crate::cli::auth_command::{
    AuthCommandArgs, AuthCommandError, AuthCommandKind, UnknownFlagValue as AuthUnknownFlagValue,
    get_auth_command_name, get_auth_command_usage, is_auth_command_help, parse_auth_command,
    print_auth_command_help, validate_auth_command_args,
};
use crate::cli::credential_print::{CredentialPrintKind, resolve_credential_for_print};
use crate::config::{APP_NAME, get_agent_dir_with};
use crate::model_runtime::{CreateModelRuntimeOptions, ModelRuntime};
use crate::package_manager_cli::EnvLookupProvider;

use super::{DEFAULT_OPERATION_TIMEOUT_MS, timeout_token, write_stderr_line, write_stdout_line};

pub(super) fn args_to_auth_command_args(parsed: &Args) -> AuthCommandArgs {
    let unknown_flags = parsed
        .unknown_flags
        .iter()
        .map(|(name, value)| {
            let mapped = match value {
                ArgsUnknownFlagValue::Set => AuthUnknownFlagValue::Flag,
                ArgsUnknownFlagValue::Value(text) => AuthUnknownFlagValue::Value(text.clone()),
            };
            (name.clone(), mapped)
        })
        .collect();
    AuthCommandArgs {
        provider: parsed.provider.clone(),
        model: parsed.model.clone(),
        api_key: parsed.api_key.clone(),
        messages: parsed.messages.clone(),
        file_args: parsed.file_args.clone(),
        unknown_flags,
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct AuthCheckJsonOutput {
    status: &'static str,
    provider: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    auth_type: Option<pi_ai::auth::types::AuthType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    credentials: Option<String>,
}

pub(super) fn format_auth_check_output(
    result: &AuthCheckResult,
    credential: Option<String>,
    json: bool,
) -> String {
    if json {
        let payload = AuthCheckJsonOutput {
            status: result.status.as_str(),
            provider: result.provider.clone(),
            reason: result.reason.map(AuthCheckReason::as_str),
            auth_type: result.auth_type,
            credentials: credential,
        };
        serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned())
    } else {
        credential.unwrap_or_else(|| result.status.as_str().to_owned())
    }
}

pub(super) async fn run_auth_command(args: &[String], env: &EnvLookupProvider) -> Option<i32> {
    if is_auth_command_help(args) {
        print_auth_command_help();
        return Some(0);
    }

    let command = match parse_auth_command(args) {
        Ok(Some(command)) => command,
        Ok(None) => return None,
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            return Some(1);
        }
    };

    let parsed = parse_args(&command.args);
    if let Some((option, _)) = parsed.unknown_flags.iter().next() {
        write_stderr_line(&format!(
            "Unknown option --{option} for \"{}\".",
            get_auth_command_name(command.kind)
        ));
        write_stderr_line(&format!(
            "Use \"{APP_NAME} --help\" or \"{}\".",
            get_auth_command_usage(command.kind)
        ));
        return Some(1);
    }

    if !parsed.diagnostics.is_empty() {
        let message = parsed
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        write_stderr_line(&format!("Error: {message}"));
        return Some(if command.kind == AuthCommandKind::Check {
            2
        } else {
            1
        });
    }

    let auth_args = args_to_auth_command_args(&parsed);
    let agent_dir = get_agent_dir_with(&(env)());
    let auth_path = agent_dir.join("auth.json").display().to_string();
    let models_path = agent_dir.join("models.json").display().to_string();

    if command.kind != AuthCommandKind::Check {
        let print_kind = match command.kind {
            AuthCommandKind::ApiKey => CredentialPrintKind::ApiKey,
            AuthCommandKind::BearerToken => CredentialPrintKind::BearerToken,
            AuthCommandKind::Check => return Some(2),
        };
        return Some(
            run_credential_print(
                &auth_args,
                print_kind,
                command.min_expiry_ms,
                auth_path,
                models_path,
            )
            .await,
        );
    }

    Some(run_auth_check(&auth_args, &command, &auth_path, env).await)
}

async fn run_credential_print(
    auth_args: &AuthCommandArgs,
    print_kind: CredentialPrintKind,
    min_expiry_ms: Option<i64>,
    auth_path: String,
    models_path: String,
) -> i32 {
    let signal = timeout_token(DEFAULT_OPERATION_TIMEOUT_MS);
    let runtime = match ModelRuntime::create(CreateModelRuntimeOptions {
        auth_path: Some(auth_path),
        models_path: Some(Some(models_path)),
        allow_model_network: false,
        offline: true,
        signal: Some(signal.clone()),
        ..CreateModelRuntimeOptions::default()
    })
    .await
    {
        Ok(runtime) => runtime,
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            return 1;
        }
    };
    match resolve_credential_for_print(auth_args, &runtime, print_kind, min_expiry_ms, Some(signal))
        .await
    {
        Ok(credential) => {
            let mut stdout = std::io::stdout().lock();
            let _ = writeln!(stdout, "{credential}");
            0
        }
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            1
        }
    }
}

async fn run_auth_check(
    auth_args: &AuthCommandArgs,
    command: &crate::cli::auth_command::AuthCommand,
    auth_path: &str,
    env: &EnvLookupProvider,
) -> i32 {
    let requested = match validate_auth_command_args(auth_args, AuthCommandKind::Check) {
        Ok(target) => target,
        Err(error) => {
            write_stderr_line(&format!("Error: {error}"));
            return 2;
        }
    };

    let mut credential: Option<String> = None;
    let check_outcome: Result<AuthCheckResult, String> = async {
        let credentials: Arc<dyn CredentialStore> = if command.no_refresh {
            Arc::new(
                ReadOnlyAuthStorage::new_with_env(auth_path, (env)())
                    .map_err(|error| error.to_string())?,
            )
        } else {
            Arc::new(
                AuthStorage::create_with_env(auth_path, (env)())
                    .map_err(|error| error.to_string())?,
            )
        };
        let model_runtime = create_auth_check_model_runtime(Arc::clone(&credentials))
            .await
            .map_err(|error| error.to_string())?;
        let mut result = check_provider_auth(
            auth_args,
            &model_runtime,
            AuthCheckOptions {
                refresh: !command.no_refresh,
            },
        )
        .await
        .map_err(|error: AuthCommandError| error.to_string())?;
        if command.credentials && result.status == AuthCheckStatus::Ready {
            let resolved = get_provider_credential(
                &result.provider,
                &model_runtime,
                credentials.as_ref(),
                AuthCheckOptions {
                    refresh: !command.no_refresh,
                },
            )
            .await
            .map_err(|error| error.to_string())?;
            if let Some(value) = resolved {
                credential = Some(value);
            } else {
                result = AuthCheckResult {
                    status: AuthCheckStatus::NotReady,
                    provider: result.provider,
                    reason: Some(AuthCheckReason::CredentialNotAvailable),
                    auth_type: None,
                };
            }
        }
        Ok(result)
    }
    .await;

    let result = check_outcome.unwrap_or_else(|_| {
        credential = None;
        AuthCheckResult {
            status: AuthCheckStatus::Invalid,
            provider: requested.provider.or(requested.model).unwrap_or_default(),
            reason: Some(AuthCheckReason::InvalidState),
            auth_type: None,
        }
    });
    let output = format_auth_check_output(&result, credential, command.json);
    write_stdout_line(&output);
    match result.status {
        AuthCheckStatus::Ready => 0,
        AuthCheckStatus::NotReady => 1,
        AuthCheckStatus::Invalid => 2,
    }
}
