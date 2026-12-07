use std::sync::Arc;

use super::{
    ApplicationCompletion, ApplicationRequest, CallbackOutcome, LifecycleAction, LifecycleValue,
    LocalApplication, LocalFuture, RemoteError, ScopeCapability, ServiceReply, unsupported,
};
use crate::core::agent_session_runtime::AgentSessionRuntimeError;
use crate::extensions::lifecycle::{NativeLifecycleRoute, NativeNewSessionRequest};
use crate::session_manager::ManagerAccessError;

pub(super) struct NativeApplication {
    pub(super) connection: Arc<()>,
}

fn runtime_error(error: &AgentSessionRuntimeError) -> RemoteError {
    RemoteError {
        code: match error {
            AgentSessionRuntimeError::ManagerAccess(ManagerAccessError::CheckedOut) => {
                "manager_checked_out"
            }
            AgentSessionRuntimeError::ManagerAccess(ManagerAccessError::OwnershipInterrupted) => {
                "ownership_interrupted"
            }
            _ => "runtime_error",
        }
        .to_owned(),
        message: error.to_string(),
        stack: None,
    }
}

impl LocalApplication for NativeApplication {
    fn begin(&self, request: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion> {
        Box::pin(async move {
            match request {
                ApplicationRequest::Lifecycle { context, action } => {
                    let admitted = (action, context.capability.clone());
                    let result = match admitted {
                        (LifecycleAction::WaitForIdle, Some(ScopeCapability::Command(command))) => {
                            command
                                .wait_for_idle()
                                .await
                                .map(|()| LifecycleValue::Unit)
                                .map_err(|error| {
                                    runtime_error(&AgentSessionRuntimeError::Message(error))
                                })
                        }
                        (
                            LifecycleAction::NewSession {
                                parent_session,
                                setup,
                                with_session: None,
                            },
                            Some(ScopeCapability::Command(command)),
                        ) => command
                            .new_session_native(NativeNewSessionRequest {
                                parent_session,
                                has_setup: setup.is_some(),
                                route: NativeLifecycleRoute::new(context, self.connection.clone()),
                            })
                            .await
                            .map(|outcome| LifecycleValue::Replacement {
                                cancelled: outcome.cancelled,
                            })
                            .map_err(|error| runtime_error(&error)),
                        _ => Err(unsupported()),
                    };
                    ApplicationCompletion::Lifecycle(result)
                }
                ApplicationRequest::Service {
                    context,
                    service,
                    method,
                    params,
                } => {
                    let result = match context.capability.as_ref() {
                        Some(capability) => {
                            let context = capability.ordinary();
                            match service {
                                super::Service::Context => {
                                    if method == "get_signal" {
                                        return ApplicationCompletion::Service(ServiceReply {
                                            value: serde_json::Value::Null,
                                            outcome: CallbackOutcome::Error(unsupported()),
                                            signal: None,
                                        });
                                    }
                                    crate::extensions::host::context::call_context(
                                        context,
                                        &method,
                                        params.as_ref(),
                                        &mut |_| {
                                            unreachable!(
                                                "get_signal is rejected before context dispatch"
                                            )
                                        },
                                    )
                                }
                                super::Service::Ui => match context.ui() {
                                    Ok(Some(ui)) => ui.call(&method, params).await,
                                    Ok(None) => {
                                        Err(crate::extensions::host::HostCallError::unsupported(
                                            "No UI is bound",
                                        ))
                                    }
                                    Err(error) => Err(crate::extensions::host::HostCallError::new(
                                        "stale", error,
                                    )),
                                },
                            }
                        }
                        None => Err(crate::extensions::host::HostCallError::unsupported(
                            "No admitted host capability",
                        )),
                    };
                    let (value, outcome) = match result {
                        Ok(value) => (value, CallbackOutcome::Ok),
                        Err(error) => (
                            serde_json::Value::Null,
                            CallbackOutcome::Error(RemoteError {
                                code: error.code().to_owned(),
                                message: error.message().to_owned(),
                                stack: error.stack().map(str::to_owned),
                            }),
                        ),
                    };
                    ApplicationCompletion::Service(ServiceReply {
                        value,
                        outcome,
                        signal: None,
                    })
                }
            }
        })
    }
}
