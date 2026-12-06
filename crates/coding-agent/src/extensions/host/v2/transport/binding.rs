use std::sync::Arc;

use crate::extensions::events::ExtensionEvent;
use crate::extensions::results::HandlerResult;
use crate::extensions::runtime::{Extension, HandlerContext, ResolvedCommand};
use crate::source_info::{SyntheticSourceOptions, create_synthetic_source_info};

use super::{CallbackOutcome, DeclarationKind, Dispatch, Endpoint, ScopeCapability};
use crate::extensions::host::payload::{
    descriptors::command_declaration_from_wire, events::event_to_wire, results::result_from_wire,
};

pub(crate) fn bind(
    path: &str,
    resolved: &str,
    endpoint: &Endpoint,
    connection: &Arc<()>,
    declarations: Vec<(DeclarationKind, serde_json::Value)>,
    listener: &crate::extensions::runner::ExtensionErrorListener,
) -> Result<Arc<Extension>, String> {
    let source = create_synthetic_source_info(
        resolved,
        &SyntheticSourceOptions {
            source: "extension".to_owned(),
            ..SyntheticSourceOptions::default()
        },
    );
    let mut events = Vec::new();
    let mut commands = Vec::new();
    for (kind, value) in declarations {
        match kind {
            DeclarationKind::Event => {
                let channel = value.as_str().ok_or("Invalid native event declaration")?;
                if !matches!(
                    channel,
                    "session_before_switch" | "session_shutdown" | "session_start"
                ) {
                    return Err(
                        "unsupported_inactive_slice: unsupported native event channel".to_owned(),
                    );
                }
                events.push(channel.to_owned());
            }
            DeclarationKind::Command => {
                commands.push(
                    command_declaration_from_wire(&value).map_err(|error| error.to_string())?,
                );
            }
            _ => {
                return Err(
                    "unsupported_inactive_slice: unsupported native declaration family".to_owned(),
                );
            }
        }
    }
    let extension = Arc::new(Extension::new(
        path.to_owned(),
        resolved.to_owned(),
        false,
        source.clone(),
    ));
    bind_events(&extension, path, endpoint, connection, events, listener);
    for command in commands {
        let endpoint = endpoint.clone();
        let name = command.name.clone();
        let listener = listener.clone();
        let path = path.to_owned();
        extension.register_command(ResolvedCommand {
            name: command.name.clone(),
            invocation_name: command.name,
            description: command.description,
            source_info: source.clone(),
            handler: Arc::new(move |args, context| {
                let endpoint = endpoint.clone();
                let name = name.clone();
                let listener = listener.clone();
                let path = path.clone();
                Box::pin(async move {
                    let result: Result<(), String> = async {
                        let ticket = endpoint
                            .dispatch_scoped(
                                Dispatch::Command { name, args },
                                ScopeCapability::Command(Arc::new(context)),
                            )
                            .await
                            .map_err(|error| format!("{error:?}"))?;
                        let reply = ticket
                            .result()
                            .await
                            .map_err(|error| format!("{error:?}"))?;
                        match reply.outcome {
                            CallbackOutcome::Ok => Ok(()),
                            CallbackOutcome::Error(error) => Err(error.message),
                        }
                    }
                    .await;
                    if let Err(error) = result {
                        listener(&crate::extensions::runtime::ExtensionError {
                            extension_path: path,
                            event: "command".to_owned(),
                            error,
                            stack: None,
                        });
                    }
                })
            }),
        });
    }
    Ok(extension)
}

fn bind_events(
    extension: &Extension,
    path: &str,
    endpoint: &Endpoint,
    connection: &Arc<()>,
    events: Vec<String>,
    listener: &crate::extensions::runner::ExtensionErrorListener,
) {
    for channel in events {
        let endpoint = endpoint.clone();
        let connection = connection.clone();
        let listener = listener.clone();
        let path = path.to_owned();
        extension.on(
            &channel,
            Arc::new(move |event: ExtensionEvent, context: HandlerContext| {
                let endpoint = endpoint.clone();
                let connection = connection.clone();
                let listener = listener.clone();
                let path = path.clone();
                Box::pin(async move {
                    let channel = event.channel().to_owned();
                    let result = async {
                        let payload = event_to_wire(&event, &mut |_| {
                            unreachable!("admitted lifecycle events carry no signal")
                        })
                        .map_err(|error| error.to_string())?;
                        let ticket = match context.lifecycle_route.clone() {
                            Some(route) if route.belongs_to(&connection) => {
                                route.event(channel.clone(), payload, context).await
                            }
                            _ => {
                                endpoint
                                    .dispatch_scoped(
                                        Dispatch::Event {
                                            channel: channel.clone(),
                                            payload,
                                        },
                                        ScopeCapability::Ordinary(context),
                                    )
                                    .await
                            }
                        }
                        .map_err(|error| format!("{error:?}"))?;
                        let reply = ticket
                            .result()
                            .await
                            .map_err(|error| format!("{error:?}"))?;
                        match reply.outcome {
                            CallbackOutcome::Ok => result_from_wire(&channel, &reply.value)
                                .map_err(|error| error.to_string()),
                            CallbackOutcome::Error(error) => Err(error.message),
                        }
                    }
                    .await;
                    result.unwrap_or_else(|error| {
                        listener(&crate::extensions::runtime::ExtensionError {
                            extension_path: path,
                            event: channel,
                            error,
                            stack: None,
                        });
                        HandlerResult::None
                    })
                })
            }),
        );
    }
}
