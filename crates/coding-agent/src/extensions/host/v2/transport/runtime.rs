use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use tokio::sync::{mpsc, oneshot};
use tokio::task::{Id, JoinError, JoinSet, LocalSet};

use super::{
    Connection, Endpoint, LocalApplication, SupervisedStdio, TerminalState, TransportError,
    TransportPolicy, application::NativeApplication,
};
use crate::core::runtime_terminal::{RuntimeLifecycle, RuntimeStopReason};

struct Attach {
    parts: SupervisedStdio,
    reply: oneshot::Sender<Result<(Endpoint, Arc<()>), String>>,
}

/// Explicit inactive backend client, shared by initial and replacement loaders.
#[derive(Clone)]
pub struct NativeHostClient {
    sender: mpsc::Sender<Attach>,
    lifecycle: RuntimeLifecycle,
}

impl std::fmt::Debug for NativeHostClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeHostClient").finish_non_exhaustive()
    }
}

impl NativeHostClient {
    pub(crate) fn belongs_to(&self, lifecycle: &RuntimeLifecycle) -> bool {
        self.lifecycle.same_runtime(lifecycle)
    }

    pub(crate) async fn attach(
        &self,
        path: &str,
        cwd: &str,
    ) -> Result<(Endpoint, Arc<()>), String> {
        let parts = self.lifecycle.admit_process(|| {
            let child = tokio::process::Command::new(path)
                .current_dir(cwd)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::inherit())
                .kill_on_drop(true)
                .spawn()
                .map_err(|error| error.to_string())?;
            let parts = SupervisedStdio::new(child, TransportPolicy::default().shutdown_grace)
                .map_err(|error| error.to_string())?;
            let process = parts.process.clone();
            Ok((parts, process))
        })?;
        let (reply, receive) = oneshot::channel();
        self.sender
            .try_send(Attach { parts, reply })
            .map_err(|_| "Native host attach admission is closed or full".to_owned())?;
        receive
            .await
            .map_err(|_| "Native host was dropped during attach".to_owned())?
    }
}

/// Caller-polled local owner that must wrap initial resource loading.
#[derive(Debug)]
pub struct NativeHostRuntime {
    lifecycle: RuntimeLifecycle,
}

impl NativeHostRuntime {
    /// Construct without spawning tasks or requiring an executor.
    #[must_use]
    pub const fn new(lifecycle: RuntimeLifecycle) -> Self {
        Self { lifecycle }
    }

    /// Poll the application and native drivers through final cancellation.
    ///
    /// # Errors
    /// Returns an error when cleanup cannot start on the current executor,
    /// its coordinator is interrupted, child reaping fails or remains
    /// incomplete at the shutdown deadline, or a local connection task panics
    /// or terminates unexpectedly.
    pub async fn run<F, Fut, T>(self, make: F) -> Result<T, String>
    where
        F: FnOnce(NativeHostClient) -> Fut,
        Fut: Future<Output = T>,
    {
        self.run_with_application(make, || {
            let connection = Arc::new(());
            (
                NativeApplication {
                    connection: connection.clone(),
                },
                connection,
            )
        })
        .await
    }

    async fn run_with_application<F, Fut, T, A>(
        self,
        make: F,
        application: impl Fn() -> (A, Arc<()>),
    ) -> Result<T, String>
    where
        F: FnOnce(NativeHostClient) -> Fut,
        Fut: Future<Output = T>,
        A: LocalApplication + 'static,
    {
        self.lifecycle.ensure_started()?;
        let guard = HostGuard(self.lifecycle.clone());
        let (sender, mut incoming) = mpsc::channel::<Attach>(64);
        let client = NativeHostClient {
            sender,
            lifecycle: self.lifecycle.clone(),
        };
        LocalSet::new()
            .run_until(async move {
                let work = make(client);
                tokio::pin!(work);
                let mut tasks = JoinSet::new();
                let mut task_terminals: HashMap<Id, TerminalState> = HashMap::new();
                let mut task_failure: Option<String> = None;
                let output = loop {
                    tokio::select! {
                        output = &mut work => break output,
                        Some(attach) = incoming.recv() => {
                            let (application, connection_id) = application();
                            let terminal = TerminalState::default();
                            let task_terminal = terminal.clone();
                            let handle = tasks.spawn_local(async move {
                                match Connection::supervised_with_terminal(
                                    attach.parts,
                                    TransportPolicy::default(),
                                    &application,
                                    task_terminal,
                                ) {
                                    Ok(connection) => {
                                        if attach.reply.send(Ok((connection.endpoint.clone(), connection_id))).is_err() {
                                            connection.endpoint.shutdown();
                                        }
                                        let _ = connection.driver.run().await;
                                    }
                                    Err(error) => {
                                        let _ = attach.reply.send(Err(error.to_string()));
                                    }
                                }
                            });
                            task_terminals.insert(handle.id(), terminal);
                        }
                        Some(joined) = tasks.join_next_with_id(), if !tasks.is_empty() => {
                            record_join_outcome(
                                joined,
                                false,
                                &mut task_terminals,
                                &mut task_failure,
                            );
                        }
                    }
                };
                incoming.close();
                while let Ok(attach) = incoming.try_recv() {
                    drop(attach);
                }
                guard.0.begin_forced(RuntimeStopReason::Requested);
                let completion = guard.0.finished().await;
                while let Some(joined) = tasks.try_join_next_with_id() {
                    record_join_outcome(joined, false, &mut task_terminals, &mut task_failure);
                }
                tasks.abort_all();
                while let Some(joined) = tasks.join_next_with_id().await {
                    record_join_outcome(joined, true, &mut task_terminals, &mut task_failure);
                }
                match (completion.ensure_reaped(), task_failure) {
                    (Ok(()), None) => Ok(output),
                    (Err(cleanup), None) => Err(cleanup),
                    (Ok(()), Some(task)) => Err(task),
                    (Err(cleanup), Some(task)) => Err(format!("{cleanup}; {task}")),
                }
            })
            .await
    }
}

fn record_join_outcome(
    joined: Result<(Id, ()), JoinError>,
    aborted_for_shutdown: bool,
    task_terminals: &mut HashMap<Id, TerminalState>,
    task_failure: &mut Option<String>,
) {
    match joined {
        Ok((id, ())) => {
            task_terminals.remove(&id);
        }
        Err(error) if aborted_for_shutdown && !error.is_panic() => {
            task_terminals.remove(&error.id());
        }
        Err(error) => {
            let id = error.id();
            let message = format_join_error(error);
            if let Some(terminal) = task_terminals.remove(&id) {
                let transport_error = TransportError::Io(message.clone());
                terminal.report_join_failure(&transport_error);
            }
            task_failure.get_or_insert(message);
        }
    }
}

fn format_join_error(error: JoinError) -> String {
    if error.is_panic() {
        let payload = error.into_panic();
        let detail = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("unknown panic payload");
        format!("Native host task panicked: {detail}")
    } else {
        format!("Native host task terminated unexpectedly: {error}")
    }
}

struct HostGuard(RuntimeLifecycle);

impl Drop for HostGuard {
    fn drop(&mut self) {
        self.0.begin_forced(RuntimeStopReason::NativeHostDropped);
    }
}

#[cfg(test)]
mod tests;
