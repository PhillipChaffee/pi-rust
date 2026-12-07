//! The spawn gate: verified child processes over piped stdio ([ADR 0010]).
//!
//! `ExtensionProcess::spawn` verifies an installed package's receipt,
//! launches the entry binary with the session cwd, and hands its stdio to
//! [`HostSession::connect`] under a handshake deadline.
//! [`ExtensionLoader`] owns the loader cache: one live process per resolved
//! path, reused across a reload's pre-trust and final passes, retired when a
//! path leaves the set, and invalidated at reload start.
//!
//! [ADR 0010]: ../../../../../docs/adr/0010-extension-host-wire-protocol.md

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::process::{ChildStdin, ChildStdout, Command};
use tokio::time::timeout;

use crate::core::runtime_terminal::RuntimeLifecycle;
use crate::extensions::api::{ExtensionRuntime, PendingProviderRegistration};
use crate::extensions::runner::ExtensionErrorListener;
use crate::extensions::runtime::{Extension, ExtensionError, HandlerContext};
use crate::package_manager::{INSTALL_RECEIPT_FILE, InstallReceipt, hash_package_files};
use crate::resource_loader::{
    ExtensionEntry, ExtensionLoadError, ExtensionLoadResult, resolve_default,
    resolve_extension_load_path,
};
use crate::source_info::{SyntheticSourceOptions, create_synthetic_source_info};

use super::EXTENSION_PROTOCOL_VERSION;
use super::session::{ErrorListener, HostConnectOptions, HostSession, SharedContext};
use super::v2::transport::ProcessHandle;

#[cfg(test)]
mod tests;

/// How long the child has to finish its handshake.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// The graceful-close budget; the child is killed once it passes.
pub const SHUTDOWN_GRACE: Duration = Duration::from_secs(2);

/// One child session over the process's piped stdio.
type ChildSession = HostSession<ChildIo>;

/// The child's piped stdio.
///
/// tokio's `ChildStdin` shutdown only flushes, so the wrapper drops the
/// write half on shutdown: closing the pipe is what gives the child its
/// end of stream.
struct ChildIo {
    stdout: ChildStdout,
    stdin: Option<ChildStdin>,
}

impl AsyncRead for ChildIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.stdout).poll_read(cx, buffer)
    }
}

impl AsyncWrite for ChildIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        self.stdin.as_mut().map_or_else(
            || {
                Poll::Ready(Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "the extension stdin is closed",
                )))
            },
            |stdin| Pin::new(stdin).poll_write(cx, buffer),
        )
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        self.stdin
            .as_mut()
            .map_or(Poll::Ready(Ok(())), |stdin| Pin::new(stdin).poll_flush(cx))
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        self.stdin.take();
        Poll::Ready(Ok(()))
    }
}

/// A spawn-gate failure; the loader reports the message as a load error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpawnError {
    message: String,
}

impl SpawnError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// The failure message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for SpawnError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.message)
    }
}

impl std::error::Error for SpawnError {}

/// The ingredients one spawn needs beyond the connect options.
pub struct SpawnOptions {
    /// The child's working directory, the session cwd.
    pub cwd: String,
    /// The handshake and registration options.
    pub connect: HostConnectOptions,
    handshake_timeout: Duration,
    shutdown_grace: Duration,
}

impl SpawnOptions {
    /// The options at the production deadlines.
    #[must_use]
    pub const fn new(cwd: String, connect: HostConnectOptions) -> Self {
        Self {
            cwd,
            connect,
            handshake_timeout: HANDSHAKE_TIMEOUT,
            shutdown_grace: SHUTDOWN_GRACE,
        }
    }
}

impl fmt::Debug for SpawnOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SpawnOptions")
            .field("cwd", &self.cwd)
            .field("connect", &self.connect)
            .finish_non_exhaustive()
    }
}

/// One live extension child and the session over its stdio.
struct ExtensionProcess {
    process: ProcessHandle,
    session: ChildSession,
    providers: Vec<PendingProviderRegistration>,
}

struct PendingProcess(Option<ProcessHandle>);

impl Drop for PendingProcess {
    fn drop(&mut self) {
        if let Some(process) = &self.0 {
            process.shutdown();
        }
    }
}

impl Drop for ExtensionProcess {
    fn drop(&mut self) {
        self.process.shutdown();
    }
}

fn spawn_supervised_child(options: &SpawnOptions) -> Result<(ChildIo, ProcessHandle), String> {
    let mut child = Command::new(&options.connect.resolved_path)
        .current_dir(&options.cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // The child's diagnostics stream through verbatim; the wire
        // never parses stderr.
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn()
        .map_err(|error| {
            format!(
                "failed to spawn extension {}: {error}",
                options.connect.resolved_path
            )
        })?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let process = ProcessHandle::supervise(child, options.shutdown_grace);
    let (Some(stdin), Some(stdout)) = (stdin, stdout) else {
        process.shutdown();
        return Err("the extension child exposes no piped stdio".to_owned());
    };
    Ok((
        ChildIo {
            stdout,
            stdin: Some(stdin),
        },
        process,
    ))
}

impl ExtensionProcess {
    async fn spawn(
        options: SpawnOptions,
        lifecycle: Option<&RuntimeLifecycle>,
    ) -> Result<Self, SpawnError> {
        verify_install_receipt(Path::new(&options.connect.resolved_path))?;
        let (io, process) = if let Some(lifecycle) = lifecycle {
            lifecycle
                .admit_process(|| {
                    let (io, process) = spawn_supervised_child(&options)?;
                    Ok(((io, process.clone()), process))
                })
                .map_err(SpawnError::new)?
        } else {
            spawn_supervised_child(&options).map_err(SpawnError::new)?
        };
        let mut guard = PendingProcess(Some(process.clone()));
        let mut session = match timeout(
            options.handshake_timeout,
            HostSession::connect(io, options.connect),
        )
        .await
        {
            Ok(Ok(session)) => session,
            Ok(Err(error)) => return Err(SpawnError::new(error.message().to_string())),
            Err(_) => {
                return Err(SpawnError::new(format!(
                    "the extension did not complete its handshake within {}ms",
                    options.handshake_timeout.as_millis()
                )));
            }
        };
        let providers = session.take_provider_registrations();
        guard.0.take();
        Ok(Self {
            process,
            session,
            providers,
        })
    }

    fn extension(&self) -> Arc<Extension> {
        self.session.extension()
    }

    fn take_providers(&mut self) -> Vec<PendingProviderRegistration> {
        std::mem::take(&mut self.providers)
    }

    /// Close stdin (the child sees end of stream), wait out the grace, then
    /// kill through the independent supervisor. Drop also initiates supervised
    /// shutdown.
    async fn shutdown(&self) {
        self.process.shutdown();
        let close = self.session.close();
        let finished = self.process.finished();
        tokio::pin!(close);
        tokio::pin!(finished);
        let mut closed = false;
        loop {
            tokio::select! {
                _ = &mut finished => break,
                _ = &mut close, if !closed => closed = true,
            }
        }
    }
}

/// Verify an installed package's receipt before spawning its extension.
///
/// Discovery walks up from the entry binary: the nearest ancestor holding
/// `pi-package-install.json` is the package root an install wrote. A path
/// with no such ancestor is an explicit local path and loads in place
/// without a receipt. A receipt fails closed when it does not parse, records
/// no protocol version, records a different version, or its per-file sha256
/// map no longer matches the tree.
fn verify_install_receipt(extension_path: &Path) -> Result<(), SpawnError> {
    verify_install_receipt_for(extension_path, EXTENSION_PROTOCOL_VERSION)
}

fn verify_install_receipt_for(
    extension_path: &Path,
    expected_version: u64,
) -> Result<(), SpawnError> {
    let Some(root) = install_root(extension_path) else {
        return Ok(());
    };
    let receipt_path = root.join(INSTALL_RECEIPT_FILE);
    let content = std::fs::read_to_string(&receipt_path).map_err(|error| {
        SpawnError::new(format!(
            "failed to read the install receipt at {}: {error}",
            receipt_path.display()
        ))
    })?;
    let value: serde_json::Value = serde_json::from_str(&content).map_err(|error| {
        SpawnError::new(format!(
            "the install receipt at {} is not JSON: {error}",
            receipt_path.display()
        ))
    })?;
    let receipt = InstallReceipt::from_value(&value).map_err(|error| {
        SpawnError::new(format!(
            "the install receipt at {} is invalid: {}",
            receipt_path.display(),
            error
        ))
    })?;
    let recorded = receipt.protocol_version.ok_or_else(|| {
        SpawnError::new(format!(
            "the install receipt at {} records no extension protocol version",
            receipt_path.display()
        ))
    })?;
    if recorded != expected_version {
        return Err(SpawnError::new(format!(
            "the install receipt records extension protocol version {recorded}, the host speaks {expected_version}"
        )));
    }
    let actual = hash_package_files(&root);
    for (relative, digest) in &receipt.files {
        match actual.get(relative) {
            None => {
                return Err(SpawnError::new(format!(
                    "installed extension file is missing: {relative}"
                )));
            }
            Some(found) if found != digest => {
                return Err(SpawnError::new(format!(
                    "installed extension file changed since install: {relative}"
                )));
            }
            Some(_) => {}
        }
    }
    if let Some(relative) = actual
        .keys()
        .find(|relative| !receipt.files.contains_key(*relative))
    {
        return Err(SpawnError::new(format!(
            "installed extension carries a file the receipt does not list: {relative}"
        )));
    }
    Ok(())
}

/// The nearest ancestor of the entry binary holding an install receipt.
fn install_root(extension_path: &Path) -> Option<PathBuf> {
    let mut current = extension_path.parent()?;
    loop {
        if current.join(INSTALL_RECEIPT_FILE).is_file() {
            return Some(current.to_path_buf());
        }
        current = current.parent()?;
    }
}

/// The loader-owned session cache, one live child per resolved path.
pub struct ExtensionLoader {
    backend: NativeExtensionBackend,
    lifecycle: Option<RuntimeLifecycle>,
    context: SharedContext,
    listener: Arc<Mutex<RelaySlot>>,
    #[cfg(test)]
    pending_notify: Arc<tokio::sync::Notify>,
    cache: Mutex<Cache>,
    handshake_timeout: Duration,
    shutdown_grace: Duration,
}

#[derive(Default)]
struct RelaySlot {
    listener: Option<ErrorListener>,
    pending: Vec<(String, ExtensionError)>,
}

#[derive(Default)]
struct Cache {
    cwd: Option<String>,
    sessions: HashMap<String, CachedSession>,
}

struct CachedSession {
    path: String,
    process: CachedProcess,
}

/// Backend selection is explicit; the production default remains v1.
#[derive(Clone, Debug, Default)]
pub enum NativeExtensionBackend {
    /// Existing production host and receipt version.
    #[default]
    V1,
    /// Inactive lifecycle host, owned before initial resource loading.
    InactiveV2(super::v2::NativeHostClient),
}

enum CachedProcess {
    V1(Box<ExtensionProcess>),
    V2 {
        endpoint: super::v2::transport::Endpoint,
        extension: Arc<Extension>,
    },
}

struct PendingNative(Option<super::v2::transport::Endpoint>);

impl Drop for PendingNative {
    fn drop(&mut self) {
        if let Some(endpoint) = &self.0 {
            endpoint.shutdown();
        }
    }
}

impl CachedProcess {
    fn extension(&self) -> Arc<Extension> {
        match self {
            Self::V1(process) => process.extension(),
            Self::V2 { extension, .. } => extension.clone(),
        }
    }

    fn take_providers(&mut self) -> Vec<PendingProviderRegistration> {
        match self {
            Self::V1(process) => process.take_providers(),
            Self::V2 { .. } => Vec::new(),
        }
    }
}

impl Drop for CachedProcess {
    fn drop(&mut self) {
        if let Self::V2 { endpoint, .. } = self {
            endpoint.retire();
        }
    }
}

impl fmt::Debug for ExtensionLoader {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sessions = lock(&self.cache).sessions.len();
        formatter
            .debug_struct("ExtensionLoader")
            .field("sessions", &sessions)
            .finish_non_exhaustive()
    }
}

impl Default for ExtensionLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtensionLoader {
    pub(crate) fn belongs_to(&self, lifecycle: &RuntimeLifecycle) -> bool {
        match &self.backend {
            NativeExtensionBackend::V1 => self
                .lifecycle
                .as_ref()
                .is_none_or(|attached| attached.same_runtime(lifecycle)),
            NativeExtensionBackend::InactiveV2(client) => client.belongs_to(lifecycle),
        }
    }

    /// The empty cache with no bound context and no error listener.
    #[must_use]
    pub fn new() -> Self {
        Self::with_backend(NativeExtensionBackend::V1)
    }

    /// Installed children must carry receipts matching the selected backend's wire version.
    #[must_use]
    pub fn with_backend(backend: NativeExtensionBackend) -> Self {
        Self {
            backend,
            lifecycle: None,
            context: SharedContext::default(),
            listener: Arc::new(Mutex::new(RelaySlot::default())),
            #[cfg(test)]
            pending_notify: Arc::new(tokio::sync::Notify::new()),
            cache: Mutex::new(Cache::default()),
            handshake_timeout: HANDSHAKE_TIMEOUT,
            shutdown_grace: SHUTDOWN_GRACE,
        }
    }

    pub(crate) fn with_backend_for_lifecycle(
        backend: NativeExtensionBackend,
        lifecycle: RuntimeLifecycle,
    ) -> Self {
        Self {
            lifecycle: Some(lifecycle),
            ..Self::with_backend(backend)
        }
    }

    /// Load the requested paths, spawning what the cache lacks.
    ///
    /// Provider registrations queue once, into the runtime of the pass that
    /// spawned the session: a later pass reuses the same session and the
    /// loader hands it the pre-trust runtime.
    pub async fn load(
        &self,
        paths: &[String],
        cwd: &str,
        runtime: Option<ExtensionRuntime>,
    ) -> ExtensionLoadResult {
        let runtime = runtime.unwrap_or_default();
        let resolved_cwd = resolve_default(cwd);
        let entries: Vec<(String, String)> = paths
            .iter()
            .map(|path| {
                (
                    path.clone(),
                    resolve_extension_load_path(path, &resolved_cwd),
                )
            })
            .collect();

        let (retired, cwd_changed) = {
            let mut cache = lock(&self.cache);
            if cache.cwd.as_deref() == Some(resolved_cwd.as_str()) {
                drop(cache);
                (Vec::new(), false)
            } else {
                cache.cwd = Some(resolved_cwd.clone());
                let sessions = cache.sessions.drain().map(|(_, session)| session).collect();
                drop(cache);
                (sessions, true)
            }
        };
        self.retire(retired).await;
        if cwd_changed {
            lock(&self.listener).pending.clear();
        }

        let mut failures: HashMap<String, String> = HashMap::new();
        for (path, resolved) in &entries {
            if lock(&self.cache).sessions.contains_key(resolved) {
                continue;
            }
            match self.spawn(path, resolved, &resolved_cwd).await {
                Ok(mut process) => {
                    for registration in process.take_providers() {
                        runtime.register_provider(registration);
                    }
                    lock(&self.cache).sessions.insert(
                        resolved.clone(),
                        CachedSession {
                            path: path.clone(),
                            process,
                        },
                    );
                }
                Err(error) => {
                    failures.insert(resolved.clone(), error.message().to_string());
                }
            }
        }

        let mut extensions = Vec::new();
        let mut errors = Vec::new();
        let cache = lock(&self.cache);
        for (path, resolved) in &entries {
            if let Some(cached) = cache.sessions.get(resolved) {
                let record = cached.process.extension();
                extensions.push(ExtensionEntry {
                    path: cached.path.clone(),
                    resolved_path: resolved.clone(),
                    hidden: false,
                    source_info: Some(record.source_info.clone()),
                    record: Some(record),
                });
            } else {
                errors.push(ExtensionLoadError {
                    path: path.clone(),
                    error: failures
                        .get(resolved)
                        .cloned()
                        .unwrap_or_else(|| "the extension did not load".to_string()),
                });
            }
        }
        ExtensionLoadResult {
            extensions,
            errors,
            runtime,
        }
    }

    /// Shut down every cached session and drop the cached cwd, the reload
    /// boundary.
    pub async fn invalidate(&self) {
        self.retire({
            let mut cache = lock(&self.cache);
            cache.cwd = None;
            let sessions = std::mem::take(&mut cache.sessions).into_values().collect();
            drop(cache);
            sessions
        })
        .await;
        lock(&self.listener).pending.clear();
    }

    /// Shut down the sessions whose paths left the final set.
    pub async fn retain(&self, paths: &[String], cwd: &str) {
        let resolved_cwd = resolve_default(cwd);
        let wanted: HashSet<String> = paths
            .iter()
            .map(|path| resolve_extension_load_path(path, &resolved_cwd))
            .collect();
        let (retired, same_cwd) = {
            let mut cache = lock(&self.cache);
            if cache.cwd.as_deref() == Some(resolved_cwd.as_str()) {
                let sessions = cache
                    .sessions
                    .extract_if(|resolved, _| !wanted.contains(resolved))
                    .map(|(_, session)| session)
                    .collect();
                drop(cache);
                (sessions, true)
            } else {
                drop(cache);
                (Vec::new(), false)
            }
        };
        self.retire(retired).await;
        if same_cwd {
            lock(&self.listener)
                .pending
                .retain(|(resolved, _)| wanted.contains(resolved));
        }
    }

    /// Bind the running session's context and dispatch-error listener; the
    /// spawned sessions read both through the shared slots.
    pub fn bind(&self, context: HandlerContext, listener: Option<ExtensionErrorListener>) {
        *lock(&self.context) = Some(context);
        let pending = {
            let mut slot = lock(&self.listener);
            slot.listener.clone_from(&listener);
            if listener.is_some() {
                std::mem::take(&mut slot.pending)
            } else {
                Vec::new()
            }
        };
        if let Some(listener) = listener {
            for (_, error) in pending {
                listener(&error);
            }
        }
    }

    /// The relay the spawned sessions report through: whatever listener the
    /// owning runner binds, or nothing before it exists.
    fn relay(&self) -> ErrorListener {
        let slot = Arc::clone(&self.listener);
        Arc::new(move |error: &ExtensionError| {
            let listener = lock(&slot).listener.clone();
            if let Some(listener) = listener {
                listener(error);
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn pending_diagnostic_paths(&self) -> (Vec<String>, Arc<tokio::sync::Notify>) {
        let paths = lock(&self.listener)
            .pending
            .iter()
            .map(|(resolved, _)| resolved.clone())
            .collect();
        (paths, Arc::clone(&self.pending_notify))
    }

    fn transport_reporter(&self, resolved: String) -> super::v2::transport::TransportErrorSink {
        let slot = Arc::clone(&self.listener);
        #[cfg(test)]
        let pending_notify = Arc::clone(&self.pending_notify);
        Arc::new(move |error: ExtensionError| {
            let listener = {
                let mut guard = lock(&slot);
                let existing = guard.listener.clone();
                if existing.is_none() {
                    guard.pending.push((resolved.clone(), error));
                    drop(guard);
                    #[cfg(test)]
                    pending_notify.notify_waiters();
                    return;
                }
                drop(guard);
                existing
            };
            if let Some(listener) = listener {
                listener(&error);
            }
        })
    }

    async fn spawn(
        &self,
        path: &str,
        resolved: &str,
        cwd: &str,
    ) -> Result<CachedProcess, SpawnError> {
        if let NativeExtensionBackend::InactiveV2(client) = &self.backend {
            verify_install_receipt_for(Path::new(resolved), super::v2::PROTOCOL_VERSION)?;
            let (endpoint, connection) = client
                .attach(resolved, cwd)
                .await
                .map_err(SpawnError::new)?;
            let mut guard = PendingNative(Some(endpoint.clone()));
            let declarations = match timeout(self.handshake_timeout, endpoint.declarations()).await
            {
                Ok(Ok(declarations)) => declarations,
                Ok(Err(error)) => {
                    endpoint.shutdown();
                    return Err(SpawnError::new(format!("native handshake failed: {error}")));
                }
                Err(_) => {
                    endpoint.shutdown();
                    return Err(SpawnError::new(format!(
                        "native handshake failed: the extension did not complete its handshake within {}ms",
                        self.handshake_timeout.as_millis()
                    )));
                }
            };
            let extension = match super::v2::transport::binding::bind(
                path,
                resolved,
                &endpoint,
                &connection,
                declarations,
                &self.relay(),
            ) {
                Ok(extension) => extension,
                Err(error) => {
                    endpoint.shutdown();
                    return Err(SpawnError::new(error));
                }
            };
            endpoint.bind_error_reporter(
                path.to_owned(),
                self.transport_reporter(resolved.to_owned()),
            );
            guard.0.take();
            return Ok(CachedProcess::V2 {
                endpoint,
                extension,
            });
        }
        let mut options = SpawnOptions::new(
            cwd.to_string(),
            HostConnectOptions {
                path: path.to_string(),
                resolved_path: resolved.to_string(),
                source_info: create_synthetic_source_info(
                    resolved,
                    &SyntheticSourceOptions {
                        source: "extension".to_string(),
                        ..SyntheticSourceOptions::default()
                    },
                ),
                context: Arc::clone(&self.context),
                error_listener: Some(self.relay()),
            },
        );
        options.handshake_timeout = self.handshake_timeout;
        options.shutdown_grace = self.shutdown_grace;
        ExtensionProcess::spawn(options, self.lifecycle.as_ref())
            .await
            .map(Box::new)
            .map(CachedProcess::V1)
    }

    async fn retire(&self, sessions: Vec<CachedSession>) {
        futures_util::future::join_all(sessions.into_iter().map(|cached| async move {
            match &cached.process {
                CachedProcess::V1(process) => process.shutdown().await,
                CachedProcess::V2 { endpoint, .. } => endpoint.retire(),
            }
        }))
        .await;
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
