#![expect(clippy::expect_used, reason = "fixture failures must panic the test")]

use std::path::Path;

use nix::errno::Errno;
use nix::sys::signal::kill;
use nix::sys::wait::{WaitPidFlag, waitpid};
use nix::unistd::Pid;

use super::super::RequestId;
use super::*;

pub(super) struct Application {
    pub(super) begin:
        Box<dyn Fn(ApplicationRequest) -> LocalFuture<'static, ApplicationCompletion>>,
}

impl LocalApplication for Application {
    fn begin(&self, request: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion> {
        (self.begin)(request)
    }
}

pub(super) struct MessageApplication {
    pub(super) application: Application,
    pub(super) message:
        Box<dyn Fn(RequestContext, AwaitedMessage) -> LocalFuture<'static, CallbackOutcome>>,
}

impl LocalApplication for MessageApplication {
    fn begin(&self, request: ApplicationRequest) -> LocalFuture<'_, ApplicationCompletion> {
        self.application.begin(request)
    }

    fn messages(&self) -> Option<&dyn LocalMessageApplication> {
        Some(self)
    }
}

impl LocalMessageApplication for MessageApplication {
    fn begin_message(
        &self,
        context: RequestContext,
        message: AwaitedMessage,
    ) -> LocalFuture<'_, CallbackOutcome> {
        (self.message)(context, message)
    }
}

pub(super) fn quiet() -> Application {
    Application {
        begin: Box::new(|_| Box::pin(std::future::pending())),
    }
}

pub(super) fn call(value: u64) -> CallId {
    CallId::new(value).expect("call")
}

pub(super) fn request(value: u64) -> RequestId {
    RequestId::new(value).expect("request")
}

pub(super) fn generation(value: u64) -> Generation {
    Generation::new(value).expect("generation")
}

pub(super) fn access(value: u64, epoch: u64) -> Access {
    Access {
        call: call(value),
        scope: ScopeId::Dispatch(call(value)),
        generation: generation(epoch),
    }
}

pub(super) fn owner(value: u64, id: u64) -> RequestKey {
    RequestKey {
        scope: ScopeId::Dispatch(call(value)),
        request: request(id),
    }
}

pub(super) fn complete(value: u64, result: Value) -> Frame {
    Frame::DispatchComplete {
        call: call(value),
        result,
        outcome: CallbackOutcome::Ok,
    }
}

pub(super) fn raw_frame(value: &Value) -> Vec<u8> {
    let payload = pi_protocol::encode_cbor(
        &super::super::super::json_to_cbor(value),
        &pi_protocol::CborOptions::default(),
    )
    .expect("raw CBOR payload");
    pi_protocol::encode_frame(&payload).expect("raw length-prefixed frame")
}

pub(super) fn snapshot(cwd: &str) -> ContextSnapshot {
    ContextSnapshot {
        cwd: cwd.into(),
        model: None,
        thinking_level: None,
        session_id: None,
        session_file: None,
    }
}

pub(super) async fn ready_command(endpoint: &Endpoint, name: &str) -> DispatchTicket {
    endpoint.ready().await.expect("ready");
    endpoint
        .command(name.into(), String::new())
        .await
        .expect("command")
}

pub(super) async fn command_result(endpoint: &Endpoint, name: &str) -> DispatchResult {
    ready_command(endpoint, name)
        .await
        .result()
        .await
        .expect("result")
}

pub(super) async fn read_pid_file(path: &Path) -> i32 {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Ok(text) = std::fs::read_to_string(path)
                && let Ok(pid) = text.parse()
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("peer pid barrier")
}

pub(super) fn assert_pid_reaped(pid: i32) {
    let pid = Pid::from_raw(pid);
    assert_eq!(kill(pid, None), Err(Errno::ESRCH));
    assert_eq!(waitpid(pid, Some(WaitPidFlag::WNOHANG)), Err(Errno::ECHILD));
}

pub(super) async fn wait_for_pid_exit(pid: i32) {
    let pid = Pid::from_raw(pid);
    tokio::time::timeout(Duration::from_secs(30), async {
        while !matches!(kill(pid, None), Err(Errno::ESRCH)) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("child process exit");
}

pub(super) async fn wait_for_pid_reaped(pid: i32) {
    let pid = Pid::from_raw(pid);
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if matches!(kill(pid, None), Err(Errno::ESRCH))
                && matches!(waitpid(pid, Some(WaitPidFlag::WNOHANG)), Err(Errno::ECHILD))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("independent supervisor must kill and reap rejected child");
}
