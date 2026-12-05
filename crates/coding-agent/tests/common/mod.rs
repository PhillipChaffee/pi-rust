//! Shared fixtures for the coding-agent config suites.

#![expect(
    unreachable_pub,
    reason = "the fixture module is compiled into every integration test binary as a private module"
)]

use pi_coding_agent::config::EnvLookup;

/// The model-layer fixtures the #121 suites share. `allow` rather than
/// `expect` because every test binary recompiles this module and consumes
/// only the helpers its own suite drives.
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod agent_session;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod compaction;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod extension_regressions;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod extensions;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod extensions_examples;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod interactive;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod model_layer;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod rpc;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod sdk_fixture;
#[allow(
    unused,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub mod sse_loopback;

/// A map-backed [`EnvLookup`], the injected environment the `_with`
/// variants read in place of `process.env`.
#[allow(
    dead_code,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub fn env_with(entries: &[(&str, &str)]) -> EnvLookup {
    let owned: Vec<(String, String)> = entries
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect();
    Box::new(move |key| {
        owned
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.clone())
    })
}

/// An environment with no entries, the lookup for the fallback branches.
#[allow(
    dead_code,
    reason = "each test binary recompiles the fixture module and consumes only the helpers its suite drives"
)]
pub fn empty_env() -> EnvLookup {
    Box::new(|_| None)
}
