//! External consumers can compose sealed typed payloads without importing the private codec.

use pi_coding_agent::experimental::plugin::{
    Arguments, Callback, Data, FacetDefinition, LocalValue, NativePayload, PluginDefinition,
    PluginEntry, Presence, Producer, ServiceBuilder,
};
use serde_json::Value;

const fn payload<P: NativePayload>() {}
const fn arguments<A: Arguments>() {}

#[test]
fn external_typed_plugin_authoring() -> Result<(), Box<dyn std::error::Error>> {
    payload::<Presence<Data<Value>>>();
    payload::<Vec<Option<Callback<(Data<String>,), Data<bool>>>>>();
    arguments::<(Data<String>, Callback<(), Presence<Data<Value>>>)>();
    let mut builder = ServiceBuilder::singleton("external.example")?.local();
    let echo = builder.method::<(Data<String>,), Data<String>>("echo")?;
    let state = builder.state::<Value>("state")?;
    let object = builder.local_value::<std::cell::Cell<u32>>("object")?;
    let service = builder.finish()?;
    let facet = FacetDefinition::new("external.facet", move |setup| {
        let source = setup.state(Producer::new(serde_json::json!({"ready": true}))?)?;
        let mut implementation = service.implementation();
        implementation.method(&echo, |_, (value,)| Box::pin(async move { Ok(value) }))?;
        implementation.state(&state, source.read_only())?;
        implementation.local_value(&object, LocalValue::new(std::cell::Cell::new(0)))?;
        setup.provide(&service, implementation)?;
        Ok(())
    });
    let _definition = PluginDefinition::new("external.plugin", "release-1", "bridge-1")?
        .entry(PluginEntry::Session, vec![facet])?;
    Ok(())
}
