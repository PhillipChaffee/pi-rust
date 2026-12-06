use super::*;
use crate::experimental::plugin::LocalValue;

#[test]
fn authoring_diagnostics_name_contracts_without_serializing_captured_values() -> Result<()> {
    let secret = "private-state-and-closure-data";
    let mut service = ServiceBuilder::singleton("fixture.diagnostics")?;
    let state = service.state::<String>("state")?;
    let service = service.finish()?;
    let keyed = ServiceBuilder::keyed("fixture.diagnostic-keyed")?.finish()?;
    let facet = FacetDefinition::new("fixture.diagnostics.facet", move |setup| {
        let producer = setup.local_state(secret.to_owned())?;
        let retained = producer.read_only();
        let second_reader = retained.clone();
        assert_eq!(retained.read()?, second_reader.read()?);
        assert!(!format!("{producer:?} {retained:?}").contains(secret));
        let requirement = setup.use_service(&service)?;
        let spawner = setup.provide_many(&keyed)?;
        assert!(format!("{requirement:?}").contains("fixture.diagnostics"));
        assert!(format!("{spawner:?}").contains("fixture.diagnostic-keyed"));
        let mut implementation = service.implementation();
        implementation.state(&state, retained)?;
        let diagnostic = format!("{setup:?} {implementation:?}");
        assert!(diagnostic.contains("state"));
        assert!(!diagnostic.contains(secret));
        setup.provide(&service, implementation)
    });
    let diagnostic = format!("{facet:?}");
    assert!(diagnostic.contains("fixture.diagnostics.facet"));
    assert!(!diagnostic.contains(secret));
    Recorded::default().record(vec![facet])
}

#[test]
fn authoring_rejects_invalid_names_and_duplicate_member_kinds() -> Result<()> {
    for name in ["", "$reserved", &"x".repeat(257)] {
        assert!(ServiceBuilder::singleton(name).is_err());
        assert!(PluginDefinition::new(name, "release", "bridge").is_err());
        assert!(PluginDefinition::new("plugin", name, "bridge").is_err());
        assert!(PluginDefinition::new("plugin", "release", name).is_err());
        assert!(definition(FacetDefinition::new(name, |_| Ok(()))).is_err());
    }
    let mut builder = ServiceBuilder::singleton(&"x".repeat(256))?;
    builder.method::<(), Data<bool>>("shared")?;
    assert!(builder.state::<bool>("shared").is_err());
    assert!(builder.method::<(), Data<bool>>("shared").is_err());
    assert!(builder.local_value::<bool>("local").is_err());
    let mut local = ServiceBuilder::singleton("fixture.local-authoring")?.local();
    local.local_value::<bool>("shared")?;
    assert!(local.local_value::<bool>("shared").is_err());
    for index in 0..=wire::LIMIT {
        local.state::<bool>(&format!("member-{index}"))?;
    }
    assert!(matches!(local.finish(), Err(PluginError::Limit)));
    Ok(())
}

#[test]
fn implementations_refuse_foreign_and_duplicate_descriptors_without_losing_members() -> Result<()> {
    let mut builder = ServiceBuilder::singleton("fixture.implementation")?.local();
    let method = builder.method::<(), Data<bool>>("method")?;
    let state = builder.state::<u32>("state")?;
    let local = builder.local_value::<String>("local")?;
    let service = builder.finish()?;
    let (foreign_service, foreign_method) =
        singleton_method::<(), Data<bool>>("fixture.implementation", "method")?;
    let mut implementation = service.implementation();
    assert!(implementation.validate().is_err());
    assert!(
        implementation
            .method(&foreign_method, |_, ()| Box::pin(async { Ok(Data(false)) }))
            .is_err()
    );
    implementation.method(&method.clone(), |_, ()| Box::pin(async { Ok(Data(true)) }))?;
    assert!(
        implementation
            .method(&method, |_, ()| Box::pin(async { Ok(Data(false)) }))
            .is_err()
    );
    let producer = Producer::new(1_u32)?;
    implementation.state(&state.clone(), producer.read_only())?;
    assert!(implementation.state(&state, producer.read_only()).is_err());
    let value = LocalValue::new("retained".to_owned());
    implementation.local_value(&local.clone(), value.clone())?;
    assert!(implementation.local_value(&local, value).is_err());
    implementation.validate()?;
    assert!(foreign_service.implementation().validate().is_err());
    Ok(())
}

#[test]
fn entries_refuse_duplicates_invalid_facets_and_oversized_plans() -> Result<()> {
    let package = || PluginDefinition::new("fixture.entries", "release", "bridge");
    assert!(
        package()?
            .entry(PluginEntry::Session, Vec::new())?
            .entry(PluginEntry::Session, Vec::new())
            .is_err()
    );
    assert!(
        package()?
            .entry(
                PluginEntry::Session,
                vec![
                    FacetDefinition::new("same", |_| Ok(())),
                    FacetDefinition::new("same", |_| Ok(())),
                ]
            )
            .is_err()
    );
    assert!(matches!(
        package()?.entry(
            PluginEntry::Session,
            (0..=wire::LIMIT)
                .map(|n| FacetDefinition::new(&format!("facet-{n}"), |_| Ok(())))
                .collect()
        ),
        Err(PluginError::Limit)
    ));
    let definition = package()?
        .entry(PluginEntry::Session, Vec::new())?
        .entry(PluginEntry::Presentation, Vec::new())?;
    assert_eq!(definition.entries.len(), 2);
    Ok(())
}

#[test]
fn setup_refuses_foreign_incomplete_duplicate_and_unattached_provisions() -> Result<()> {
    let (service, method) = singleton_method::<(), Data<bool>>("fixture.authoring", "run")?;
    let other = ServiceBuilder::singleton("fixture.other-authoring")?.finish()?;
    let keyed = ServiceBuilder::keyed("fixture.authoring-keyed")?.finish()?;
    let mut states = ServiceBuilder::singleton("fixture.unattached")?;
    let state = states.state::<u32>("state")?;
    let states = states.finish()?;
    let facet = FacetDefinition::new("fixture.authoring.facet", move |setup| {
        assert!(setup.provide(&service, other.implementation()).is_err());
        assert!(setup.provide(&service, service.implementation()).is_err());
        let producer = Producer::new(0_u32)?;
        let mut implementation = states.implementation();
        implementation.state(&state, producer.read_only())?;
        assert!(matches!(
            setup.provide(&states, implementation),
            Err(PluginError::Retired)
        ));
        provide_method(setup, &service, &method, |_, ()| {
            Box::pin(async { Ok(Data(true)) })
        })?;
        assert!(setup.provide(&service, service.implementation()).is_err());
        setup.provide_many(&keyed)?;
        assert!(setup.provide_many(&keyed).is_err());
        let attached = setup.state(producer.clone())?;
        assert!(setup.state(producer).is_err());
        assert_eq!(attached.read_only().read()?, 0);
        Ok(())
    });
    let mut recorded = Recorded::default();
    recorded.record(vec![facet])?;
    assert_eq!(recorded.plans[0].declarations.len(), 3);
    Ok(())
}

#[test]
fn setup_refuses_inconsistent_contracts_and_cross_facet_state() -> Result<()> {
    let singleton = ServiceBuilder::singleton("fixture.conflict")?.finish()?;
    let keyed = ServiceBuilder::keyed("fixture.conflict")?.finish()?;
    let facet = FacetDefinition::new("fixture.conflict.facet", move |setup| {
        setup.use_service(&singleton)?;
        setup.provide_many(&keyed)?;
        Ok(())
    });
    assert!(matches!(
        Recorded::default().record(vec![facet]),
        Err(PluginError::Invalid(_))
    ));
    let producer = Producer::new(5_u32)?;
    let second = producer.clone();
    let mut service = ServiceBuilder::singleton("fixture.foreign-state")?;
    let state = service.state::<u32>("state")?;
    let service = service.finish()?;
    let first = FacetDefinition::new("first", move |setup| {
        setup.state(producer.clone())?;
        Ok(())
    });
    let last = FacetDefinition::new("last", move |setup| {
        let mut implementation = service.implementation();
        implementation.state(&state, second.read_only())?;
        setup.provide(&service, implementation)
    });
    assert!(matches!(
        Recorded::default().record(vec![first, last]),
        Err(PluginError::Invalid(_))
    ));
    Ok(())
}

#[test]
fn setup_capacity_refuses_additional_declarations_and_identifier_overflow() -> Result<()> {
    let service = ServiceBuilder::singleton("fixture.capacity")?.finish()?;
    let facet = FacetDefinition::new("fixture.capacity.facet", move |setup| {
        for _ in 0..wire::LIMIT {
            setup.use_service(&service)?;
        }
        assert!(matches!(
            setup.use_service(&service),
            Err(PluginError::Limit)
        ));
        assert!(matches!(
            setup.provide(&service, service.implementation()),
            Err(PluginError::Limit)
        ));
        Ok(())
    });
    let mut recorded = Recorded::default();
    recorded.record(vec![facet])?;
    assert_eq!(recorded.plans[0].declarations.len(), wire::LIMIT);
    recorded.next = u64::MAX;
    assert!(matches!(recorded.fresh(), Err(PluginError::Limit)));
    Ok(())
}
