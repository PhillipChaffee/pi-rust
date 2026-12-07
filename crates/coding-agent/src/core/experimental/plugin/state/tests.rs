use super::*;
use serde_json::json;

fn buffer(value: Value) -> Result<StateEdit> {
    Ok(StateEdit {
        shadow: Tracker::new(to_chord(value)?),
        commands: Vec::new(),
    })
}

#[test]
fn edits_replay_nested_array_and_object_changes_in_order() -> Result<()> {
    let initial = json!({"items": [1, 2, 3], "old": true});
    let mut edit = buffer(initial.clone())?;
    let items = [PathSegment::Field("items".into())];
    edit.set(&[items[0].clone(), PathSegment::Index(1)], 20)?;
    edit.splice(&items, 1, 1, vec![7, 8])?;
    edit.set_length(&items, 3)?;
    edit.delete(&[PathSegment::Field("old".into())])?;
    let expected = json!({"items": [1, 7, 8]});
    assert_eq!(from_chord(edit.shadow.value())?, expected);
    let mut authoritative = Tracker::new(to_chord(initial)?);
    PreparedEdit {
        commands: edit.commands,
    }
    .replay(&mut authoritative)?;
    assert_eq!(from_chord(authoritative.value())?, expected);
    let mut replacement = buffer(expected)?;
    replacement.set(&[], json!([null, false, "text", 1.5]))?;
    let diagnostic = format!("{replacement:?}");
    assert!(diagnostic.contains("commands: 1"));
    assert!(!diagnostic.contains("text"));
    PreparedEdit {
        commands: replacement.commands,
    }
    .replay(&mut authoritative)?;
    assert_eq!(
        from_chord(authoritative.value())?,
        json!([null, false, "text", 1.5])
    );
    Ok(())
}

#[test]
fn failed_edits_do_not_enter_the_replay_log_or_change_the_shadow() -> Result<()> {
    let initial = json!({"array": [1], "scalar": 2});
    let mut edit = buffer(initial.clone())?;
    assert!(edit.delete(&[]).is_err());
    assert!(
        edit.delete(&[PathSegment::Field("array".into()), PathSegment::Index(0)])
            .is_err()
    );
    assert!(
        edit.set(
            &[PathSegment::Field("missing".into()), PathSegment::Index(0)],
            3
        )
        .is_err()
    );
    assert!(
        edit.set(
            &[PathSegment::Field("array".into()), PathSegment::Index(3)],
            3
        )
        .is_err()
    );
    assert!(
        edit.splice(&[PathSegment::Field("scalar".into())], 0, 0, vec![1])
            .is_err()
    );
    assert_eq!(
        edit.set_length(&[PathSegment::Field("scalar".into())], 2),
        Err(PluginError::Codec("length runs on an array".into()))
    );
    assert!(edit.set(&[], 9_007_199_254_740_992_u64).is_err());
    assert!(edit.commands.is_empty());
    assert_eq!(from_chord(edit.shadow.value())?, initial);
    Ok(())
}

#[test]
fn length_growth_fills_nulls_and_replays_without_holes() -> Result<()> {
    let initial = json!({"array": [1]});
    let path = [PathSegment::Field("array".into())];
    let mut edit = buffer(initial.clone())?;
    edit.set_length(&path, 3)?;
    edit.set_length(&path, 3)?;
    let expected = json!({"array": [1, null, null]});
    assert_eq!(from_chord(edit.shadow.value())?, expected);
    let mut authoritative = Tracker::new(to_chord(initial)?);
    PreparedEdit {
        commands: edit.commands,
    }
    .replay(&mut authoritative)?;
    assert_eq!(from_chord(authoritative.value())?, expected);
    assert_eq!(
        from_chord(
            &pi_chord::delta::apply_immutable(
                Some(to_chord(json!({"array": [1]}))?),
                &authoritative.flush(),
            )
            .map_err(codec)?
        )?,
        expected
    );
    Ok(())
}

#[test]
fn every_delta_shape_round_trips_without_changing_paths_or_values() -> Result<()> {
    let path = vec![
        wire::Segment::Field("items".into()),
        wire::Segment::Index(1),
    ];
    let deltas = vec![
        wire::Delta::Replace {
            value: json!({"a": [null, true, 1.5]}),
        },
        wire::Delta::Set {
            path: path.clone(),
            value: json!("set"),
        },
        wire::Delta::Delete { path: path.clone() },
        wire::Delta::Append {
            path: path.clone(),
            suffix: "suffix".into(),
        },
        wire::Delta::Truncate {
            path: path.clone(),
            count: 2,
        },
        wire::Delta::Splice {
            path,
            index: 1,
            remove: 2,
            items: vec![json!(false), json!({"nested": []})],
        },
    ];
    assert_eq!(encode_ops(decode_ops(deltas.clone())?)?, deltas);
    for delta in [
        wire::Delta::Replace {
            value: json!(9_007_199_254_740_992_u64),
        },
        wire::Delta::Set {
            path: Vec::new(),
            value: json!(-9_007_199_254_740_992_i64),
        },
        wire::Delta::Splice {
            path: Vec::new(),
            index: 0,
            remove: 0,
            items: vec![json!(9_007_199_254_740_992_u64)],
        },
    ] {
        assert!(matches!(
            decode_ops(vec![delta]),
            Err(PluginError::Codec(_))
        ));
    }
    Ok(())
}

#[test]
fn producer_preserves_safe_json_and_rejects_unsafe_nested_integers() -> Result<()> {
    let value = json!({"safe": [9_007_199_254_740_991_u64, -9_007_199_254_740_991_i64, 0.25]});
    let producer = Producer::new(value.clone())?;
    assert_eq!(producer.read_only().read()?, value);
    assert!(matches!(producer.source.bound(), Err(PluginError::Retired)));
    let owner = wire::Owner::Facet {
        facet: wire::FacetId(1),
    };
    producer.source.attach(owner, wire::SourceId(2))?;
    assert_eq!(producer.source.bound()?, (owner, wire::SourceId(2)));
    assert!(matches!(
        producer.source.attach(owner, wire::SourceId(3)),
        Err(PluginError::Invalid(_))
    ));
    assert_eq!(
        producer.source.snapshot()?.ops,
        vec![wire::Delta::Replace { value }]
    );
    assert!(matches!(
        Producer::new(json!({"unsafe": [9_007_199_254_740_992_u64]})),
        Err(PluginError::Codec(_))
    ));
    Ok(())
}
