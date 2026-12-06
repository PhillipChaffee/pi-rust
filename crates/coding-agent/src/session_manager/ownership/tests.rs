#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "Fixture failures must fail the test"
)]

use super::*;

fn cell() -> Arc<SessionManagerCell> {
    Arc::new(SessionManagerCell::new(
        SessionManager::in_memory(Some("/unusual/session/cwd"), None, None).expect("manager"),
        RuntimeTerminal::new(),
    ))
}

#[test]
fn host_access_is_unavailable_until_matching_lease_adopts() {
    let cell = cell();
    let original_id = cell
        .with(|manager| manager.session_id().to_owned())
        .expect("host read");
    let (lease, mut manager) = cell.checkout().expect("checkout");
    assert_eq!(cell.with(|_| ()), Err(ManagerAccessError::CheckedOut));
    assert_eq!(
        cell.with_mut(|_| panic!("rejected mutation")),
        Err(ManagerAccessError::CheckedOut)
    );
    assert!(matches!(
        cell.checkout(),
        Err(ManagerAccessError::CheckedOut)
    ));
    let forged = SessionManagerLease {
        cell: Arc::clone(&cell),
        token: Arc::new(()),
        settled: false,
    };
    let other = SessionManager::in_memory(Some("/other"), None, None).expect("other manager");
    assert_eq!(
        forged.adopt(other),
        Err(ManagerAccessError::OwnershipInterrupted)
    );
    assert_eq!(cell.with(|_| ()), Err(ManagerAccessError::CheckedOut));
    manager.append_session_info("from setup").expect("name");
    lease.adopt(manager).expect("adopt");
    assert_eq!(
        cell.with(|manager| manager.session_id().to_owned()),
        Ok(original_id)
    );
    assert_eq!(
        cell.with(SessionManager::get_session_name),
        Ok(Some("from setup".to_owned()))
    );
}

#[test]
fn dropped_lease_marks_ownership_interrupted() {
    let cell = cell();
    let unrelated = self::cell();
    let terminal = cell.terminal.clone();
    let (lease, _manager) = cell.checkout().expect("checkout");
    drop(lease);
    assert_eq!(
        cell.with(|_| ()),
        Err(ManagerAccessError::OwnershipInterrupted)
    );
    assert_eq!(
        cell.with_mut(|_| panic!("rejected mutation")),
        Err(ManagerAccessError::OwnershipInterrupted)
    );
    assert!(matches!(
        cell.checkout(),
        Err(ManagerAccessError::OwnershipInterrupted)
    ));
    assert_eq!(unrelated.with(|_| ()), Ok(()));
    let notices = terminal.subscribe();
    assert!(matches!(
        *notices.borrow(),
        crate::core::runtime_terminal::RuntimeNoticeState::Stopping(
            crate::core::runtime_terminal::RuntimeStopReason::ManagerOwnershipInterrupted
        )
    ));
}

#[test]
fn checkout_and_adoption_preserve_unusual_partial_state() {
    let cell = cell();
    cell.with_mut(|manager| {
        manager.append_custom_entry(
            "before-setup",
            Some(serde_json::json!({"nested": [false, null]})),
        )
    })
    .expect("available")
    .expect("entry");
    let (lease, mut manager) = cell.checkout().expect("checkout");
    let entry = manager
        .append_custom_entry("partial", Some(serde_json::json!({"value": "kept"})))
        .expect("entry");
    manager
        .append_label_change(&entry, Some("partial-label"))
        .expect("label");
    manager.reset_leaf();
    let expected = serde_json::to_value(manager.entries()).expect("entries");
    lease.adopt(manager).expect("adopt");
    let (actual, cwd, leaf) = cell
        .with(|manager| {
            (
                serde_json::to_value(manager.entries()).expect("entries"),
                manager.cwd().to_owned(),
                manager.get_leaf_id().map(str::to_owned),
            )
        })
        .expect("available");
    assert_eq!(actual, expected);
    assert_eq!(cwd, "/unusual/session/cwd");
    assert_eq!(leaf, None);
}
