# Checked facet preparation

Issue [#230](https://github.com/PhillipChaffee/pi-rust/issues/230) implements
generic preparation and publication support for
[ADR 0011](../adr/0011-native-chord-plugin-contract.md). It does not execute
plugins, define their protocol, or supply a product SDK. The upstream behavior
pin is `60e7e76bd7ea25cad1dd6f3f1ce0d18814a42759`.

## Usage

An asynchronous loader resolves its callbacks and initial snapshots first. It
then gives chord an ordered `FacetPlan`. `FacetDef::planned` checks that plan
and returns a synchronous, fallible, claim-once setup:

```rust,ignore
let scope = FacetScope::new(child_domain.clone());
let input = scope.incoming_state(child_snapshot, report_error)?;
let mut implementation = ServiceImplementation::new();
implementation.state("status", input.source());
let facet = FacetDef::planned("plugin.status", scope, FacetPlan::new(vec![
    Declaration::Provide { service: status, implementation },
    Declaration::Use { slot: UseSlot(0), service: commands },
    Declaration::Own(child_lease),
    Declaration::Activate(Box::new(move |runtime| {
        let bridge = bridge.clone();
        boxed(async move {
            bridge.activate(runtime.service(UseSlot(0))?).await
        })
    })),
]))?;
```

The adapter retains `input` and calls `accept(&StatePublication, &Context)`.
Consumers receive only its `PublishedState`. Normal Rust facets use
`FacetDef { id, setup: FacetSetup::new(callback) }`; every setup returns
`Result<(), ChordError>`. The kernel propagates that result and disposes partially
prepared records.
If replay fails before reaching an owned cleanup declaration, that cleanup still
transfers to the failed record for asynchronous disposal. Before checked
construction succeeds, the loader retains its startup cleanup guard: synchronous
validation cannot await disposal of a rejected input plan.

`FacetSetup` distinguishes reusable callbacks from shared, claim-once checked
plans. Until replay, the checked setup owns the entire plan, including its scope,
`Own` resources, and `Deactivate` callbacks; cloning does not duplicate ownership.
When an earlier setup or replacement-shape check fails, the kernel claims each
remaining checked plan into a cleanup-only runtime record. This transfer attaches
its scope and registers only `Own` and `Deactivate`, in declaration order. It runs
neither ordinary setup callbacks nor the other declarations. These records join
the same awaited reverse-order failure disposal as attempted records, including
scope retirement, cleanup-error aggregation, and reload's cleanup-failure abort
rule. A consumed plan cannot replay or clean up twice, even through a clone.

Submission transfers cleanup responsibility at every host API boundary, including
identity and lifecycle preflight rejection. Kernel construction is asynchronous:
invalid initial IDs transfer checked plans to cleanup-only records before returning
an error. Reload does the same for every rejected submitted vector. An active host
reserves its reload phase before awaiting preflight cleanup and retains the existing
cleanup-failure abort policy. Rejection while another operation owns the lifecycle
disposes only the submitted records: it neither changes that phase nor aborts the
host. Already-claimed clones transfer nothing and cannot retire their live owner.
Ordinary callbacks never run to discover cleanup. Callers await these operations;
there is no asynchronous drop or implicit runtime.

The plan covers singleton and keyed provisions, requirements, observations,
incoming and local setup state, owned resources, activation, and teardown.
`FacetRuntime` exposes only declared service/state slots and active resource
operations: incoming/local state creation, ownership, keyed spawn, and exact
instance close. It cannot add graph edges or setup hooks.
Checked observation callbacks also receive this runtime: initial observation
delivery precedes activation hooks, so domain grants cannot wait for a hook to
save the runtime handle.

## Selected shape

| Candidate | Benefit | Cost and decision |
| --- | --- | --- |
| Ordered typed plan | One inspectable declaration representation | Selected; replay delegates to the existing environment |
| Executable recipe plus inventory and receipts | Ordinary setup calls remain explicit | Rejected; three representations need an equivalence check |

Both candidates contributed the unified fallible setup contract, scoped
publication ownership, exact-instance close, and fallible subscription snapshots.
Checking and replay live together in `facets/preparation.rs`. No independent
provider index, scheduler, or graph is introduced.

A keyed declaration includes an `InstanceContract`: the kernel must know whether
an edge carries raw objects before activation creates its first instance. Every
spawn checks that shape. Slots are typed table keys, not
process or protocol identifiers; sparse keys are allowed. Unknown runtime slot
lookups fail explicitly. Callback bodies themselves are trusted Rust, not
inspectable child declarations.

## Ownership and ordering

- Execution domains compare object identity. `DomainValue` is explicitly
  domain-confined; ordinary host `with_value` rejects it. A matching runtime
  grant can resolve the actual local object or an adapter's private binding.
  Such a binding is not a cross-process object implementation. A cross-domain
  raw-value edge fails graph validation before activation. Actual method/state
  adapters may cross domains, including for services excluded from the remote
  catalogue.
- Each facet has a separate revocation scope, even when facets share a child
  domain. Each keyed instance claims its incoming publications by exact owner
  identity. Sharing a source between independently retiring owners fails.
  Closing an instance revokes its input before detaching provider listeners.
  Reusing its key cannot make an old close handle close the successor.
- `PublishedState` seals local producers and incoming replicas behind one source
  interface. Incoming state has no tracker, mutation API, or host publication
  counter. Both replica paths share strict sequence/application checks. Invalid
  operations do not advance the source; duplicate, skipped, or overflowing
  sequences clear it and require a fresh hydrated source.
- Accepted batches reach provider listeners unchanged, before value listeners.
  Listeners run outside incoming-state borrows. Reentrant reads are allowed;
  recursive publication is rejected to preserve delivery order. Delivery failure
  does not roll back a revision or retry effects.
- Subscription bases retain the producer sequence. The initial base is retained;
  after updates a complete `Replace` base is derived without becoming a
  publication. Snapshot failure precedes provider structural changes and events.
- Retained direct members retain their original source. Retained facade members
  retain stable replica slots and follow replacements.

Candidates activate through live old service slots. Replacement-domain checks
run against both the combined candidate/live records and the candidate-to-live
staging edges before candidate activation. Replacing both endpoints does not
authorize a new child to read an old child's raw object during staging.
Cutover revokes replaced publication scopes before listener detachment and
disposes old records in reverse dependency order. It does not revoke ordinary
in-process teardown access early. Candidate cleanup and post-cutover failures
retain the kernel's existing affected-host abort rules.

## Verification boundary

`crates/chord/tests/preparation.rs` exercises malformed plans, the full resource
vocabulary, mixed cycles and activation order, domain grants, publication batches
and ordering, retained sources/facades, exact keyed retirement, staged reads,
reverse retirement, and surviving sibling scopes. Existing suites retain their
behavior. Runtime tests and coverage run only in CI; local check, format, and
clippy results are not runtime evidence.
