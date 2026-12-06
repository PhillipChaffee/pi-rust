#[derive(Clone)]
struct Run<const N: usize> {
    first: [u64; N],
    last: [u64; N],
    stride: Option<[u64; N]>,
}

/// Exact identity tuples, compressed without admitting gaps between issued identities.
#[derive(Clone)]
pub(super) struct History<const N: usize>(Vec<Run<N>>);

impl<const N: usize> Default for History<N> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<const N: usize> History<N> {
    pub(super) fn insert(&mut self, value: [u64; N]) -> bool {
        if self.contains(value) {
            return false;
        }
        if let Some(run) = self.0.last_mut() {
            let mut delta = [0; N];
            let increasing = delta.iter_mut().enumerate().all(|(index, delta)| {
                value[index]
                    .checked_sub(run.last[index])
                    .is_some_and(|difference| {
                        *delta = difference;
                        true
                    })
            });
            if increasing && run.stride.is_none_or(|stride| stride == delta) {
                run.stride = Some(delta);
                run.last = value;
                return true;
            }
        }
        self.0.push(Run {
            first: value,
            last: value,
            stride: None,
        });
        true
    }

    pub(super) fn contains(&self, value: [u64; N]) -> bool {
        self.0.iter().any(|run| {
            let Some(stride) = run.stride else {
                return run.first == value;
            };
            let mut position = None;
            for index in 0..N {
                if value[index] < run.first[index] || value[index] > run.last[index] {
                    return false;
                }
                let delta = value[index] - run.first[index];
                if stride[index] == 0 {
                    if delta != 0 {
                        return false;
                    }
                } else {
                    if !delta.is_multiple_of(stride[index]) {
                        return false;
                    }
                    let offset = delta / stride[index];
                    if position.is_some_and(|position| position != offset) {
                        return false;
                    }
                    position = Some(offset);
                }
            }
            true
        })
    }

    pub(super) fn contains_at(&self, index: usize, value: u64) -> bool {
        self.0.iter().any(|run| {
            if value < run.first[index] || value > run.last[index] {
                return false;
            }
            run.stride.is_none_or(|stride| {
                stride[index] == 0 || (value - run.first[index]).is_multiple_of(stride[index])
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::History;

    #[test]
    fn compressed_history_keeps_exact_correlations_and_gaps() {
        let mut history = History::default();
        for value in [[2, 9], [4, 12], [6, 15], [1, 3], [8, 15]] {
            assert!(history.insert(value));
            assert!(!history.insert(value));
            assert!(history.contains(value));
        }
        assert!(!history.contains([3, 10]));
        assert!(!history.contains([2, 12]));
        assert!(!history.contains_at(0, 5));
        assert!(history.contains_at(1, 12));
        assert!(!history.contains_at(1, 10));
    }

    #[test]
    fn stable_identity_can_span_fresh_leases() {
        let mut history = History::default();
        for lease in 1..10_000 {
            assert!(history.insert([7, lease]));
        }
        assert_eq!(history.0.len(), 1);
        assert!(history.contains([7, 5_000]));
        assert!(!history.contains([8, 5_000]));
        assert!(!history.contains([7, 10_000]));
    }

    #[test]
    fn settled_request_history_preserves_exact_cancellation_and_parent_identity() -> Result<()> {
        let mut conversation = Conversation::new();
        let owner = Owner::Facet {
            facet: wire::FacetId(1),
        };
        conversation.authority.generation = Some(Generation(1));
        conversation
            .authority
            .host_calls
            .entry(owner)
            .or_default()
            .insert([5, 12]);
        conversation
            .authority
            .host_calls
            .entry(owner)
            .or_default()
            .insert([7, 14]);
        conversation.authority.child_requests.insert([10]);
        conversation.authority.child_requests.insert([12]);
        let request = Request {
            issuer: Issuer::Host,
            id: RequestId(5),
        };
        conversation.cancel(Generation(1), request, owner, CancellationId(12))?;
        assert!(
            conversation
                .cancel(Generation(1), request, owner, CancellationId(14))
                .is_err()
        );
        assert!(
            conversation
                .cancel(
                    Generation(1),
                    request,
                    Owner::Facet {
                        facet: wire::FacetId(2)
                    },
                    CancellationId(12)
                )
                .is_err()
        );
        assert!(conversation.authority.known_request(request));
        assert!(!conversation.authority.known_request(Request {
            issuer: Issuer::Host,
            id: RequestId(6)
        }));
        assert!(conversation.authority.known_request(Request {
            issuer: Issuer::Child,
            id: RequestId(10)
        }));
        assert!(!conversation.authority.known_request(Request {
            issuer: Issuer::Child,
            id: RequestId(11)
        }));
        Ok(())
    }

    #[test]
    fn released_lease_history_rejects_replay_and_changed_callback_signature() -> Result<()> {
        let owner = Owner::Facet {
            facet: wire::FacetId(1),
        };
        let mut authority = Authority::default();
        authority.owners.insert(owner, Life::Active);
        let mut offer = Offer {
            owner,
            capability: Capability {
                issuer: Issuer::Host,
                callback: CallbackId(50),
                lease: LeaseId(100),
            },
            args: Layout::Tuple(Vec::new()),
            result: Layout::Data,
        };
        Conversation::import_offers(&mut authority, owner, &[offer.clone()], Issuer::Host)?;
        for lease in authority.leases.values_mut() {
            lease.state = LeaseState::Released;
        }
        authority.reclaim_leases();
        assert!(authority.released(owner, &offer.capability));
        assert!(
            Conversation::import_offers(
                &mut authority.clone(),
                owner,
                &[offer.clone()],
                Issuer::Host
            )
            .is_err()
        );
        offer.capability.lease = LeaseId(101);
        let mut changed = offer.clone();
        changed.result = Layout::Tuple(Vec::new());
        assert!(
            Conversation::import_offers(&mut authority.clone(), owner, &[changed], Issuer::Host)
                .is_err()
        );
        Conversation::import_offers(&mut authority, owner, &[offer], Issuer::Host)?;
        Ok(())
    }
}
