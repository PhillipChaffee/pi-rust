# Sharing pi-rust builds between GitHub runners

## Recommendation

Use the stock Mr Boxington action with a private Cloudflare R2 **Standard**
bucket for a coverage pilot. Use GitHub's built-in cache instead if a managed
archive fits the included quota and is faster end to end. Do not provision a
cache server just to try shared storage.

## Evidence and limits

The [coverage trial](https://github.com/PhillipChaffee/pi-rust/actions/runs/47480422652)
hit all 439 test units on the second build on **one runner**. Build time was
8m06s cold and 47.2s warm. Tests ran both times. The export contained 923
actions and 4,349 objects (25.8 GiB); exporting and compressing took 8m29s
and produced 5,693,195,390 bytes. No remote transfer was measured.

The [v2.0.0 remote protocol](https://github.com/jdx/mr-boxington/blob/v2.0.0/docs/remote-cache.md)
fetches individual objects into the local store. It prefetches predicted actions
and uploads newly completed work on trusted builds. S3-compatible buckets
do **not** negotiate compression, request batching, or blob packs. Neither
the archive size nor the local warm time predicts remote performance. The
[v1.8.1 action](https://github.com/jdx/mr-boxington-action/tree/v1.8.1)
also has a separate GitHub `target` mode; the export timing was not a benchmark
of that default mode.

## Cost model, USD

Assume **30 GB of average billable storage**, not 30 GB uploaded per run.
For R2, the estimate assumes the account's free tier is otherwise available.
Input churn, retention, and monthly operations determine the actual bill.

| Backend | Cost and tradeoff |
| --- | --- |
| [Cloudflare R2 Standard](https://developers.cloudflare.com/r2/pricing/) | 10 GB-month free, then $0.015/GB-month. 30 GB is $0.30/month in storage; 100 GB is $1.35. Internet egress is free. Monthly allowances: 1M Class A and 10M Class B requests; overages are $4.50 and $0.36 per million respectively, rounded to billing units. |
| [GitHub Actions cache](https://docs.github.com/en/billing/concepts/product-billing/github-actions) | 10 GB included per repository; excess storage costs $0.07/GB-month if enabled. 30 GB **total repo usage** averages $1.40/month above the allowance. Could cost zero if it fits. No service credentials. Archive turnover and transfer time matter more than the price difference. |
| [Backblaze B2](https://www.backblaze.com/cloud-storage/pricing) | $6.95/TB-month. Free egress up to 3× average storage, then $0.01/GB to ordinary clients. At 30 GB stored and 400 GB downloaded, egress alone would be $3.10/month. Cheaper storage per byte than R2, but a poor trade for repeated large downloads to hosted runners. Compatibility was not tested. |
| [AWS S3 Standard](https://aws.amazon.com/s3/pricing/) | US East storage starts at $0.023/GB-month, plus requests. Internet downloads beyond the shared free allowance are billable. Native GitHub OIDC is useful if AWS is already the team's credential boundary. |

The sample 400 GB is an illustration (20 restores × 20 GB), not measured
traffic. The [repository's workflow runs](https://github.com/PhillipChaffee/pi-rust/actions/workflows/ci.yml)
included 23 `CI` runs created November 5 through December 4, 2026 UTC,
excluding reruns as separate workflow runs. The 4,349 object count in the
export is not the number of requests per remote build.

## Pilot

1. Configure `jdx/mr-boxington-action` at the tested commit
   `03efec5a4a796908e6d590288858f9781069173b`, mbx `2.0.0`. Set
   `backend: remote`, `remote-url: s3://<bucket>/mbx`,
   `namespace: pi-rust/coverage` and `cache-links: true`. Set
   `MBX_REMOTE_S3_ENDPOINT=https://<account>.r2.cloudflarestorage.com` and
   `MBX_REMOTE_S3_REGION=auto`. Run the existing instrumented Cargo job through
   mbx, keeping the tested local retention and normal coverage cleanup.
2. Seed on a protected `main` **push**. Use a bucket-scoped write credential
   restricted to that trusted job by a GitHub environment with branch
   restrictions. Give same-repo PRs a separate read-only credential. Run forks
   without the private remote if they lack credentials. Do not expose a writer
   to PR code. The [mbx write policy](https://github.com/jdx/mr-boxington/blob/v2.0.0/docs/remote-cache.md#read-and-write-policy)
   also makes scheduled and manually dispatched runs read-only. A PR-only
   change can reuse published work but cannot warm the shared store for its
   next revision. GitHub's native backend has a PR-scoped write option if that
   turns out to matter.
3. Record `MBX_SUMMARY=full` on the seed, an unchanged fresh runner, and a
   fresh runner with a leaf edit. Compare to the existing CI on the same tree.
   Check link hits, bytes actually downloaded/uploaded, upload drain time,
   end-to-end CI time, tests and coverage. Compare bucket metrics for request
   counts and stored bytes. Apply the result to other compile jobs only if the
   round trip beats rebuilding. Hygiene scans without compile work need no bucket.
4. Monitor retained bytes before setting an [R2 expiration policy](https://developers.cloudflare.com/r2/buckets/object-lifecycles/).
   Age-based expiry also drops still-useful objects. If bandwidth dominates,
   compare GitHub `target` mode before operating the [cache server](https://github.com/jdx/mr-boxington/blob/v2.0.0/docs/cache-server.md)
   for compressed, batched transfers.
