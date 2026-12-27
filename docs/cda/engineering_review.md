# Engineering review of `002b097`

**Hold pilot authorization and release sign-off at this snapshot.** I used
committed files, disposable synthetic panels and CPU-only toy jobs. I did
not inspect live runs, invoke Luna, send watchdog events or test a GPU.
These findings establish gaps in the checks. They do not establish that
any real data were damaged or that a gate passed.

## Before launching or resuming a pilot

* [Authority](../../src/liteworld/campaign/authority.py#L100) validates
  expected rows and ordered branches, rejects an incorrect horizon, and
  hashes the shards. [Pilot startup](../../src/liteworld/campaign/pilot.py#L328)
  rejects a missing marker or empty qualification list. But a synthetic
  `verified.json` containing only `{"n":0}` plus a separate gate listing
  `fixed` reached mocked acquisition. Independently reconstruct the 80
  expected shards (640 rows), compare design, distribution, physics and
  all digests, revalidate the panel and recompute the gate. Require the
  first qualifying bank in fixed, shaped, duration order. A successful
  authority process alone can mean zero qualifying banks.
* [Fit input](../../src/liteworld/campaign/pilot.py#L37) globs files and
  accepted the same wrong horizon. Verify exact membership and hashes
  again at fit time (384/320/256/384 rows for splits 104–107), and bind
  reused weights to inputs, bank, learner, seed and fit settings. Preserve
  the actual split descriptors. Sorted JSON changes the family index order
  from force/actuator/payload/friction to actuator/force/friction/payload.
  The main pilot queue defaults to four workers and has no retries.
  Explicitly cap workers for a shared host.
* [Early force](../../src/liteworld/campaign/early_force.py#L49) skips
  existing shards on retry. Recheck all 160 rows per split at probe 82
  before using them.

## Before unattended retries

Toy checks confirmed same-directory monitor exclusion, the shared Luna
lock, one retry with a fresh checkpoint, and no retry without a checkpoint
or after `runner_lost`. Attempt locks are local to a queue. GPU and Luna
locks are shared within a checkout. Two exceptions need safeguards.

* [Retry logic](../../src/liteworld/campaign/watchdog.py#L492) retried a
  simulated `runner_missing` with a fresh timestamp. Separate monitor
  directories can target the same outputs. Require one writer per output
  root across attempts, confirmed child exit and a valid checkpoint.
  Progress is written even before new shards exist.
* [The runner](../../src/liteworld/campaign/watchdog.py#L286) rereads the
  plan. A changed toy command ran even though monitor restart rejected the
  changed digest. Check the approved digest at dispatch and use immutable
  plan and code revisions. Carry the original deadline into every phase.

## Before publishing

Both historical ancestors passed. All 45 additions since `a0d3fdb` have
Git mode `100644`. The repository credential patterns and a home-path
check flagged none of 58 changed file versions. No new upstream weights,
meshes or raw run directories were tracked. Retain the [upstream notices](../THIRD_PARTY.md)
and keep local receipts and credentials private. The repository specifies
no license for the project's own artifacts.

The [release audit](../../scripts/cda_release_audit.py#L45) failed because
`results/cda/authority_replay.sha256` is absent. The ZIP, authority and
timing report inputs, and `paper/cda_v0.tex` are also absent. Before
release, inspect the ZIP for exactly the approved JSON basenames and
payloads, verify its digest against the intended relative path and rerun
the audit and documented build. The audit skips binary content checks.
Use a fresh staging directory because [archive creation](../../scripts/cda_archive.py#L20)
left a ZIP after a synthetic digest failure.
