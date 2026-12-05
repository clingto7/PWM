# Issue #40 read-only acceptance preflight

## Unattended RGB end-to-end driver

`run_e2e.py` runs single-image (#34), multi-image (#32 plus #33), and video
(#35) routes independently, followed by checked #36 SAM2 object inference and
#37 EdenLive. Each route entry in `run_e2e.example.json` supplies its RGB
observation directory and semantic action file. Configure already installed
runtime and EdenLive Python executables, an existing SAM2 weights directory,
and pinned resolved EdenLive YAML and prompt files. The driver downloads or
installs nothing and does not select a GPU. It resolves the object RGB frame
from that route's stage-chain observation directory and scene anchor evidence,
and checks its recorded hash against both the scene evidence and source
observation manifest before #36. Supply existing `edenlive_pythonpath_source`,
`edenlive_pythonpath_nvdiffrast`, and `pwm_physics_site_packages` directories;
the first two form the EdenLive `PYTHONPATH`, and the third is exported as
`PWM_PHYSICS_SITE_PACKAGES` for the EdenLive subprocess and its checker.

```sh
python3 experiments/acceptance/run_e2e.py run --config CONFIG.json --output OUTPUT
python3 experiments/acceptance/run_e2e.py check OUTPUT
```

The output root must be absent or empty. A run writes `manifest.json` even
when routes fail, preserving completed stage outputs and recording each
failure so later routes still run. The manifest records the source revision
and hashes the configured SAM2 weights directory, EdenLive configuration,
inputs, and source files with their resolved paths. It also stores read-only
A800 resource snapshots before and after each SAM2/EdenLive stage, and at each
route failure. Snapshots include GPU count, per-GPU total/used memory and
utilization, compute jobs, shared filesystem capacity/free bytes, and the
assigned directory size. Probe commands use argument arrays, have a 10-second
timeout, and do not select or reserve GPUs. Missing `nvidia-smi` or any other
required resource probe is recorded as `unavailable`; the read-only `check`
command then reports `passed: false` for acceptance evidence.

The read-only `check` command verifies input, source, and stage output hashes,
then reruns the recorded stage checkers. Successful stage artifacts are
evidence of checker validity, not claims that uninspected model behavior is
acceptable.

`harness.py` checks the existing single-image (#34), multi-image (#32 with
separate #33 controller), and video (#35) routes independently. Each row
requires its own pipeline output, semantic action file, #36 object output,
and #37 V2V output. Paths in the config are relative to the config file.
The checker re-runs the stage checkers, compares scene and action hashes,
and reports behavior evidence, trusted extent, elapsed time, and verified
model-video bytes. It writes no files.

Copy `config.example.json` and fill each path with an **unedited** run from
RGB input. The `pipeline` path points to the root output of its route. The
`controller` path is required only for the multi-image row. Freeze a numeric
elapsed threshold against an actual development sample by placing its SHA-256
in `thresholds.frozen_from_sha256`; the example contains no claimed threshold.

Optionally set `held_out_capture` to the full capture root. After the route's
pipeline checker passes, the harness runs `heldout.py` on that route's inferred
scene and the source `manifest.json` named by its stage-chain
`inputs.observation_directory` (single: `scene-chain/chain.json`; multi:
`chain.json`; video: `reconstruction/chain.json`). The manifest path is derived
from the checked pipeline output and cannot be supplied independently in the
config. The scorer reads held-out RGB and private diagnostics only during
evaluation. **Held-out truth and diagnostics are never passed to inference.**
Per-input metrics and the scorer's input/evidence SHA-256 values appear under
`held_out_evaluation`, separately from the pipeline stage results.
The scorer verifies every held-out RGB frame and source RGB frame, aligns the
engine route to the inferred scene at the recorded anchor camera pose, and uses
the captured initial camera height to express Doom units in the scene's
eye-height scale. It measures supported-route fraction, doorway sample
passability, and fixed-column containment/collision for every route. This is a
Doom-specific geometry diagnostic; it does not measure general world
reconstruction or movable-body physics.

Landmark applicability is a frozen, explicit per-route policy in
`thresholds.json` (`values.landmark_applicability`). Set each of `single`,
`multi`, and `video` to `true` when doorway and column checks apply, or `false`
when that route's trusted extent does not claim those landmarks. All three
values must be booleans. A non-applicable route is still scored and must meet its own minimum supported-route
fraction from `values.minimum_supported_route_fraction` (an exact map for all
three routes, each value in `[0, 1]`); its landmark measurements remain in the
report, but do not gate it. Every applicable route must meet the doorway
passability minimum and pass full doorway and column checks. Set
`minimum_landmark_routes` to an integer from 1 to 3; at least that many routes
must be declared applicable, and every declared route must pass. This keeps
landmark checks in aggregate while allowing a single-image route to have a
smaller trusted extent. Missing or malformed policy, per-route thresholds, or frozen
development-sample hash fails closed. The row reports landmark applicability,
observed pass/fail, and policy satisfaction separately, so a satisfied waiver
is not presented as an observed landmark pass. The example leaves values null and makes
no acceptance claim.

```sh
python3 experiments/acceptance/harness.py evaluate --config CONFIG.json
python3 experiments/acceptance/harness.py review-queue --config CONFIG.json
python3 -m unittest discover -s experiments/acceptance -p 'test_*.py' -v
```

The review queue contains only model-generated video that passes the #37
checker and matches its saved hash. A human must review it against the action
script; no automatic pass is possible.

Set `e2e_manifest` to the `manifest.json` from one `run_e2e.py run` output
covering all three routes. The evaluator reruns `run_e2e.py check`, requires
all routes and stages to be complete, and binds the report to the manifest
hash. It separately confirms that each route's source manifest and every RGB
frame still match the recorded hashes. A per-route path assembled from
independent or manually edited runs cannot satisfy this gate.
Configured pipeline, controller, object, V2V, and action paths in the
preflight matrix must resolve to the exact same-run stage outputs and hashed
action inputs. The recorded `code_revision` is checked by matching every
runner source hash against that Git revision, so later commits do not break
valid evidence when the relevant source remains unchanged.

The gate derives unattended status from the exact route stage sequence,
successful stage checkers, and saved output hashes. It requires valid before
and after resource snapshots around each model stage, including GPU inventory,
active jobs, shared filesystem, and the assigned directory. Missing telemetry
is a hard failure. Stage timing, revision, SAM2 inference, and EdenLive model
evidence are checked against the outputs. The human review record must bind
each route's generated video hash and action script hash. Review records can
be added after review; they cannot make a changed video pass.

`passed: true` is emitted only when every per-input check passes, thresholds
are frozen against the configured development sample, development RGB frame
hashes are disjoint from every held-out RGB frame hash, and the complete
unattended manifest and hash-bound human review are valid. Missing real model runs, resource evidence, fresh
held-out evidence, or review remain fail-closed as `status: incomplete`.
The development sample must be a JSON object with a `frames` array of unique
`sha256` entries; opaque sample files cannot establish held-out independence.

## DA3 artifact observations

`da3.py` provides a read-only check for the separate metric-depth DA3 route.
It rechecks the scene, first-person replay, and neutral RGB proxy, then records
supported scripted positions, observed static contacts, and jump/landing
transitions. A checked DA3 object replay can be supplied for contact-linked
object displacement. The evaluator binds all supplied stages to the same
scene and action script; changed intermediates fail their deterministic checks.

```sh
python3 -m experiments.acceptance.da3 SCENE_RUN REPLAY_RUN PROXY_RUN \
  [--object-replay-run OBJECT_REPLAY_RUN]
```

For the newer checked multiview object proxy replay, opt in with
`--multiview-object-replay-run`. The adapter reruns that replay's checker,
requires its scene and action hashes to match the supplied DA3 scene and
first-person replay, and reports its proxy, association, proposal, RGB, and
action hashes. It measures horizontal displacement on steps with a recorded
player/object contact, idle-step displacement, and static-scene contact steps.
Only one object replay mode may be supplied in a single invocation.

```sh
python3 -m experiments.acceptance.da3 SCENE_RUN REPLAY_RUN PROXY_RUN \
  --multiview-object-replay-run MULTIVIEW_OBJECT_REPLAY_RUN
```

Optionally include checked moving-object RGB frames. This mode requires the
multiview object replay above; it reruns the frame renderer checker, verifies
the render's scene, replay, and proxy hashes and proxy path against that replay,
and reports the checked frame count.

```sh
python3 -m experiments.acceptance.da3 SCENE_RUN REPLAY_RUN PROXY_RUN \
  --multiview-object-replay-run MULTIVIEW_OBJECT_REPLAY_RUN \
  --multiview-object-frames-run MULTIVIEW_OBJECT_FRAMES_RUN
```

This command reports observations and abstentions. It is not the #40 gate.
DA3 scenes currently lack independently labeled doorway/column landmarks, and
no checked transform binds #31 Doom held-out coordinates to the DA3 grid.

## Standalone DA3 Doom held-out geometry diagnostic

`da3_heldout.py` evaluates a checked DA3 multiview scene against either the
Doom `survey` or `object_survey` source route and the independent `held_out`
route. It rechecks
the scene and observation runs, authenticates the source RGB manifest and
frames, checks selected source tic/file/hash records against the full
matching `observations/multi` or `observations/object_multi` capture manifest,
and verifies the held-out RGB
manifest against the full engine route and the capture WAD hash. Engine state
and private doorway/column coordinates are opened only by this evaluation
command; they are never inputs to DA3 inference or scene construction.

The evaluator derives DA3 camera centers from prediction extrinsics, maps them
through the scene floor plane and basis, then fits a proper 2D similarity from
selected source route camera XY only. Calibration is considered sound only
when RMS residual is at most two DA3 floor cells and maximum residual is at
most five floor cells; otherwise evaluation is invalid and held-out geometry
metrics are omitted. The fixed transform is applied to
held-out route samples and private landmarks. It reports calibration RMS,
maximum residual, spread and scale, supported and observed route fractions,
doorway coverage/passability, and column trusted-extent/obstacle status.
Unobserved geometry stays explicitly unobserved. `valid` indicates complete,
hash-bound evidence and a usable source calibration; `metric_pass` remains
null until a separate acceptance policy supplies thresholds.

```sh
python3 experiments/acceptance/da3_heldout.py \
  path/to/checked-da3-scene-run path/to/checked-da3-observation-run \
  path/to/object-multiview-rgb/manifest.json path/to/full-doom-capture
```

This is a standalone diagnostic and is not wired into `run_da3.py`.

## Unattended DA3 route evidence

`run_da3.py` drives the existing single-image, sparse multiview, or FFV1 video
DA3 chain from its RGB input and one semantic action file. It checks the route
output before running the read-only DA3 acceptance adapter, then records stage
status, timing, input paths, revision, and artifact hashes. Its `check` command
rechecks the source route, hashes, and acceptance record without writing files.

```sh
python3 -m experiments.acceptance.run_da3 multi \
  path/to/rgb-observation path/to/actions.json path/to/da3-weights \
  path/to/empty-output --device cpu --sam2-weights path/to/sam2.1-hiera-large
python3 -m experiments.acceptance.run_da3 check path/to/output
```

The multi route requires an explicit SAM2.1 Hiera Large weights directory via
`--sam2-weights`. It generates and checks SAM2 frame proposals, DA3 multiview
association, object-excluding scene geometry, the object proxy, object replay,
and rendered object frames before evaluating acceptance. The runner binds the
object replay and frame paths as relative paths inside its output directory;
`check` rejects paths that escape that directory or differ from the generated
stage locations. The former `--multiview-object-replay` and
`--multiview-object-frames` options are rejected: the unattended route generates
these artifacts itself. Use `single` or `video` in place of `multi` for the
other input contracts. The runner does not call V2V, so its completion status
covers the checked DA3 and multiview object stages only.
Caller-supplied held-out diagnostics therefore remain unobserved, even if they
claim an engine source. Doom also supplies no movable-object physics truth.
