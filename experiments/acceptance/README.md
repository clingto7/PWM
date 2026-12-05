# Issue #40 read-only acceptance preflight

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
engine route to the inferred scene at the recorded anchor camera pose, and
uses the captured initial camera height to express Doom units in the scene's
eye-height scale. This is a Doom-specific geometry diagnostic; it does not
measure general world reconstruction or movable-body physics.

`held_out_doorway_and_column` requires a valid score, full doorway sample
passability, and the fixed column inside trusted extent and blocked by a wall.
`held_out_geometry_thresholds` additionally requires both geometry thresholds
to be numeric values in `[0, 1]`, frozen against the configured development
sample, and met by the scorer metrics. The example thresholds remain null; no
acceptance value is assumed.

```sh
python3 experiments/acceptance/harness.py evaluate --config CONFIG.json
python3 experiments/acceptance/harness.py review-queue --config CONFIG.json
python3 -m unittest discover -s experiments/acceptance -p 'test_*.py' -v
```

The review queue contains only model-generated video that passes the #37
checker and matches its saved hash. A human must review it against the action
script; no automatic pass is possible. This preflight continues to report
`status: incomplete` and `passed: false`: held-out scoring supplies evidence
for geometry checks but does not confirm all #40 requirements. Full acceptance
still requires the complete acceptance contract, real #36/#37 model outputs,
frozen measured thresholds, and human review.
