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

```sh
python3 experiments/acceptance/harness.py evaluate --config CONFIG.json
python3 experiments/acceptance/harness.py review-queue --config CONFIG.json
python3 -m unittest discover -s experiments/acceptance -p 'test_*.py' -v
```

The review queue contains only model-generated video that passes the #37
checker and matches its saved hash. A human must review it against the action
script; no automatic pass is possible. The current Doom capture does not
provide an independently verified held-out doorway/column and geometry
threshold contract, so this tool always reports `status: incomplete` and
`passed: false`. A full #40 acceptance run still requires that contract,
real #36/#37 model outputs, measured thresholds, and human review.
