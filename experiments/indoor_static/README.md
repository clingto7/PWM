# RGB indoor static scene baseline (issue #32)

This is the bounded indoor scene tracer bullet for issues #32–#34. It consumes
only a `pwm.rgb-observation.v1` directory, including its RGB files and camera FOV.
It does not read the sibling `diagnostics` directory, source WAD, source
depth, player engine state, or Doom action calibrations.

On A800, after the local revision has been reviewed and published:

```sh
cd /KAIROS_vepfs-2/KAIROS_vepfs/liwenhao/agent/666777/PWM
../envs/pwm-first-round/bin/python experiments/indoor_static/run.py run \
  /KAIROS_vepfs-2/KAIROS_vepfs/liwenhao/agent/666777/CAPTURE_NAME/observations/multi \
  /KAIROS_vepfs-2/KAIROS_vepfs/liwenhao/agent/666777/runs/spec30-issue32-multi
../envs/pwm-first-round/bin/python experiments/indoor_static/run.py check \
  /KAIROS_vepfs-2/KAIROS_vepfs/liwenhao/agent/666777/runs/spec30-issue32-multi
```

Replace `CAPTURE_NAME` with the transferred observation directory name. `run`
requires an empty output directory and writes `chain.json`
even on a failed stage. `check` is read only and verifies output hashes,
reloadable scene, input and output hashes, lineage, bounded movement,
recomputed wall/floor contact and RGB proxy frames. The check command also
reruns the deterministic RGB scene inference, rebuilds the OBJ in memory and
rerenders both proxy frames in memory. It therefore needs the original hashed
RGB input directory and the same implementation/runtime available. Missing
inputs or a changed runtime are reported as failed lineage checks.
Local contract test:

```sh
python3 -m unittest discover -s experiments/indoor_static -p 'test_*.py' -v
```

With two or more frames, the baseline detects a floor/wall seam in each image, chooses an anchor with
visible floor, registers another view using RGB translation or feature
homography, and accepts only mutually supported floor rays. Identical and
near-identical registered frames do not count as separate evidence. Unsupported
image-column gaps are not bridged into a larger floor polygon. A scene stores an
RGB-colored floor/wall OBJ separately from its static collision segments and
trusted 2D extent. A level camera and scene-independent 1.6 m eye-height prior
set the scale. The pipeline does not claim recovered absolute depth, unseen
rooms, doorways, movable props, or complete 3D. A failed view registration or
missing measured wall is a failed run, not a manually patched scene. The
`evidence.view_decisions` and `evidence.boundary_rays` fields explain which
frames support the local patch and which rays are merely range clipped.

`replay.json` records one upright player's gravity-constrained movement, floor
contact, and a forward measured-wall probe. `proxy/initial.png` and
`proxy/after.png` are simple RGB
renders from the saved scene. This ticket establishes only fixed geometry;
the later player-controller, object and V2V tickets extend the same direction.

A package with one RGB frame enters the same scene, action-replay, and RGB-proxy
stages. Its floor/wall seam is a single-view hypothesis: the camera pose is set
to level and the 1.6 m eye-height prior sets metric scale. The trusted polygon
is shrunk by two player radii and is explicitly limited to the visible floor
fan. Every scene records its inference mode, pose/scale source, boundary rays,
and limitations. Source WADs, diagnostics, engine pose, and depth stay outside
the inference input. Single-view proxy wall appearance is not collision truth;
the finite action check verifies that the scripted move completes on the
reconstructed floor. The external checker returns `outcome: finite_success`,
`scene_failure`, or `collision_failure` so a bounded successful run is distinct
from an inference or contact failure. A lack of visible floor/seam evidence
remains an explicit failed run.
