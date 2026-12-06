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

For a single observation package and an externally supplied #33 action script,
the top-level entrypoint runs both chains and checks their hash linkage:

```sh
python3 experiments/indoor_static/single_input.py run \
  path/to/observations/single path/to/actions.json path/to/single-input-run
python3 experiments/indoor_static/single_input.py check path/to/single-input-run
```

The checker verifies the #32 output read-only, then verifies the #33 replay,
including its hash of the exact supplied action file and the scene file produced
by #32. For single-view geometry, `finite_success` means only that the bounded
scripted move stayed supported by the inferred floor. The report keeps wall
collision evidence separate and marks it `not_certified_single_view`.

Manual replay-failure validation for the RGB-only paired barrel package (when
that local fixture is available):

```sh
python3 experiments/indoor_static/run.py run \
  /Users/m1zu/Documents/tmp/PWM-spec30-issue36-barrel-pair \
  /tmp/pwm32-barrel-replay-failure
python3 experiments/indoor_static/run.py check /tmp/pwm32-barrel-replay-failure
```

The run is expected to stop at replay with `no supported initial player
footprint`; the read-only check should report `outcome: collision_failure`
after reproducing scene inference and replay from the hashed RGB inputs.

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
is shrunk by two player radii and capped at two prior eye heights (3.2 m),
within the visible floor fan. Every scene records its inference mode, pose/scale source, boundary rays,
and limitations. Source WADs, diagnostics, engine pose, and depth stay outside
the inference input. Single-view proxy wall appearance is not collision truth;
the finite action check verifies that the scripted move completes on the
reconstructed floor. The external checker returns `outcome: finite_success`,
`scene_failure`, or `collision_failure` so a bounded successful run is distinct
from an inference or contact failure. A lack of visible floor/seam evidence
remains an explicit failed run.

## DA3 first-person RGB proxy

For a checked, associated multi-view SAM2 object, the static scene builder can
exclude that object's selected mask in **every** DA3 frame:

```sh
python3 -m experiments.indoor_static.da3_scene_builder run \
  path/to/da3-observation path/to/excluded-scene \
  --association-run path/to/association \
  --proposal-run path/to/framewise-proposals \
  --rgb-source path/to/sparse-rgb
python3 -m experiments.indoor_static.da3_scene_builder check \
  path/to/excluded-scene
```

The association, proposals and RGB order are rechecked, including exact DA3
processed-image alignment and selected mask hashes. Exclusion removes those
pixels from floor fitting and static occupancy; it does not itself assign a
movable body or make unobserved floor traversable. `--object-run` remains the
single-image alternative and cannot be combined with `--association-run`.

`da3_proxy_renderer.py` is an opt-in RGB view of the verified DA3 grid replay.
It ray-casts only the scene builder's measured floor cells and repeated static
occupancy voxels. Unobserved rays keep the dark unknown color; no enclosing
walls or room bounds are added. Each frame uses that replay step's yaw, pitch,
foot position, and eye height.
Surfaces use neutral proxy colors; DA3 geometry alone does not provide the
source RGB appearance or textures needed for V2V quality.

## DA3 first-person object replay

`da3_object_replay.py` is an opt-in extension for a checked scene built with
`da3_scene_builder.py run --object-run ...` and the matching checked
`da3_mask_proxy.py` artifact. It keeps static DA3 floor and voxel collision,
and adds the automatically inferred upright box proxy as a movable body. Walk,
jump, and turn actions use the same schema as `da3_first_person.py`. The
replay records per-step player/object poses, velocities, contacts, and push
actions. The checker revalidates the #36 run, DA3 observation, scene, proxy,
and deterministic replay. A proxy marked `movable: false` is rejected.

```sh
python3 experiments/indoor_static/da3_object_replay.py run \
  path/to/da3-scene/scene.json path/to/actions.json path/to/object-run \
  path/to/da3-observation path/to/checked-object-proxy.json path/to/object-replay
python3 experiments/indoor_static/da3_object_replay.py check path/to/object-replay
```

This is a deterministic conservative proxy experiment. Rotation is not
simulated, and only measured DA3 floor cells and static voxels constrain the
object; it does not infer missing walls or certify full rigid-body dynamics.

For a checked **multiview** object proxy, use the separate replay bridge:

```sh
python3 experiments/indoor_static/da3_multiview_object_replay.py run \
  path/to/checked-multiview-scene/scene.json path/to/actions.json \
  path/to/da3-observation path/to/checked-multiview-object-proxy.json \
  path/to/multiview-object-replay
python3 experiments/indoor_static/da3_multiview_object_replay.py check \
  path/to/multiview-object-replay
```

The checker verifies the scene, DA3 observation, object proxy, input hashes,
and deterministic replay. The proxy's checked residual object voxels are
removed from a runtime collision copy so that the player and object use the
same static occupancy; the source scene remains untouched. Checked inferred
support cells apply only to the object footprint. Player movement still
requires observed floor cells. This bridge does not accept a forced movable
setting or a legacy single-image object run.

Render the checked multiview replay with its moving box and static scene:

```sh
python3 experiments/indoor_static/da3_multiview_object_proxy_renderer.py run \
  path/to/checked-multiview-scene/scene.json path/to/multiview-object-replay \
  path/to/multiview-object-frames
python3 experiments/indoor_static/da3_multiview_object_proxy_renderer.py check \
  path/to/multiview-object-frames
```

The renderer removes only the proxy's checked residual object voxels from its
runtime static copy, draws the moving box at each replay pose, and keeps nearer
static surfaces in front. Frames use neutral colors and do not reconstruct the
source RGB texture.

```sh
python3 experiments/indoor_static/da3_proxy_renderer.py run \
  path/to/verified-da3-scene path/to/verified-da3-replay path/to/proxy
python3 experiments/indoor_static/da3_proxy_renderer.py check path/to/proxy
```

Run rechecks both upstream stages before rendering. The frame ledger and
manifest bind per-step time, pose, RGB hashes, scene lineage, replay, and
actions. Check reruns the stages and every frame, and rejects changed or extra
outputs. This renderer is a deterministic implementation experiment; it does
not establish video-to-video or acceptance success.

## DA3 single-image chain

For a single RGB frame with checked DA3 depth and SAM2 mask proposals, the
opt-in completion experiment uses floor-relative depth and support to find
distinct 3D instances without a color, screen-position, or one-object rule.
It keeps every discovered object out of static voxels,
extends a measured floor plane toward the source camera inside a bounded fan,
and emits separate observed/inferred floor cells plus an extent proxy per object.
It also fills the narrow floor shadow behind each proxy only where DA3 floor
evidence brackets both sides, stopping at a measured static obstacle and
recording those shadow cells separately. Hidden pits cannot be ruled out from
one image, so both types of completion remain explicit priors.
Hidden depth uses a labeled width/height prior; image-edge truncation
and inferred support remain explicit uncertainty, not observed geometry.
`visual_complete.obj` groups observed static voxels, inferred floor, and the
separate objects into one mesh for inspection; `objects.json` lists all found
objects and `objects/object_NNN.json` records each mask and metric placement.
The legacy `object.json` alias exists only for a one-object scene.
SAM proposal gaps, merged instances, and objects without floor contact remain
unresolved; these limitations prevent a general completeness claim.
This reconstruction stage does not claim a checked physics replay or V2V run.

```sh
python3 -m experiments.indoor_static.da3_single_completion run \
  path/to/checked-da3-observation path/to/sam2-proposals.npz \
  path/to/completed-scene --sam-weights path/to/local-sam2-weights
python3 -m experiments.indoor_static.da3_single_completion check \
  path/to/completed-scene
python3 -m experiments.indoor_static.da3_single_lowpoly run-all \
  path/to/completed-scene path/to/checked-da3-observation \
  path/to/sam2-proposals.npz path/to/scene-lowpoly path/to/local-hunyuan-weights
python3 -m experiments.indoor_static.da3_single_lowpoly check-all \
  path/to/scene-lowpoly
python3 -m experiments.indoor_static.da3_single_physics_video run \
  path/to/completed-scene path/to/scene-lowpoly path/to/physics-proxy
python3 -m experiments.indoor_static.da3_single_physics_video check \
  path/to/physics-proxy
```

The physics trial uses PyBullet, the checked static reconstruction, inferred
support cells, and each object's Hunyuan convex hull. A body walks forward at
0.8 m/s for 6.5 s with no jump or turn. Its floor-contact sphere has a 0.25 m
radius and a narrow 1.4 m forward collision envelope for a visible push.
The camera retains the source view at frame 0, then gradually pitches down
20 degrees between seconds 1.0 and 1.8 to keep contact in frame.
`proxy.mp4` is its first-person view;
`contact-plan.mp4` is a synchronized top-down diagnostic with the moving body,
object hull footprints, and contact status. The object can move below the
first-person camera's field of view with other collision/camera settings; inspect
the plan video and the recorded contact/pose data together. This establishes a proxy
collision trial, not source RGB quality or EdenLive quality.

`da3_single_chain.py` composes one `pwm.rgb-observation.v1` RGB frame, a
semantic action JSON, local DA3 weights, the checked grid scene and replay
stages, and the neutral RGB proxy renderer. It accepts `cpu` or `cuda`, writes
`chain.json` with per-stage timings, hashes, checker results, and a failure
stage, and requires an empty output directory. It does not repair intermediates
or claim video-to-video acceptance.

```sh
python3 experiments/indoor_static/da3_single_chain.py run \
  path/to/single-rgb-observation path/to/actions.json path/to/local-da3-weights \
  path/to/da3-single-chain --device cpu
python3 experiments/indoor_static/da3_single_chain.py check path/to/da3-single-chain
```

The provider-backed contract tests use synthetic predictions and do not load
model weights or contact a remote server:

```sh
python3 -m unittest experiments.indoor_static.test_da3_single_chain -v
```


## DA3 sparse multi-image chain

`da3_multiview_chain.py` accepts 2–12 ordered RGB frames in a
`pwm.rgb-observation.v1` directory whose manifest declares
`mode: "sparse-multiview"`. Each frame entry carries a basename and SHA-256;
the camera object carries RGB24 format, dimensions, and horizontal FOV. A
caller may prepare this directory from selected or decoded observations before
invoking the chain. The chain composes the existing DA3 observation, shared
scene, replay, and neutral RGB proxy stages. It records frame order and hashes
and checks those against the DA3 observation lineage. This does not claim V2V
or full spec acceptance.

```sh
python3 experiments/indoor_static/da3_multiview_chain.py run \
  path/to/sparse-multiview-rgb-observation path/to/actions.json \
  path/to/local-da3-weights path/to/da3-multiview-chain --device cpu
python3 experiments/indoor_static/da3_multiview_chain.py check path/to/da3-multiview-chain
```

The provider-backed contract tests use synthetic predictions and do not load
model weights or contact a remote server:

```sh
python3 -m unittest experiments.indoor_static.test_da3_single_chain -v
```
# Issue #41 window pose pilot

`da3_window_pose.py` is the first diagnostic stage for Issue #41. It accepts a
verified FFV1 35 fps Doom RGB observation package and local DA3 weights, selects
the complete route at a deterministic five-frame stride (plus the final frame),
and runs independent DA3 observations in windows of at most 12 frames with four
shared frames between adjacent windows.

Each window is calibrated from its own RGB-derived DA3 depth with
`fit_floor_support` and the existing 1.6 m eye-height prior. Adjacent window
camera centers are then compared in the calibrated floor basis using a proper
2D similarity fit. Poor baselines, near-collinear overlap paths, implausible
scale, and high residuals are recorded as abstentions. In particular, turning
in place can yield four shared frames but no useful translational baseline; the
pilot records that degeneracy and does not create a trusted global transform.

Run with `python experiments/indoor_static/da3_window_pose.py run <ffv1-package>
<output> --weights <local-da3-weights> --device cpu|cuda`. Validate an existing
output with `python experiments/indoor_static/da3_window_pose.py check <output>`.
The checker reauthenticates the source video/frame lineage, verifies each
window's adapted RGB manifest and DA3 observation hashes, reruns the floor fit,
and recomputes the alignment diagnostics.

The manifest is versioned and records source, per-window, observation, and
artifact hashes plus timing and failure stage. This pilot produces pose
diagnostics only. It does not fuse window coordinate systems into a global
trajectory or scene, and it does not use Doom engine poses, map geometry, or
other engine truth. A completed pilot run is not completion of Issue #41.

## CPU COLMAP room-video pose diagnostic (Issue #41)

`room_video_sfm.py` selects authenticated room-video frames at a declared
stride (default 5, bounded to 1–302) plus the final frame. The default selects
62 images; `--stride 1` selects all 302. It converts only those selected RGB rasters to
lossless PNG, and runs pycolmap 4.2.1 with CPU-only SIFT, sequential matching,
and incremental mapping. The camera is PINHOLE with fixed nominal intrinsics
`160,160,160,120` for the 320x240 / 90-degree source metadata. Run on the
assigned A800 environment after publishing the local revision:

```sh
python experiments/indoor_static/room_video_sfm.py run \
  path/to/observations/room_video path/to/room-video-sfm
python experiments/indoor_static/room_video_sfm.py run \
  path/to/observations/room_video path/to/room-video-sfm-all-frames --stride 1
python experiments/indoor_static/room_video_sfm.py check path/to/room-video-sfm
```

The manifest binds each selected image to source index, tic, source RGB hash,
and converted PNG hash. It records model files, registered poses, intrinsics,
reprojection summaries, disconnected model sizes, timing, and any failed stage.
The checker authenticates the FFV1 source again, decodes and compares every
selected PNG against the corresponding RGB bytes, checks all output hashes, and
reloads the saved COLMAP models to recompute poses and metrics. Incomplete
registration or an empty point cloud is an abstention. Fully registered models
also pass a scale-independent adjacent-camera-step gate: a step above eight
times the route's 90th-percentile step causes `abstained_discontinuous_pose`.
The gate tolerates stops and turns, and records the suspicious source-frame
edges. Older manifests remain checkable; the checker returns an
`effective_outcome` after applying the new gate without rewriting their hashes.
This detects gross registration jumps but cannot certify low trajectory drift.
Even complete registration with a clean adjacent-step gate is a pose diagnostic
only: this experiment does not establish a globally
correct trajectory, reconstructed room, or scene geometry. No engine state or
map geometry is an inference input.

## RGB floor optical-flow pose diagnostic (Issue #41)

`room_video_floor_vo.py run <room_video> <output>` consumes the authenticated
302-frame survey video through `read_source`. It maps LK tracks in the visible
floor band onto a flat plane using generic upright-camera, 90-degree FOV, and
1.6 m eye-height priors, then fits adjacent partial-affine transforms. The
declared quality gates abstain on low support, poor fit, implausible scale, or
an excessive metric step. Once any edge abstains, subsequent global poses are
unresolved even if later local edges fit. The versioned artifact records
ordered source frame hashes, per-edge fits, chained planar poses, assumptions,
and timing. `check <output>` is read-only: it reauthenticates the FFV1 source,
recomputes optical flow and the pose chain, and verifies output hashes. OpenCV
is required at runtime; pure geometry tests do not require it. Adjacent
residuals do not establish a fused room or trusted route; the lower image band
can include walls, and chained drift remains unbounded.
