# RGB indoor movable object pilot (issue #36)

## Framewise proposals for sparse multiview RGB

`multiview_proposals.py` applies the existing #36 SAM2.1 Large uniform-point
provider independently to every ordered frame in a 2–12-frame
`pwm.rgb-observation.v1` package with `mode: sparse-multiview`. Each frame gets
its own boolean proposal masks, scores, and prompt points in source-image
pixels. No proposal is selected as an object, and masks are not associated
across frames.

```sh
python3 experiments/indoor_objects/multiview_proposals.py run \
  path/to/doom-multi-da3-chain/adapted_rgb path/to/sam2.1-hiera-large \
  path/to/framewise-proposals --device cuda
python3 experiments/indoor_objects/multiview_proposals.py check \
  path/to/framewise-proposals path/to/doom-multi-da3-chain/adapted_rgb
```

For the original #31 package, use the `adapted_rgb` directory emitted by
`experiments/doom_indoor/multi_da3_chain.py`; the original
`observations/multi` manifest does not declare the required sparse-multiview
mode.

The output contains one compressed NPZ per source frame and a manifest linking
each artifact to the exact source manifest SHA, ordered frame names and hashes,
resolved weights path and tree hash, provider versions, per-frame timing, and
proposal shapes. The checker rereads the source package and rehashes the weights
directory while verifying that linkage, array integrity, hashes, and exact
output inventory. This stage establishes no claim
that any proposal is a movable object.

## DA3 cross-view candidate association

`da3_multiview_association.py` combines a checked framewise proposal run with
the matching DA3 observation and sparse RGB package. It first rejects masks
that are too small, touch the image edge, cover too much of the frame, or do
not extend into the lower part of a first-person image. These generic
compactness and grounding criteria follow the existing single-image object
candidate rule. It then checks exact DA3 RGB preprocessing, backprojects
eligible masks into shared frame-zero coordinates, and seeks consistent
geometry in at least three views. The artifact records each candidate's
eligibility measurements and reasons for abstention.

```sh
python3 -m experiments.indoor_objects.da3_multiview_association run \
  --proposals path/to/framewise-proposals \
  --da3 path/to/da3-observation \
  --rgb path/to/sparse-rgb \
  --output path/to/association
python3 -m experiments.indoor_objects.da3_multiview_association check \
  --artifact path/to/association \
  --proposals path/to/framewise-proposals \
  --da3 path/to/da3-observation \
  --rgb path/to/sparse-rgb
```

The checker recomputes the association from authenticated inputs. An
`associated` result is a consistent visual hypothesis, not proof that the
object can move; movement still requires a supported collision proxy and
contact replay. An `abstained` result is retained as a pipeline failure.

`da3_multiview_object_proxy.py` builds one floor-relative box from the checked
associated masks and a checked scene that excluded them in every frame. It
backprojects the selected depths in the shared DA3 frame, applies the scene
scale once, and checks static voxel clearance and complete observed floor
support. Uncertain geometry is recorded as `immovable` rather than forced into
a dynamic body. Its `check` command recomputes the proxy from the same inputs.
Compact static remnants may be reclassified only when their projected centers
agree with the selected masks and depth in several views; the original scene
remains immutable. When a resting object hides part of its underlying floor,
object-only support can be inferred from near-floor object depth and observed
floor around all four sides. Inferred support cells are recorded in the proxy
and never added to the player's traversable floor.

```sh
python3 -m experiments.indoor_objects.da3_multiview_object_proxy run \
  path/to/association path/to/framewise-proposals path/to/sparse-rgb \
  path/to/da3-observation path/to/excluded-scene path/to/object-proxy.json
python3 -m experiments.indoor_objects.da3_multiview_object_proxy check \
  path/to/object-proxy.json path/to/association path/to/framewise-proposals \
  path/to/sparse-rgb path/to/da3-observation path/to/excluded-scene
```

## Optional multiview low-poly visual (issue #39)

`da3_multiview_lowpoly.py` adds an opt-in render-only shape candidate to the
checked metric object proxy. By default it emits the proxy box visual when no
provider is requested or when generation fails. Hunyuan uses the existing local
provider and requires explicit weights; no weights are downloaded. The selected
RGB frame is the lowest-index member of the checked association and the mask
crop is formed automatically. Collision geometry remains the checked box.

```sh
python3 -m experiments.indoor_objects.da3_multiview_lowpoly run \
  path/to/association path/to/framewise-proposals path/to/sparse-rgb \
  path/to/da3-observation path/to/excluded-scene path/to/object-proxy.json \
  path/to/lowpoly-artifact --visual-hunyuan \
  --hunyuan-weights /existing/path/to/hunyuan21
python3 -m experiments.indoor_objects.da3_multiview_lowpoly check \
  path/to/lowpoly-artifact path/to/association path/to/framewise-proposals \
  path/to/sparse-rgb path/to/da3-observation path/to/excluded-scene \
  path/to/object-proxy.json
```

For local seam tests only, `--fake-visual-provider` uses the deterministic
fixture provider from `object_physics.py` (requires already-installed
`trimesh`). It cannot be combined with the Hunyuan flags. The artifact checker
rechecks the upstream proxy and verifies selected RGB/mask/crop lineage, the
unchanged collision box, and any fitted GLB dimensions and center. Provider
meshes pass through the existing 5,000-face decimator before fitting. The
artifact records its method and face counts. The checker counts triangles in
the final GLB. New artifacts use the `v2` schema; the checker continues to
read existing `v1` artifacts without applying retroactive face-count claims.

Pass `--replay-run path/to/checked-object-replay` to both commands to bind the
visual to the first recorded object push. The replay must pass its own checker
and reference the same proxy. The artifact records replay and action hashes
and both grid-space foot positions (index -1 denotes the initial state).
For a candidate, `comparison.png` shows the state before contact on top and
the result of the push below. Each row uses that state's player camera for
both the checked box (left) and fitted mesh (right). The candidate projection
is illustrative because it lacks static depth occlusion. The checker renders
the image again and verifies its contents and hash. The artifact records
different-pixel counts for both rows and model load/inference timing when the
provider supplies them. Fallback runs retain the
box and record replay evidence when requested. A failed comparison render also
falls back without changing the checked collision proxy.

`object_physics.py` consumes a saved #32 `scene.json`, its anchor RGB image, a
semantic action script, and optionally class-agnostic mask proposals. It does
not read Doom/source-engine state, depth, or per-scene object labels. The
SAM2.1 Large backend uses a uniform 16×9 point grid, then ranks complete,
compact, lower-frame masks using shape, grounding, local RGB contrast and SAM
quality. It abstains for edge truncation, weak evidence, or similarly ranked
candidates. A fixture NPZ exercises the same selection and replay path without
model weights. A single image cannot establish that a prop is movable; inferred
movability is therefore a replay hypothesis. The action document uses the
same #33 schema: `initial_position_m` at the document top level and
`move`, `look_delta_deg`, `jump`, and `dt_s` on each action. Player movement
and contacts are delegated to the #33 controller; this module adds one
independent object collision/push proxy around it.

Object RGB must be the exact `evidence.anchor_view` frame. The module checks
the anchor filename and SHA-256 from the scene's `evidence.anchor_sha256` or
the nearby #32 `chain.json`; when present, the observation manifest is checked
too. It abstains for another view unless a future version supplies and verifies
a scene-coordinate transform. Edge-touching, truncated, thin, or ambiguous
components are rejected.

The saved #32 scene and static collision geometry remain read-only. The module
emits a separate `collision_layer.json` with source collision hash, selected
mask hash, metric footprint, retained segments, and any subtracted segment
portions. Only wall-line portions inside the grounded mask-derived footprint
are subtracted; unsupported portions remain. The checker recomputes this layer
from the inputs and replay uses it through an in-memory #33 geometry adapter.
The module also emits a separate visible OBJ box and AABB collision proxy, with
mass from uniform nominal density (180 kg/m³) and friction (0.55). Both are proxy rules, not
material measurements. Replay records per-step player/object poses and
contact/no-contact events. The checker verifies input/output hashes, reruns
inference and replay, regenerates each RGB proxy image in memory, and rejects
rehashed intermediate-state tampering.

```sh
python3 experiments/indoor_objects/object_physics.py run \
  path/to/scene/scene.json path/to/observations/frame.ppm \
  path/to/actions.json path/to/object-run
python3 experiments/indoor_objects/object_physics.py check path/to/object-run
python3 -m unittest discover -s experiments/indoor_objects -p 'test_*.py' -v
```

Parent A800 invocation with the already installed SAM2.1 Large weights:

```sh
python3 experiments/indoor_objects/object_physics.py run \
  path/to/scene/scene.json path/to/observations/frame.ppm \
  path/to/actions.json path/to/object-run \
  --sam2-weights /path/to/existing/sam2.1-hiera-large \
  --generate-sam2-proposals /path/to/object-mask-proposals.npz
python3 experiments/indoor_objects/object_physics.py check path/to/object-run
```

The weights directory must contain `model.safetensors`; loading is local only.
Alternatively provide fixture or saved proposals with `--mask-proposals`.
`status: complete` means artifacts were produced; only inspected real-image
masks and replay can establish scene success. This local work claims no A800
result.

This pilot uses a single RGB view and a simple box proxy. The supplied real
0300/0301 pair is correctly bound to its #32 anchor 0301, but prior RGB-component
inference abstains: the barrel's contrast pixels fragment, while
the larger candidate components merge into wall texture and touch the image
edge. A different 8-view scene has anchor 0225; its 0301 barrel image is
rejected as a camera-frame mismatch. The 0301 #32 scene also has no valid
player start, and its static collision geometry blocks the centerline near the
visible barrel. The SAM2 proposal path and derived collision layer have only
fixture coverage so far. Real object inference and pushing remain unvalidated;
a fixture pass is not completion evidence.

## Optional Hunyuan3D visual candidate (issue #39)

The baseline replay remains the #36 RGB-derived box: its pose, collision proxy,
and proxy frames are unchanged. The optional shape candidate is render-only.
It requires the selected mask proposal file, automatically crops RGB plus mask
using `skeleton/subject_mesh.py` cleanup rules, and records the crop, RGB/mask
hashes, model revision, checkpoint hash, parameters, latency, failures, and a
same-camera comparison image. A failed or invalid candidate is removed and
recorded as `fallback`; the #36 box artifacts continue to be emitted.
Generated meshes are reduced with the existing PyMeshLab quadric edge
collapse filter to at most 5,000 faces; the visual record stores the face count
before and after reduction, and the checker validates the final count. Meshes
already below the target are retained and explicitly marked as such.

On the A800, use existing local Hunyuan 2.1 files without downloading:

```sh
python3 experiments/indoor_objects/object_physics.py run \
  path/to/scene.json path/to/anchor.png path/to/actions.json path/to/run \
  --mask-proposals path/to/proposals.npz --visual-hunyuan \
  --hunyuan-weights /existing/path/to/hunyuan21
python3 experiments/indoor_objects/object_physics.py check path/to/run
```

`--fake-visual-provider` uses a deterministic fixture provider for local seam
testing and requires an already installed `trimesh`; it never installs a
dependency. Without `trimesh`, the optional attempt fails cleanly and the
baseline remains available. The checker allows only the declared visual files
in addition to the exact core output inventory. No A800 result is claimed by
local fixture testing.

## Metric DA3 proxy binding

`da3_mask_proxy.py` is an optional strict bridge from a passing #36 SAM2 replay
to a passing single-frame metric DA3 observation and DA3-built floor scene. It
requires identical source RGB SHA-256 and frame order, the saved DA3
`processed_images` array, and exact uint8 equality after replaying DA3's
`upper_bound_resize`/patch-divisibility path. The selected SAM mask goes
through the same two spatial resizes with nearest-neighbor sampling. Missing
processed pixels, a different frame, unsupported dimensions, or any mismatch
causes abstention. The proxy uses only backprojected DA3 depth and the
authenticated scene floor/static voxel data. Mobility is conservative; if
ground support or clearance is uncertain, it remains static. It only marks a
proxy movable when the scene explicitly records that the selected object mask
was excluded from static occupancy; otherwise it records a static proxy because
the depth reconstruction may already contain the object as static voxels. Depth
points are transformed with DA3's first-camera shared-world adapter and the
scene's `source.eye_height_calibration.depth_to_scene_scale` when declared.

```sh
python3 experiments/indoor_objects/da3_mask_proxy.py run \
  path/to/object-run path/to/da3-observation path/to/da3-scene/scene.json \
  path/to/object-proxy.json
python3 experiments/indoor_objects/da3_mask_proxy.py check \
  path/to/object-proxy.json path/to/object-run path/to/da3-observation \
  path/to/da3-scene/scene.json
```

This local implementation adds no real-scene or GPU validation claim.
