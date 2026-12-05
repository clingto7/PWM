# RGB indoor movable object pilot (issue #36)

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
