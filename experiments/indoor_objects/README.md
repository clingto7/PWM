# RGB indoor movable object pilot (issue #36)

`object_physics.py` consumes a saved #32 `scene.json`, one RGB image, and a
semantic action script. It does not read Doom/source-engine state, depth, or
per-scene object labels. It proposes one compact, high-contrast foreground
component, estimates a box proxy from the #32 eye-height and camera FOV priors,
and abstains when it sees no credible component or multiple similarly sized
candidates. A single image cannot establish that a prop is movable; inferred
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

The saved #32 static collision geometry remains read-only. The module emits a
separate visible OBJ box and AABB collision proxy, with mass from uniform
nominal density (180 kg/m³) and friction (0.55). Both are proxy rules, not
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

This pilot uses a single RGB view and a simple box proxy. The supplied real
0300/0301 pair is correctly bound to its #32 anchor 0301, but current
component inference abstains: the barrel's contrast pixels fragment, while
the larger candidate components merge into wall texture and touch the image
edge. A different 8-view scene has anchor 0225; its 0301 barrel image is
rejected as a camera-frame mismatch. The 0301 #32 scene also has no valid
player start, and its static collision geometry blocks the centerline near the
visible barrel. No automated object-mask/static-collision separation is
implemented because the RGB evidence does not yet support a reproducible mask
that can safely alter #32 geometry. Real object inference and pushing therefore
remain unvalidated; a fixture pass is not completion evidence.
