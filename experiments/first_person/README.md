# Engine-neutral first-person controller (issue #33)

`controller.py` applies semantic actions to an upright capsule using supplied
scene collision geometry. Coordinates are +x right, +y up, +z forward. Each
action contains local movement (`move.right`, `move.forward`), mouse-like yaw
and pitch deltas in degrees (`look_delta_deg: [yaw, pitch]`), an optional
`jump` boolean, and a positive `dt_s`. Motion uses scene floor, wall segments,
and trusted extent; it never creates inferred geometry.

Example action script (`actions.json`):

```json
{
  "initial_position_m": [0.0, 0.0, 0.8],
  "actions": [
    {"move": {"forward": 1.0}, "look_delta_deg": [0, 0], "jump": false, "dt_s": 0.1},
    {"move": {"right": 0.4}, "look_delta_deg": [15, -3], "jump": true, "dt_s": 0.1}
  ]
}
```

Run and externally check a replay:

```sh
python3 experiments/first_person/controller.py run \
  path/to/scene/scene.json path/to/actions.json path/to/first-person-run
python3 experiments/first_person/controller.py check path/to/first-person-run
python3 -m unittest discover -s experiments/first_person -p 'test_*.py' -v
```

The run stores `replay.json` and one RGB PNG per action in `proxy/`. Each step
binds its action, player state, recomputed floor/wall/trusted-boundary contact,
RGB byte hash, and RGB image index. The checker reads the saved scene and
action script, recomputes states and pixels in memory, and checks hashes and
correspondence without writing files.

The #32 scene is an anchor-local reconstructed patch. Its trusted extent is a
hard interaction boundary. An apparent opening in that inferred patch is only
a traversal candidate: issue #33 is not complete until an automatically
reconstructed doorway is crossed with reproducible RGB/player/contact
correspondence and external evidence validates that crossing. Do not add
hand-authored doorway geometry to make the route pass.
