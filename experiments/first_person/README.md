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

## First-person survey video (issue #35)

`video.py` accepts the #31 video observation package and a separate semantic
action JSON using the same schema as the controller above. Video `tic` and
`time_seconds` values establish observation chronology only; the manifest's
Doom button actions are ignored for player replay. The same semantic action
script can therefore be used with single-image, multi-image, and video
reconstruction inputs.

```sh
python3 experiments/first_person/video.py run \
  path/to/observations/video path/to/actions.json path/to/video-run
python3 experiments/first_person/video.py check path/to/video-run
```

The adapter decodes the complete RGB stream from `rgb.mkv`, checks every
decoded frame against the packaged PPM hashes, then automatically selects at
most 12 frames: six evenly spaced temporal anchors and each anchor's immediate
successor. This bounds registration work while retaining nearby RGB overlap
evidence across the survey. It passes those decoded selected frames through
the same #32 indoor scene inference. It then uses
the #33 controller on the resulting `scene.json` and supplied semantic action
script. `decoded_observations/` preserves the exact reconstruction inputs so
the external checker can rerun RGB lineage. `source.json` binds timestamps,
source video/frame hashes, selection policy, and action-script hash;
`manifest.json` hashes all output artifacts. `check` re-decodes the source,
reruns #32 and #33 checks, and verifies chronology, hashes, RGB lineage, and
deterministic semantic replay. It does not consult the sibling Doom diagnostics
or treat source-engine actions as replay commands.
