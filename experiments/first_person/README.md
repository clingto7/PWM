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

## FFV1 video to DA3 sparse multiview (issues #30/#35/#40)

`video_da3_chain.py` is an opt-in alternative that validates the same #31 FFV1
package and frame correspondence, selects at most 12 decoded frames, writes a
`pwm.rgb-observation.v1` package in `sparse-multiview` mode, and invokes the
shared `da3_multiview_chain.py` stages for DA3 observation, scene, semantic
replay, and neutral RGB proxy rendering.

For at most 12 source frames, every frame is selected. For longer videos, the
selector computes six anchors as `round(i * (N - 2) / 5)` for `i = 0..5` and
selects each anchor and its immediate successor. This yields at most 12
chronologically ordered frames, spreads them from the start to the end of the
video, and preserves local overlap pairs. The selected manifest records each
frame's source index, filename, tic, timestamp, and decoded RGB hash, plus the
source FFV1 video's hash and source manifest hash. The adapter checker
re-decodes the source and verifies these correspondences end to end.

```sh
python3 experiments/first_person/video_da3_chain.py run \
  path/to/observations/video path/to/actions.json path/to/local-da3-weights \
  path/to/video-da3-chain --device cpu
python3 experiments/first_person/video_da3_chain.py check path/to/video-da3-chain
```

Video chronology remains independent from the semantic action script passed to
replay. A completed chain supports a sparse-multiview DA3 scene/replay/proxy
claim only; it does not claim video-to-video model acceptance.

## EdenLive text and proxy preparation

For a separate **text + proxy video** trial without a target first frame,
`edenlive_text_only.py` prepares a generic EdenLive manifest and a resolved
Wan2.2 5B few-step config. It does not launch inference. Supply a 24 FPS RGB
proxy with `4n+1` frames and a near-16:9 aspect ratio; the manifest samples
every fourth frame as the 6 FPS Proxy-DINO condition. The config disables
`pack_first_frame` and `use_image_condition`. `--runtime-root` must name the
directory where the prepared files will live on the inference host. The
no-image mode also switches the cache's RoPE mode to `absolute`, as the vendor
rejects `fixed_window` without a packed first frame.

```sh
python3 experiments/first_person/edenlive_text_only.py \
  PROXY_24FPS.mp4 PINNED_5B_FEW_STEP.yaml EMPTY_PREP_DIR \
  --prompt "A grey room with a red box." \
  --runtime-root /ASSIGNED_WORKSPACE/runs/text-only/input
```

Review `config.yaml`, `manifest.csv`, and `lineage.json` before any model run.
Run the pinned vendor CLI from the assigned workspace, where its relative
`models/EdenLive` path resolves. The no-image path has only a code-level
preparation check so far; it has no model output or visual-quality claim.

## Online EdenLive V2V (issue #37)

`edenlive_online.py` advances the #33 action script lazily as the existing
EdenLive autoregressive runner requests each condition chunk. It saves RGB
proxy PNGs as they are generated, applies the runner's CUDA resize function,
and records frame/action/physics/proxy/model-chunk correspondence and stage
timings in `action_timeline.json`. A run also writes the runner's per-chunk previews,
`model/final.mp4`, and `result.json`. The model consumes CUDA tensors directly;
the complete proxy MP4 is never an input.

```sh
PYTHONPATH="PATH_TO_EDENLIVE_SOURCE:PATH_TO_NVDIFFRAST_TARGET" \
PWM_PHYSICS_SITE_PACKAGES=PATH_TO_EXISTING_PWM_SITE_PACKAGES \
PATH_TO_EDENLIVE_PYTHON experiments/first_person/edenlive_online.py \
  SAVED_SCENE/scene.json ACTIONS.json TARGET_FIRST_FRAME.png EMPTY_OUTPUT_DIR \
  --config PINNED_5B_RESOLVED_YAML --prompt "indoor scene" \
  --object-run AUTHENTICATED_ISSUE36_OUTPUT
```

The action list must contain `4n+1` frames (at least 9) for EdenLive's Wan
temporal layout. This entrypoint reuses the 1280×704, 24 FPS, chunk-causal
EdenLive settings in `experiments/skeleton/edenlive_online.py`. It has not
been run against model weights on a Mac; validate the real runner on A800
after the reviewed local revision is published. No real-time claim is made.
For a checked multiview DA3 object replay, use
`--da3-multiview-object-replay-run PATH` with the matching scene and action
files. This mode rechecks the replay and its object proxy, advances the
upright player and movable object only as model chunks request conditions,
and renders each current RGB proxy with the checked moving box. The timeline
binds player/object/contact state and per-frame physics and rendering times.
The model run still needs an assigned A800 GPU and a separate visual review.
`--object-run` is optional for earlier static-only experiments. When supplied,
the adapter first rechecks the #36 RGB-derived artifact and its scene/action
hashes, then advances the player and movable object together only as the model
requests each condition chunk. The proxy frame is rendered from that same
object state. The ledger binds the #36 replay and manifest hashes as well as
the model's source first-frame hash; the read-only checker recomputes object
events and proxy pixels. A static-only rollout does not demonstrate object
interaction in V2V.

Audit a completed online run without changing it (the checker verifies hashes
against the exact scene and action files supplied):

```sh
python3 experiments/first_person/edenlive_online_check.py \
  TARGET_OUTPUT_DIR SAVED_SCENE/scene.json ACTIONS.json
```

The audit checks action and scene hashes, step timing/order, proxy PNG hashes,
latent sample order, condition/model/proxy video frames and FPS, output hashes,
and completed stage manifests. The skeleton live-session checker is not
applicable to this action-script feed.

For an opt-in DA3 observed-grid rollout, pass the verified scene builder run
instead of the optional #36 object run:

```sh
... experiments/first_person/edenlive_online.py \
  DA3_SCENE_RUN/scene.json ACTIONS.json TARGET_FIRST_FRAME.png EMPTY_OUTPUT_DIR \
  --da3-scene-run DA3_SCENE_RUN --config PINNED_5B_RESOLVED_YAML
```

This mode authenticates the scene builder and its DA3 observation lineage
before the first model callback. Each requested condition chunk advances the
observed-grid physics and renders only the newly needed proxy frames. The
post-run checker replays actions, checks observation/scene/action hashes,
compares every player state and proxy pixel, and audits per-step timings. The
existing RGB/#33 and optional #36 paths remain available without this flag.
