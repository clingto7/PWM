# Indoor ViZDoom RGB capture (issue #31)

## Simplified one-room review capture

`capture_simple.py` is a separate, review-first scenario. It does not change
the older two-room capture or its recorded results. The new map is one square
room with four walls and a barrel in the middle. It produces only the three
requested RGB inputs: one image from a corner, six images taken from one
fixed position farther inside the room at roughly 60-degree intervals around
a full circle, and a
short slow survey with a small turn. The nominal 90-degree horizontal view
gives adjacent multiview images about 30 degrees of overlap. The
video contains no jump. The map and private camera trace remain under
`diagnostics/` and are excluded from inference inputs.

```sh
cd /Users/m1zu/ws/PWM-spec30-integration
/Users/m1zu/ws/vizdoom/.venv/bin/python experiments/doom_indoor/capture_simple.py capture /Users/m1zu/Documents/tmp/my-simple-room-capture
/Users/m1zu/ws/vizdoom/.venv/bin/python experiments/doom_indoor/capture_simple.py check /Users/m1zu/Documents/tmp/my-simple-room-capture
/Users/m1zu/ws/vizdoom/.venv/bin/python experiments/doom_indoor/capture_simple.py play /Users/m1zu/Documents/tmp/my-simple-room-capture
```

Click the ViZDoom window, then use Up/Down to walk, Left/Right to turn, and
comma/period to strafe. Press Ctrl-C in the launching terminal to close the
window. The `play` command uses ViZDoom's human-controlled spectator mode and
advances the game at 35 tics/s; the terminal prints player position and angle
once per second so controls can be checked. It uses the exact WAD hash from
the capture and does not overwrite the recorded input.
Choose a new empty directory for each capture. Review the input images and
video before using them in reconstruction.

Run with the existing ViZDoom environment and system ffmpeg/ffprobe:

```sh
/Users/m1zu/ws/vizdoom/.venv/bin/python experiments/doom_indoor/capture.py capture /tmp/pwm31-run
/Users/m1zu/ws/vizdoom/.venv/bin/python experiments/doom_indoor/capture.py check /tmp/pwm31-run
/Users/m1zu/ws/vizdoom/.venv/bin/python -m unittest discover -s experiments/doom_indoor -p 'test_*.py'
```

Use a new or empty output directory for each capture. The command rejects a
nonempty directory before writing anything, so reruns cannot leave stale RGB
files beside a new manifest. It never deletes an existing capture.

`capture.py` creates the UDMF scenario from checked-in geometry and uses the
bundled Freedoom IWAD. The map has two connected rooms, a one-cell doorway,
a turning corridor, a fixed column and a separate barrel. The survey route
walks through the doorway and bend, jumps, and faces the barrel. The held-out
route uses a different action sequence and is never part of `single`, `multi`,
or `video`. Both start with seed 31030 and the same player start.
Internal two-sided cell boundaries have no middle texture, so openings stay
visually open as well as physically passable. The eight multi-view frames
sample the first room, doorway/corridor, and second room. Three short-interval
view pairs preserve RGB overlap for visual registration; the wider waypoints
show the route's room-to-room coverage. This is still a sparse input, with
unknown camera poses, and the capture does not provide reconstructed geometry.

The only inference inputs are the directories under `observations/`. Each has
a manifest with scene SHA-256 version, camera image dimensions and format,
nominal 90 degree FOV, explicit unknown pose, one-tic actions, frame tic/time,
and RGB PPM files. For the first-round single-image pilot, `single` deliberately
selects the predetermined survey frame at tic 225, a view containing the
independent barrel in the second room. This fixed waypoint makes the pilot
exercise a movable object from one RGB image; selection does not inspect engine
objects, coordinates, depth, or other diagnostics. The manifest records the
selected tic and hashes the unchanged source RGB bytes. `multi` has sparse survey
frames; `video` keeps the continuous survey segment from observation index 180
through the end of the route (122 frames), covering the second room and its
independent barrel. The additional `room_video` package contains every survey
observation from the first captured frame at tic 1 through the final frame at
tic 302 (302 frames total), including the first room. Both stay in chronological
order at 35 Hz and use lossless FFV1 `rgb.mkv`; each manifest's ordered frame
records provide the tics for alignment, and `room_video` also records its frame
count. `held_out` contains its own separate continuous frames for evaluation
only. ViZDoom's weapon
overlay is disabled through
`set_render_weapon(False)` before engine initialization.

`diagnostics/` contains the generated WAD and `engine.json` with player
coordinates, camera pose/view height, private doorway and fixed-column scoring
landmarks, object locations and depth hashes. Never pass that
directory to a reconstruction process. The scene hash in each input manifest
identifies the version, but cannot recover the map. Engine pose and depth are
diagnostic truth; the RGB camera pose remains unknown to inference. This
scenario uses Doom geometry and props, so it does not establish independent
movable-body physics truth. The local run validates capture and navigation;
no A800 deployment is performed here.

## Optional corridor revisit development input

`capture.py capture-loop-dev OUTPUT_DIR` adds `observations/loop_dev` to a new
capture while preserving the original packages and held-out route. Its 517
chronological RGB frames cross the doorway three times, with forward views
revisiting the same corridor from nearby positions. The route runs beside the
fixed column without colliding with it. The optional package has unknown
camera pose and lossless FFV1, like `room_video`; private positions remain in
`diagnostics/` for post-capture route checks only. This extra development input
can test RGB loop closure and pose continuity. It does not replace the required
302-frame `room_video` input or independent held-out evaluation.
`room_video_floor_vo.py` accepts this explicit route as a diagnostic input;
its output remains a pose diagnostic, not a fused room claim.

`capture.py capture-loop-dev-v6 OUTPUT_DIR` separately adds
`observations/loop_dev_v6` (519 frames). A two-tic side step before the return
leg moves it farther from the fixed column while retaining three doorway
crossings. The original RGB frame files and manifests remain byte-identical; this
route is development input and does not replace `room_video` or held-out data.
`capture.py capture-loop-dev-v7 OUTPUT_DIR` preserves V6 and ends the final
leg earlier, before its lower-image floor evidence disappears. It retains
three doorway crossings and is likewise development input only.

## Development object survey

The same scene also has an `object_survey` action route for diagnosing
multi-view object reconstruction. It follows the original survey into the
second room, then moves and turns around the independent barrel. Its
`observations/object_multi` package contains 12 uniformly spaced RGB frames
from this route and declares `mode: sparse-multiview`, so the DA3 and SAM2
stages can read it directly. `observations/object_video` contains the
continuous matching segment and lossless FFV1 video. Camera pose, depth,
object positions and map geometry remain only in `diagnostics/`.

This is an additional **development input**, chosen to increase visible
coverage of the prop. It does not replace the room-wide survey or held-out
route and cannot be used to claim held-out or full-scene acceptance. The
fixed frame selection uses route time only; it does not read engine object
positions or segmentation labels during capture or inference.

## Doom multi RGB to DA3 scene/replay/proxy

`multi_da3_chain.py` validates the original eight-frame `observations/multi`
package, copies its PPM files byte-for-byte, adds
`mode: "sparse-multiview"` to a derived manifest, and runs the shared DA3
observation, scene, semantic replay, and neutral RGB proxy stages. It does not
edit the source package. The output lineage retains the source manifest hash,
camera metadata, ordered frame records, tics, and source RGB hashes; `check`
recomputes those values and verifies the output inventory and chain.

```sh
python3 experiments/doom_indoor/multi_da3_chain.py run \
  path/to/pwm31-run/observations/multi path/to/actions.json \
  path/to/local-da3-weights path/to/doom-multi-da3-chain --device cpu
python3 experiments/doom_indoor/multi_da3_chain.py check \
  path/to/doom-multi-da3-chain
```

The provider-backed contract test uses synthetic DA3 predictions and does not
load model weights:

```sh
python3 -m unittest experiments.doom_indoor.test_multi_da3_chain -v
```
