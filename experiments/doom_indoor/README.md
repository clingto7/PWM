# Indoor ViZDoom RGB capture (issue #31)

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
frames; `video` has the continuous survey segment from observation index 180
through the end of the route (122 frames), covering the second room and its
independent barrel. It does not package the whole survey. The segment stays in
chronological order at 35 Hz and uses lossless FFV1 `rgb.mkv`; a consumer may
read that video or the manifest's PPM list in order. `held_out` contains its own
separate continuous frames for evaluation only. The video manifest's tic and
action list is authoritative for aligning decoded frames. ViZDoom's weapon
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
