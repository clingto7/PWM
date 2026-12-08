# FIRE3D indoor reconstruction trial

Run the official single-image protocol on release example `003025` first. The PWM cases are `webots_single_room` and `webots_tabletop_room`. Give each scene and input source its own run directory. Keep the experiment branch and revision in the output path.

| Input | Repository or artifact | Pinned revision |
|---|---|---|
| FIRE3D code | xiahongchi/Fire3D | `2368dd2f3909120cf90bbf8a17807abe9c41e600` |
| FIRE3D weights | hongchi/Fire3D model | `84d4246ba2a0f47c8b93fd9dd65a67d354afd668` |
| Release sample | hongchi/Fire3D dataset | `fb1881eb65bf327d64a43abf798691e99f736036` |
| Pi3 code | yyfz/Pi3 | `a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99` |
| Pi3 weights | yyfz233/Pi3 model.safetensors | `ae722e7039287d0c8fde9f11f197f804f44b510c` |

The FIRE3D release downloader verifies each file against its manifest. The model manifest SHA-256 is `49ff39f2017ae754b9276d4a09e87016a47a11df9de10bccdd5567a73e510bea`. The Pi3 weight SHA-256 is `33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d`.

## Release sample

Use an isolated install of the pinned FIRE3D checkout. Set `official_data` to the data destination, `run_dir` to a fresh output directory, and `gpu` to the allocated device. The upstream tools resolve model files under `checkpoints/Fire3D` in their checkout.

```sh
fire3d download --models --model-revision 84d4246ba2a0f47c8b93fd9dd65a67d354afd668
fire3d download --data --dataset single_image --scene-id 003025 \
    --data-revision fb1881eb65bf327d64a43abf798691e99f736036 --data-root "$official_data"
fire3d infer --dataset single_image --scene-id 003025 --data-root "$official_data" \
    --gpu "$gpu" --output-root "$run_dir" --skip-render
```

`--skip-render` performs perception and mesh reconstruction. The separate upstream rendering step requires Blender. Inspect `summary.json`, the stage logs, and `resolved_protocol.json` in the run directory.

For an isolated A800 installation, apply `patches/flexgemm-build-cache.patch` to a local build copy of FlexGEMM at `6dd94a859c26ee8246888502eada3dd8ad85532e`. Set `FLEX_GEMM_AUTOTUNE_CACHE_PATH` to an absolute JSON path inside the assigned workspace for both wheel building and inference. The patch makes the installer honor the same cache setting as the published runtime.

The A800 environment uses Python 3.10.20, PyTorch 2.7.1+cu128, CUDA Toolkit 12.8 and cuDNN 9.7.1. From the experiment directory containing `upstream/`, `envs/` and `cache/`, select the installed environment and its caches in a new shell.

```sh
export PATH="$PWD/envs/fire3d/bin:$PATH" PYTHONNOUSERSITE=1
export CUDA_HOME="$PWD/envs/fire3d" TORCH_HOME="$PWD/cache/torch"
export XDG_CACHE_HOME="$PWD/cache/xdg" TRITON_CACHE_DIR="$PWD/cache/triton"
export MPLCONFIGDIR="$PWD/cache/matplotlib" TMPDIR="$PWD/tmp"
export FLEX_GEMM_AUTOTUNE_CACHE_PATH="$PWD/cache/flex_gemm/autotune_cache.json"
```

Once the perception checkpoint and DINO weights pass their release checksums, the upstream driver can run the detector while reconstruction weights are still downloading. Use the allocated GPU and absolute paths for `official_data` and `run_dir`.

```sh
(cd upstream && python eval/unified_percept_recon.py \
    --dataset single_image --scene-id 003025 \
    --protocol configs/inference/fire3d_single_image_v1.json \
    --protocol-input-root "$official_data/single_image" --gpu "$gpu" \
    --output-root "$run_dir" --skip-reconstruction --skip-render)
```

At the pinned revision this diagnostic can exit with status 2 after successful perception. The driver labels the scene `recon_skipped` and omits that label from its final success count. Check that the perception stage in `resolved_protocol.json` exited with 0 and that the scene has `oriented_bboxes.json`, `raw_oriented_bboxes.json` and `point_instance_masks.pkl`. Once all weights are verified, resume the full `fire3d infer` command with the same input, output root and `--skip-existing` to reuse the detector outputs.

## PWM inputs

Run the following commands from the PWM experiment checkout. Each FIRE3D data root contains a child named `single_image`. The Webots diagnostic accepts the original capture directories with paired RGB and depth, checks the JPEG hashes against the PWM input manifest, and uses the level cameras of the two indoor scenes.

```sh
python experiments/fire3d/prepare_webots_diagnostic.py \
    --single "$single_capture" --tabletop "$tabletop_capture" \
    --output "$diagnostic_data/single_image"
```

The single-RGB path reads one original JPEG and the Pi3 checkpoint. Set `scene` to one of the two case IDs and `pi3_data` to a separate directory for that case. Pi3 estimates the camera intrinsics and point map. It fills rejected grid cells from the nearest valid Pi3 point so the perception stage receives one point per image feature. The saved validity mask excludes these fills from depth evaluation. Output scale remains in model units until assessed independently.

```sh
PYTHONPATH="$pi3_checkout" python experiments/fire3d/prepare_pi3_rgb.py \
    "experiments/scene_pipeline/inputs/$scene.jpg" --weights "$pi3_weights" \
    --device cpu --output "$pi3_data/single_image"
```

Set `case_data` to the diagnostic or Pi3 data root. Use a fresh `run_dir` for each invocation. The same inference command accepts either source.

```sh
fire3d infer --dataset single_image --scene-id "$scene" --data-root "$case_data" \
    --gpu "$gpu" --output-root "$run_dir" --skip-render
python experiments/fire3d/audit_composition.py \
    "$run_dir/reconstruction/$scene/appearance"
```

The composition audit checks the assembled GLB against its canonical instance meshes and recorded world poses. It reports the background and individual foreground candidates. Physical acceptance additionally requires evidence for the floor, trustworthy interaction boundary, separate collision bodies, and an actual contact replay.
