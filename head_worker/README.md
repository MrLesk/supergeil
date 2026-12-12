# Local 3D worker

The Node server sends avatar and garment jobs to this worker on `127.0.0.1:7788`. Standard builds run on the CPU. A separate [studio option](#4k-studio-head) uses the graphics processor on an Apple silicon Mac. The worker reads local uploads and makes no network requests during a build. Other features of the website have their own data rules. See the [server guide](../server/README.md).

## What it needs

Use Python 3.12 on macOS or Linux. The worker uses a Unix file lock to prevent two processes from claiming the same jobs. Run these commands in the repository root with [uv](https://docs.astral.sh/uv/), the Python package manager. Skip the first command when `.venv` already exists.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python head_worker/setup_models.py
```

If you use pip, create the environment with `python3.12 -m venv .venv` and install the packages with `.venv/bin/python -m pip install -r requirements.txt`. Run the same setup script afterwards.

The setup script downloads two pinned MediaPipe models from Google and checks their SHA-256 file hashes. It skips valid files already installed under `models/`. The models are ignored by Git.

- `face_landmarker.task` finds facial landmarks and estimates the direction a face is looking.
- `selfie_multiclass_256x256.tflite` separates hair, skin, clothing and background.

The standard body and head geometry comes from the mannequin assets in [web/public/mannequins](../web/public/mannequins/). Keep those files with the worker. Standard builds work without Blender, a graphics card or an API key.

## Start and test

The local server starts the worker when the Python environment is present. For a manual start, run the following command from the repository root.

```bash
.venv/bin/python head_worker/service.py --port 7788 --preload
```

The optional `--preload` flag starts loading MediaPipe immediately. Without it, the first build that needs the models loads them. Run the offline tests with `.venv/bin/python -m unittest discover -s head_worker`.

## Building a head

Use one clear front photo. For more detail around the temples and jaw, add two views turned about 30 degrees to either side. Use even light, keep the hair in frame and show only one face in each photo. A large change in expression or lighting between views can leave visible seams. The worker accepts JPEG, PNG and HEIC photos. A face must be at least 100 pixels wide after resizing the longest image edge to at most 2048 pixels.

| Step | Worker action |
| --- | --- |
| 0 | Detect facial features and separate hair and skin. Save transparent previews as `selfie_<angle>_normalized.png`. A missing angle reuses the most frontal photo for preview only. |
| 1 | Align the views. Build a surface from the measured points when all three angles agree, or fit the reference head. Keep the neck aligned with the body. |
| 2 | Project the real photos onto the surface. Keep one exposure across the eyes and mouth, and blend side views around the edges. Estimate the skin colour for the neck. |
| 3 | Export `head.glb`, a 3D file with embedded textures and positions for the eye and mouth animations. |

[head_pipeline.py](head_pipeline.py) starts from the same reference head for all body types. With a clear front photo and a turned view, [portrait_camera.py](portrait_camera.py) estimates the position of each camera and matches the same features across the photos to estimate depth. It uses the 35 mm equivalent focal length when available and assumes 35 mm otherwise. Camera metadata stays out of the exported file.

For short hair and a clear view of both sides, [portrait_surface.py](portrait_surface.py) checks how well 468 facial points line up across the three photos. When they agree, it builds the face from those points, shapes the crown from the visible outlines and keeps the reference neck opening. The surface has one continuous texture with its seam at the back. A single photo, repeated angles, a cropped crown, longer hair or inconsistent measurements use the fitted reference head.

The worker reduces lighting differences before blending the photos. The front view supplies the eyes and mouth. The side views supply the cheeks and temples. A close phone shot gets a perspective correction around the eyes, nose and chin. The worker adds small reflections to open eyes and adjusts the corners of a closed mouth to match the photo.

The three-view surface adds individual strands directly to the measured hair. On the reference head, [short_hair.py](short_hair.py) adds a separate 3D layer when it can measure a raised, swept top and cropped sides. Longer hair uses a draped layer that ends above the neck joint. The back of the skull, ears, hidden hair and areas outside the photos are approximations. Glasses and other accessories may appear in the surface colour.

The reference landmarks and texture layout are calibrated for `DefaultHead_male_Mesh` in `male_realistic.glb`. When replacing that asset, check the landmarks and texture layout as well as the neck fit. The browser reads the `features` field on the portrait mesh for eye and mouth centres in metres.

## FLAME + FLUX

On an Apple silicon Mac, open **Edit avatar → Face → FLAME + FLUX**. Add one front photo and two photos turned about 30 degrees in opposite directions. Keep your hair, chin and neck in frame and wear your hair the same way in all three photos. The worker checks which way the face points, so mirrored photos work too. Select **Build avatar** and leave the worker running. Allow several minutes for three to six local image edits. The exact time depends on the Mac. For a quick fitting, **Standard** skips these edits.

If the front view shows loose hair along both sides of the jaw, the mirror shows a **3D preview** after the first three edits and the side fit. You can turn it and try on clothes while the last three edits refine the sides and back. Other builds finish after the first three edits. Only the finished head is saved to your account. If refinement fails, the previous saved head stays in place. The worker reports both `previewSeconds` and `totalSeconds` for a successful build.

The mirror fits FLUX heads to your profile height and keeps the chin above the neck joint. Changing height updates the fit of a saved or locally opened head without running FLUX again.

The [head scripts](../docs/head-scripts.md) fit a FLAME 2023 Open head to the three photos and estimate hair shape and colour from the visible hair in those photos. Local FLUX.2 Klein 4B creates the reference views. The back is an estimate and the result can differ from your source photos. The finished mesh rotates with the body and has no separate eye or mouth controls. Existing heads keep the hairstyle they were built with.

Install the standard worker first. Add the FLAME template, landmark mapping, MFLUX environment and local weights listed under [Local model files](../docs/head-scripts.md#local-model-files). Run `uv pip install --python .venv/bin/python 'scikit-image>=0.25,<0.27'`. Restart the server when the worker is idle. Check `curl http://127.0.0.1:7788/health` for `"flux": true`. The worker runs each script inside a private job folder and deletes the intermediate meshes and generated views when it finishes.

To try an existing finished head, use **Edit avatar → Saved 3D head → Open .glb**. Choose a self-contained export from the front match, side refinement or hair detail stage. The browser uses its embedded textures and keeps the file on this device. **Restore previous head** ends the preview. Previewing requires no FLAME or FLUX installation and does not replace the head saved in your account.

## 4K studio head

Use **Edit avatar → 4K studio head → Choose six PNGs** to rebuild a head from a Supergeil 1 studio session. Select all six prepared cutouts together. Check that they show the same person with a consistent expression. Use square PNGs with a transparent background, 512 to 2048 pixels wide. The first three must have the same dimensions.

| View | File name |
| --- | --- |
| Front | `selfie_front_normalized.png` |
| Left three-quarter | `selfie_left_normalized.png` |
| Right three-quarter | `selfie_right_normalized.png` |
| Left profile | `selfie_profile_left_90.png` |
| Right profile | `selfie_profile_right_90.png` |
| Back | `selfie_back_normalized.png` |

This option reconstructs a new surface from the front view with Hunyuan3D. Blender cleans the mesh and lays it out for texturing. The worker then fits the six cameras, creates 4096 × 4096 surface maps and locates the eyes and mouth for animation. It uses the supplied views as they are, including any details estimated during the original studio session. The usual one-to-three photo workflow stays available for phone shots. To try an existing finished head without saving a change, choose **Open .glb** instead.

The studio option appears when the local worker finds the additional tools. Use the existing Supergeil 1 installation or set up these dependencies in addition to the standard worker.

1. Install Blender with the `blender` command on the worker's path. The tested version is 5.3.
2. Place the Hunyuan3D-2 source tree under `models/src/Hunyuan3D-2-main/` so it contains `hy3dgen/shapegen/`. Use the source and weights from a trusted local installation.
3. Place `config.yaml` and `model.fp16.safetensors` in each of `models/Hunyuan3D-2mini/hunyuan3d-dit-v2-mini-turbo/` and `models/Hunyuan3D-2mini/hunyuan3d-vae-v2-mini-turbo/`.
4. Run `uv pip install --python .venv/bin/python -r head_worker/requirements-studio.txt` and restart the local server. The worker loads these models offline only when a studio build starts.

## Building a garment

Use a single centred item, ideally a transparent cutout or a front view against a plain background. Keep the arms separate from the body. A descriptive file name helps the worker infer the cut, material and category. These are estimates.

1. [garment_pipeline.py](garment_pipeline.py) prepares `cutout.png`. It can use the existing transparency, remove a plain background, identify clothing on a person, or separate a flat garment using foreground and background colours.
2. The worker marks `cutoutReady` so the server can show the preview. [garment_pattern.py](garment_pattern.py) measures the silhouette, and [garment_mesh.py](garment_mesh.py) fits a garment to each mannequin. The texture uses the front photo and estimates the unseen back.
3. The worker saves `garment_male.glb` and `garment_female.glb`.

## Jobs and privacy

Only the local server should call these routes. Keep the worker bound to the loopback address. Each request must use a unique job ID and files inside its own folder under `server/data`.

| Request | Purpose |
| --- | --- |
| `GET /health` | Check `ok`, `modelLoaded`, `studio` and `flux` availability and protocol version 2. |
| `POST /jobs/head` | Queue `jobId`, `userDir` and a `faces` object with the supplied front, left and right file paths. Set `flux` to boolean `true` for a three-photo FLAME + FLUX build. A complete studio set also includes `profile_left`, `profile_right` and `back`. |
| `POST /jobs/garment` | Queue `jobId`, `workDir`, `imagePath` and optional `filename`. |
| `GET /jobs/<jobId>` | Read the status, step, message and available results. A failed portrait may include a safe `errorCode`. |

[job_queue.py](job_queue.py) stores job state in `server/data/worker-jobs.sqlite` and runs one build at a time. Queued work survives a restart. A job interrupted while running is marked failed. Submit a new job to retry it.

The worker removes each job's raw uploads after success or failure. It checks hourly for finished head jobs older than 24 hours and removes those temporary heads and previews. A head saved to a signed-in account remains in the server database. Keep all uploads, results and model files out of the public repository.
