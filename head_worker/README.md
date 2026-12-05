# The Python worker

A small local program that does the two heavy builds of the demo:

- **A 3D head** from one to three face photos (`service.py`).
- **A 3D garment** from one clothing photo (`garment_pipeline.py`).

The website never talks to the worker. It talks to the local server in [`../server/`](../server/README.md), and
the server passes each build to the worker: `server/src/avatarRoutes.ts` for heads and
`server/src/garment3dRoutes.ts` for clothes.

**This is demo code. It has only run on one Apple Silicon Mac, and nobody has installed it on a second computer
yet.** The list under "What it needs" comes from reading the code. Expect to fix things on a new computer.

## How it starts

You do not start it by hand. `npm start` in `server/` looks for a worker at `http://127.0.0.1:7788`. When none
answers, the server starts one itself (`ensureHeadWorker` in `server/src/main.ts`) with the Python of the
folder `.venv/` in the repo root. Without that folder the server prints a warning and runs without the worker:
the two builds then answer with an error, everything else works.

To start it by hand, run this in the repo root:

```bash
.venv/bin/python head_worker/service.py --port 7788 --preload
```

`--preload` loads the 3D model at start. Without it, the first build loads the model and takes longer.

## What it needs

None of this is in the repository. The folder `models/` is in `.gitignore`.

| What | Where the code looks for it |
| --- | --- |
| An Apple Silicon Mac | The 3D model runs on the Mac's graphics chip (`device="mps"` in `service.py`). |
| Python 3.12 with the packages the files import | `.venv/` in the repo root. The main ones: `flask`, `openai`, `torch`, `numpy`, `pillow`, `scipy`, `trimesh`, `opencv-contrib-python`, `mediapipe`, and what Hunyuan3D needs. **There is no requirements file for the worker yet.** The `requirements.txt` in the repo root belongs to the older head scripts and does not cover it. |
| The source code of Hunyuan3D-2 | `models/src/Hunyuan3D-2-main/` |
| The model files of Hunyuan3D-2mini | `models/Hunyuan3D-2mini/`, with the subfolder `hunyuan3d-dit-v2-mini-turbo` |
| The MediaPipe face model | `models/face_landmarker.task` |
| A body model of each mannequin, for fitting clothes | `models/human_base_meshes/male_relaxed_body_ref.glb` and `female_relaxed_body_ref.glb`. `scripts/build_realistic_mannequins.py` makes them. |
| Blender | `/opt/homebrew/bin/blender`. This path is fixed in `service.py`. The code ran with Blender 5.3. |
| An OpenAI key | `OPENAI_KEY` in the file `.env` in the repo root, the same key the server uses. |

## What leaves this computer

**The photos go to OpenAI.** Say so to anyone whose photos you use.

| Build | What is sent to OpenAI's image model |
| --- | --- |
| Head | The face photos, to redraw them as even studio photos (three calls). Then the redrawn photos, to draw two side views and a back view (three calls). |
| Garment | The clothing photo is sent to OpenAI's image model when it is not a clean cutout with a transparent background yet (one call). While the 3D mesh is built, a small preview of the cutout is also sent once to `gpt-6-luna` to classify its category and cut for 3D fitting. |

Everything else runs on this computer. OpenAI bills every call.

## How a head build runs

`execute_head_job` in `service.py` runs these steps. The step number is what the website shows.

| Step | What happens |
| --- | --- |
| 0 | OpenAI redraws the face photos. A missing angle is drawn from another photo. |
| 1 | OpenAI draws the side and back views. At the same time Hunyuan3D shapes the head from the front photo. |
| 2 | Blender cleans the mesh and unwraps it, so that a picture can be laid on it (`experiments/head_lab/prepare_uv_head.py`). |
| 3 | The photos are painted onto the head, and the result is saved as `head_v9_pbr.glb` (`experiments/head_lab/bake_pbr_head_v9.py`). |

Steps 2 and 3 run scripts from [`../experiments/head_lab/`](../experiments/head_lab/). Those are the scripts of the
experiments that led to this pipeline. `bake_pbr_head_v9.py` imports functions from the versions `v4` to `v8`, so
all six files are needed. Do not delete an older version without checking that import chain. Joining them
into one file is an open task.

The folder `experiments/head_lab/` also holds photos and heads of real people on the computer that ran the
experiments. They are in `.gitignore`. Never commit them: the repository is public.

## How a garment build runs

`execute_garment_job` in `service.py` runs these steps. The work itself is in `generate_3d_garment_glb`
(`garment_pipeline.py`).

| Step | What happens |
| --- | --- |
| 1 | The photo is normalized: it becomes `cutout.png`, a clean cutout of the garment. A photo that is one already is only copied. A studio photo on plain white or plain black is cut out on this computer. Any other photo goes to OpenAI's image model. |
| 2 | Hunyuan3D shapes the garment from the cutout. Then it is fitted to the male and to the female mannequin, and the two `.glb` files are written. |
| 3 | The garment is ready. |

At the start of step 2 the worker sets `cutoutReady` in the build's answer. The website does not wait for the 3D
garment: it shows the cutout at once and lets a model name the garment from it, while step 2 runs.

## Things to know before you change something

- **One build at a time.** Head builds and garment builds share one lock (`GPU_LOCK`). A second build waits.
- **The worker keeps its builds in memory.** After a restart it has forgotten every build, also the running ones.
- **The worker trusts its caller.** It reads and writes the folders that the request names. So it listens on
  `127.0.0.1` only, and only the local server may call it. Do not make it reachable from the network.
- **A head must only get the face of its own build.** `bake_pbr_head_v9.py` stops with an error when the photos
  of the build are missing. Do not add a fallback to other photos.

These values exist in two places and must stay equal:

| Value | In the worker | On the other side |
| --- | --- | --- |
| The port `7788` | The default of `--port` in `service.py` | `HEAD_WORKER_URL` in `server/src/config.ts` |
| The step numbers 0 to 3 of a head build | `execute_head_job` in `service.py` | `BUILD_STATUS_LINES` in `web/src/components/mirror/MirrorViewport.tsx`, `HEAD_BUILD_STEP_BUBBLES` in `web/src/explainer/explainerBubbles.ts`, and `FIRST_STEP_WITH_NORMALIZED_FACES` in `server/src/avatarRoutes.ts` |
| The file names `selfie_<angle>_normalized.png` | `normalize_three_angles` in `service.py` | `normalizedFaceFile` in `server/src/avatarRoutes.ts` |
| The fields of a finished head (`headGlbPath`, `neckSkinHex`) | `result` in `execute_head_job` | `WorkerJobResponse` in `server/src/avatarRoutes.ts` |
| The field `cutoutReady` of a garment build | `report_cutout_ready` in `execute_garment_job` (`service.py`) | `WorkerGarmentJob` in `server/src/garment3dRoutes.ts` |
| The files of a finished garment (`cutout.png`, `garment_male.glb`, `garment_female.glb`) and its fields | `generate_3d_garment_glb` in `garment_pipeline.py` | `WorkerGarmentJob` and the two file routes in `server/src/garment3dRoutes.ts` |

## The routes

Only the local server calls them.

| Call | Answer |
| --- | --- |
| `GET /health` | `{ "ok": true, "modelLoaded": true }` |
| `POST /jobs/head` with `{ "jobId", "userDir", "faces": { "front", "left", "right" } }`. The values are file paths. | Status 202 and the new build. |
| `POST /jobs/garment` with `{ "jobId", "workDir", "imagePath", "filename" }` | Status 202 and the new build. |
| `GET /jobs/<jobId>` | The build: `status` (`queued`, `running`, `ready` or `failed`), `step`, `message`, `error`, and `result` when it is ready. A garment build also has `cutoutReady`. |
