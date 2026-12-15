# Head pipeline scripts

Run the commands from the Supergeil project directory. Start with one front portrait, or add left and right three-quarter portraits of the same person.

The [FLAME + FLUX option in Edit avatar](../head_worker/README.md#flame--flux) fits hair from the three photos and uses the generated front view as its reference. Use **Open .glb** in the same editor to preview a finished front-matched or refined head locally. Use the individual scripts when you want to inspect and approve the reference before continuing.

## Fit a head from the original photos

```sh
.venv/bin/python head_pipeline.py build front.jpg left.jpg right.jpg -o head.glb
```

The script accepts JPEG, PNG, and HEIC. It finds `FLAME2023Open.zip` or `flame2023_Open.pkl` in `models/` or Downloads. Use `--flame` to point to a different location.

## Inspect normalized lighting before fitting

```sh
.venv/bin/python head_pipeline.py normalize front.jpg -o front-normalized.png
.venv/bin/python head_pipeline.py build front.jpg --texture front-normalized.png -o head-normalized.glb
```

For multiple photos, run `normalize` on each and repeat `--texture` in the same order as the input photos. Use `build --normalize` to run the lighting step and export the head in a single command. The original photos determine facial landmarks and camera poses. Normalized images supply the texture. FLUX provides a lighting reference, and the script applies its broad changes in brightness to the original pixels.

## Face reference sheet

The final face normalization prompt takes one or more reference photos together and requests a single transparent sheet with left, front, and right views. Use the sheet as a visual reference. The `--texture` input above expects one image aligned to its source portrait. [Final face normalization prompt](../prompts/face-normalization.txt)

## Local model files

- `models/face_landmarker.task` and `models/mediapipe_landmark_embedding.npz` are needed for head fitting.
- `FLAME2023Open.zip` from the FLAME project contains the template and its terms. The GLB carries its attribution.
- `models/normalizer-env` runs MFLUX 0.24.0. `models/flux2-klein-4b-q4` holds the pre-quantized `mflux-community/flux2-klein-4b-mflux-q4` weights at revision `794cd159538149ad9830848508c31f0ea7088e58`. These are needed for `normalize` and `build --normalize`.

## Add hair and blend the face edges

```sh
.venv/bin/python head_pipeline.py build front.jpg left.jpg right.jpg \
  --hair photo --blend-seams -o head-with-photo-hair.glb
```

Install the mesh and segmentation dependencies below before using `--hair photo`. The fitted cameras project each photo's hair mask onto the head. If fewer than two views show enough hair, the fit proceeds without a separate hair mesh. The old `--hair curls` preset is still available by explicit request on the command line. `--blend-seams` blends the photographed skin into the scalp and neck.

## Refine the hair and skin with image generation

On Macs with at least 16 GB of memory, each stage loads the offline model once for all missing views, encodes each distinct prompt once, and releases the text encoder before generating pixels. This uses the MFLUX 0.24.0 Python API. On smaller Macs, for a single missing view, or if the batch process fails, the scripts use the low-memory CLI for any remaining views. Both paths use the same local weights, four steps, 512 × 512 pixels and the same seeds.

Install the mesh extraction dependency and Google's local selfie segmenter alongside the existing FLUX weights.

```sh
uv pip install --python .venv/bin/python 'scikit-image>=0.25,<0.27'
curl -fL 'https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass/resolve/main/selfie_multiclass_256x256.tflite' \
  -o models/selfie_multiclass_256x256.tflite
```

Run the refinement with the front photo first and match the left and right photos to the direction the face points in each image.

```sh
.venv/bin/python head_imagegen.py head-with-photo-hair.glb \
  --guides flux-views --photos front.jpg facing-left.jpg facing-right.jpg \
  -o head-imagegen.glb --preview head-imagegen-preview.png
```

The script renders three views, edits them with local FLUX, and aligns the edits to the fitted face. It keeps the hair shape and colour measured in the photos and blends the skin lighting near the face edges. The rear volume is estimated using the scalp and available views. Use a fresh guides directory for each person. To reuse edits for the same input GLB, keep the same guides directory and omit `--photos`.

## Match an approved FLUX front reference

```sh
.venv/bin/python head_front_match.py head-imagegen.glb flux-front.png \
  --sides flux-left.png flux-right.png -o head-front-match.glb
```

Use the native 512×512 front reference and the GLB with the FLUX hair. The script aligns the existing 3D depth to the reference, extends the neck to the visible neckline, and maps the reference colors across the hairline, face, and neck. The result is a closed surface with a saved orthographic front camera named `FLUX front`. The optional turn references supply color to the side and rear surfaces.

The script saves front and turned renders from the exported GLB and reports color error against the reference. The pixel match is measured on the hair and skin foreground. Reproducing the front view uses the saved camera and the GLB's baked lighting material. The turned shape is estimated from the earlier 3D depth and available reference views.

Check `refineHair` in the output metrics. If it is false, this GLB is the finished head. The script rounds the exposed neck, estimates the back from the fitted head and softens the outside edge of the mask. Only run the next two stages when loose hair is visible on both sides of the jaw.

## Refine loose hair in the turned views

```sh
.venv/bin/python head_side_refine.py head-front-match.glb \
  --sides flux-left.png flux-right.png -o head-side-refined.glb
```

Give the script an approved front-matched GLB and both of its native 512×512 FLUX turn references. It aligns each turn using facial landmarks, uses the silhouettes to constrain hair depth, and projects the side colors onto a higher-resolution rear texture. Wider turns reuse detail from the outer strands. The front texture and the front outline are preserved.

The script compares the original and new GLBs at the saved front camera before writing the result. It also writes a comparison PNG and reports the number of changed front pixels. The two sides guide the shape and color. The back is estimated.

## Add hair detail to the profiles and back

```sh
.venv/bin/python head_hair_detail.py head-side-refined.glb \
  --guides hair-detail-guides --style-views flux-left.png flux-right.png flux-front.png \
  -o head-hair-detail.glb
```

The script renders the approved head at 60° left, 60° right, and straight back. Local FLUX edits each render with the matching style reference. The script uses the profile outlines to refine hair depth and smooths abrupt changes in neck depth that can stretch the skin when turned. It projects visible strands and exposed side skin onto the rear texture. The rear appearance is estimated from the available photos.

To reuse the generated guides, keep `left-flux.png`, `right-flux.png`, and `back-flux.png` in the guides directory and omit `--style-views`. The output includes a before-and-after comparison and a pixel check at the saved front camera.

## Local Dust 2B experiment

[Dust 2B](https://huggingface.co/Sandflow/dust-research-v1-2b) writes a Python program that builds shapes with Sand3D. The weights have a CC BY-NC 4.0 license. [Sandflow lists limitations for people and textures](https://github.com/Sandflow-ai/comfyui-dust#limits). In our trial, three portraits produced a head without eyes. Four views of a finished head produced a face with misplaced features. A text description gave an editable mannequin that needed substantial manual shaping. Use the existing photo builds for likeness.

The [experiment](../experiments/head_lab/dust_head.py) runs outside the app on Apple silicon. Install the standard project environment first. Keep the model and the Blender exporter separate from it.

```sh
uv venv --python 3.12 models/dust-env
uv pip install --python models/dust-env/bin/python mlx-vlm==0.8.4 trimesh==4.12.2
models/dust-env/bin/hf download Sandflow/dust-research-v1-2b \
  --revision d5047525138039c800368888d3bb7713b209b3f0 --exclude 'assets/*' --local-dir models/dust-2b
git clone https://github.com/Sandflow-ai/comfyui-dust.git models/comfyui-dust
git -C models/comfyui-dust checkout 7f1299c365f0c254a5660881c7387cf643571c93
uv venv --python 3.13 models/sand3d-env
uv pip install --python models/sand3d-env/bin/python --require-hashes -r models/comfyui-dust/execute/requirements.lock
```

Choose one command per trial. Use one to four local images in the order you want Dust to see them, a single front-matched FLUX head, or an English description. The GLB option renders the four angles in the model card and measures the longest side in millimetres. For photos, omit `--size-mm` to let Dust estimate the size.

```sh
script=experiments/head_lab/dust_head.py
models/dust-env/bin/python "$script" generate photos flux-front.png flux-right.png flux-left.png --size-mm 418
models/dust-env/bin/python "$script" generate angles --head head-hair-detail.glb
models/dust-env/bin/python "$script" generate mannequin --text "A fashion mannequin head with an oval face, short neck and long brown curls." --size-mm 330
```

Each run writes plain text under `experiments/head_lab/out/dust/`, which Git ignores. **Review the generated code before exporting.** Run it only through the separate Sandflow executor. It checks allowed operations, restricts imports and runs Blender in a temporary process. On macOS this does not provide full operating system isolation.

```sh
cat experiments/head_lab/out/dust/photos.txt
.venv/bin/python "$script" export photos
.venv/bin/python "$script" mirror photos --hair golden_curl loose_strand
```

Replace the example hair prefixes with the mesh names in your program. Omit `--hair` for a bald head. The converter keeps hair separate so its length cannot set face size. It uses the largest remaining part for skin colour and embeds the opaque solid colours as small textures. It simplifies material finishes and adds no expression controls. Inspect the result from several angles.

In **Edit avatar → Open .glb**, select `photos-mirror.glb`. The original `photos.glb` keeps the Sand3D materials and hierarchy. Choose **Restore previous head** to end the local preview. For an edited version, copy the text to a new trial name before exporting.
