# Head pipeline scripts

Run the commands from the Supergeil project directory. Start with one front portrait, or add left and right three-quarter portraits of the same person.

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

The fitted head is a textured mesh. Areas outside the visible photos use an estimated skin color, and a hairstyle would be a separate 3D asset.
