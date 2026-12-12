# Supergeil 2.0

A 3D fitting mirror for the browser. Dress the studio model, turn it around and compare two outfits on the same movement. A front portrait and a full-body photo can personalize the avatar.

## Run the demo

Use Node.js 24 or newer. From the project root, install the two JavaScript packages.

```bash
npm install --prefix server
npm install --prefix web
```

The bundled model, twelve demo pieces and local stylist suggestions work without an account, API keys or Python. For **new face and garment uploads**, set up the [local worker](head_worker/README.md) with Python 3.12 on macOS or Linux. These commands use the uv package manager. Skip the first line if you already have a compatible environment.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python head_worker/setup_models.py
```

Start the website and API together. Node starts the worker when it is installed.

```bash
npm run dev
```

Open [the mirror](http://localhost:5173). Press Ctrl+C in the terminal to stop it. The API uses port 8787 and the worker uses 7788. Keep the demo on your own machine. The guest upload routes do not require a login.

## Try it

1. Switch between the fitted and oversized black tees. Choose **Compare looks** to alternate between them, then pick **Before** or **Now** to hold a look.
2. Layer the cropped biker jacket over the hoodie. Switch between **Full look** and **Close-up** to inspect the collar and sleeves. Drag to turn or pinch to zoom. Street, Club and Gala each have their own lighting and optional music.
3. Choose **Ask stylists**. Select one of six opinions and press **Try it** to apply a wardrobe change. Undo with the arrow or Ctrl/Cmd+Z.
4. Start **Live movement** with a webcam. Move for a few seconds. Replay the movement or compare outfits to see both looks repeat the same sequence.
5. Under **Edit avatar**, add a clear front photo and optionally two side views. Add a separate full-body photo with feet visible and arms slightly apart. Upload one garment per image against a plain background. Clear cutouts work best.
6. To try an existing Supergeil 1 or 2 head, choose **Edit avatar → Open .glb**. The browser reads the 3D file with its embedded textures. Opening it makes no upload and leaves your saved head in place. Choose **Restore previous head** or reload to end the preview.
7. With the optional [studio tools](head_worker/README.md#4k-studio-head) installed on an Apple silicon Mac, choose **Edit avatar → 4K studio head**. Select the six prepared PNG views from one Supergeil 1 session to build a new head with animated eyes and mouth.

## What runs where

- [Web app](web/README.md) — React and Three.js render the mirror with WebGPU or WebGL. MediaPipe estimates proportions, joints and expressions in the browser. Replay holds up to three seconds of motion data in memory.
- [Local worker](head_worker/README.md) — Python fits a textured head and builds garment panels for both mannequins. Standard builds use the CPU. The worker stores a restartable queue in SQLite. Run `.venv/bin/python scripts/build_photoreal_demo_wardrobe.py` to rebuild the 24 demo models from [the cutouts](docs/demo-packshots.md).
- [API](server/README.md) — Node and SQLite manage jobs, accounts and saved wardrobes. Private data lives in the ignored `server/data/` folder. Guest uploads leave the wardrobe on reload. Generated clothing files may remain on the host.

To enable accounts, copy [.env.example](.env.example) to `.env` if needed and configure [Auth0](web/README.md#auth0-settings). Signed-in features can send garment cutouts, a rendered outfit image or microphone audio to OpenAI. Optional voice playback sends stylist text to ElevenLabs. See the [API guide](server/README.md) before enabling these services.

## Limits

This is a visual preview. Fit, fabric response and unseen surfaces are estimates. One image cannot establish exact garment measurements or show the back. The fabric uses springs and movement of the underlying body. Thick layers and extreme poses can still overlap. The avatar approximates hair and areas hidden from the camera.

## Checks

```bash
npm run typecheck --prefix server
npm test --prefix server
npm test --prefix web
npm run build --prefix web
.venv/bin/python -m unittest discover -s head_worker
```

## License and third-party assets

Supergeil’s original source code is available under the [MIT License](LICENSE). Third-party software, model weights and assets have their own terms.

The optional six-view studio build uses a separate local installation of Hunyuan3D-2mini. Standard photo builds and bundled demo meshes are independent of Hunyuan3D. Older account files and earlier releases may also contain Hunyuan3D outputs. Review [the original model license](https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE) before using the studio option or reusing those assets.
