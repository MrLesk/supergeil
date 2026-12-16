# Supergeil

**A virtual fitting mirror in your browser.** Layer clothes on a 3D model, turn it around and compare two outfits on the same movement. Start with the built-in wardrobe or make an avatar with your own proportions, face and hair.

[Run the demo](#run-the-demo) · [Try a look](#try-a-look) · [Make it yours](#make-it-yours) · [Set up FLAME + FLUX](head_worker/README.md#flame--flux)

![Supergeil in the Street studio with the sun print hoodie, ecru trousers and the twelve-piece wardrobe](docs/images/mirror.jpg)

## Run the demo

Use **Node.js 24+** and npm on macOS or Linux. The demo includes a [synthetic studio model](docs/demo-packshots.md#studio-model), twelve garments and six stylist perspectives. You can try it without an account, API keys, Python or model downloads.

```sh
git clone https://github.com/MrLesk/supergeil.git
cd supergeil
npm ci --prefix server
npm ci --prefix web
npm run dev
```

Open [localhost:5173](http://localhost:5173) in a browser with WebGL 2 or WebGPU. Press **Ctrl+C** in the terminal to stop the app.

## Try a look

1. **Compare the cut.** Select **Fitted black tee**, then **Oversized black tee**. Choose **Compare looks** and switch between **Before** and **Now** to see how the sleeves and hem change.
2. **Check the layers.** Add the **Cropped biker jacket**. Drag to turn, scroll or pinch to zoom, and use **Close-up** to check the collar. Change the light with **Street**, **Club** or **Gala**.
3. **See it move.** Enable **Live movement** with a webcam. Turn your shoulders or raise an arm. Replay up to three seconds of motion to compare two looks on the same pose.
4. **Get a second opinion.** Open **Ask stylists**, choose a suggestion and press **Try it**. Undo a change with **Ctrl/Cmd+Z**.

See the [illustrated walkthrough](docs/localhost-demo.md) for a second look with the camel coat.

## Make it yours

| What you want to do | In the mirror | What you need |
| --- | --- | --- |
| Change your proportions | **Edit avatar → Body details** or add a full-body photo | Browser only. Signed-in users edit measurements in **Account**. |
| Preview a saved head | **Edit avatar → Open .glb** | A Supergeil head with embedded textures. **Restore previous head** ends the preview. |
| Build a face and hair | **Edit avatar → Face · FLAME + FLUX** | [Local models on an Apple silicon Mac](head_worker/README.md#flame--flux) and three portraits |
| Add your own clothes | **Add clothes** or drop a photo on the mirror | [Python worker](head_worker/README.md#install-the-worker) and one garment per image |
| Keep a wardrobe across visits | Sign in before uploading | [Auth0 setup](web/README.md#auth0-settings) |

### How your avatar is built

Take a front photo, then turn about 30° to each side. Keep your hair, chin and neck in frame and use even light. Select **Build avatar** and allow several minutes.

**FLAME** fits a 3D head to facial landmarks across the three photos. The visible hair in the photos guides its shape and colour. **FLUX.2 Klein** refines the views on the local Mac. **Three.js** renders the finished head on the mannequin and adjusts its position as you change height. A separate body photo can improve the proportions.

The mirror is a visual guide. Unseen surfaces, hair volume and fabric movement are estimates. Clothing can overlap in extreme poses. The generated head turns with the body and keeps a fixed expression.

## Privacy and setup

The browser processes live movement, full-body photos and local GLB previews. Face and garment uploads go to the server running the mirror. Guest builds are temporary in the interface. Some generated files can stay on the host. **Keep the guest upload routes private.** See [storage and retention](head_worker/README.md#jobs-and-privacy).

Optional signed-in features can send garment cutouts, an outfit image or microphone audio to OpenAI. Optional voice playback sends stylist text to ElevenLabs. See the [API guide](server/README.md) and [example settings](.env.example) before enabling them.

## Development

| Component | Role | Local port |
| --- | --- | --- |
| [React + Three.js](web/README.md) | Mirror, wardrobe, camera and motion replay | 5173 |
| [Node.js + SQLite](server/README.md) | Accounts, saved wardrobes and build requests | 8787 |
| [Python worker](head_worker/README.md) | [FLAME + FLUX](docs/head-scripts.md) and 3D garments | 7788 |

```sh
npm run typecheck --prefix server
npm test --prefix server
npm test --prefix web
npm run build --prefix web
# With the Python environment installed
.venv/bin/python -m unittest discover -s head_worker
```

## Licenses

Supergeil’s original source code is [MIT licensed](LICENSE). Third-party assets and model files have separate terms. Check [FLAME 2023 Open](https://flame.is.tue.mpg.de/modellicense.html), [FLUX.2 Klein](https://huggingface.co/mflux-community/flux2-klein-4b-mflux-q4) and the [landmark mapping source](https://github.com/Zielon/metrical-tracker/blob/c2a517244759d7eeaa0e84893d6748e75293f81a/LICENSE). **The mapping repository lists non-commercial research terms.** Check permission before commercial use. For heads saved with earlier releases, also check the terms of the model that produced them, including [Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE) where applicable.
