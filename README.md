# Supergeil

Supergeil is a smart mirror project for trying on clothes virtually. Users create a 3D avatar of themselves, then upload clothing photos to see how each item looks on their avatar.

## Run the demo

The demo has two parts: the local server in [`server/`](server/README.md) and the website in [`web/`](web/README.md). Install the packages of both parts once:

```bash
npm install --prefix server
```

```bash
npm install --prefix web
```

Create your settings file once. Copy [`.env.example`](.env.example) to `.env` in the repo root and fill in the values. The example file explains each value and says which ones are required:

```bash
cp .env.example .env
```

Then start both parts with one command in the repo root:

```bash
npm run dev
```

`bun run dev` does the same. Every line of the output starts with the name of its part, `[server]` or `[web]`. Open the address that the website prints: <http://localhost:5173>. Press Ctrl+C to stop both parts.

If one part stops by itself, the command stops the other part too and fails. The last lines of that part say why. The usual reason is a port that is already in use: another copy of the server or of the website is still running, for example in another terminal. Stop that copy first. The error names the port, and `lsof -i :5173` shows the program that holds port 5173.

The command runs [`scripts/dev.mjs`](scripts/dev.mjs). That script only runs each part's own start command. To start one part alone, see the README of the part. [`.env.example`](.env.example) lists every value that the parts read from the `.env` file.

## Planned features

### Minimum viable product (MVP)

- Create an account.
- Generate a photorealistic 3D head from uploaded face photos.
- Automatically select a mannequin size based on the user's gender, height, and weight.
- Try on clothes virtually using uploaded clothing photos.

### Version 1 (V1)

- Track body movement with a webcam.
- Get feedback on outfits from six stylists, each with a custom voice and music.
- Control the mirror by voice.

## Tech demo

The first milestone is a working try-on with a saved avatar. Once it works, measure the time from submitting a new clothing photo to seeing the item on that avatar. Under 60 seconds is the ideal target for this clothing step. [Localhost demo architecture and implementation plan](docs/localhost-demo.md)

### Website

- React
- Three.js

The website is in [`web/`](web/README.md). The design system it is built from is in [`design/`](design/readme.md).

The local server is in [`server/`](server/README.md). It stores each user's gender, height and weight in a SQLite database, starts the voice control sessions, and names uploaded clothing photos with an OpenAI model.

[`shared/`](shared/) holds the code that the website and the server both import: the fixed lists of garment categories and tags.

### 3D head pipeline

1. Start with a front photo of the user. Add left and right three-quarter photos when available.
2. Use the reference photos to create one transparent sheet showing the head turned 45 degrees to the viewer's left, facing forward, and turned 45 degrees to the viewer's right. [Final face normalization prompt](prompts/face-normalization.txt)
3. Generate the photorealistic 3D head once on Alex's MacBook Pro with an M5 chip and 32 GB of RAM. Save it with the user's avatar and reuse it for every outfit.

### Body pipeline

Generate adjustable 3D mannequins. Use the user's gender, height, and weight to set the mannequin's shape.

### Clothes pipeline

1. Use an image model to normalize the uploaded clothing photos.
2. Use a fast model to turn those photos into 3D clothing models.

### Potential tools

- FASHN VTON v1.5

## License and third-party assets

Supergeil’s original source code is available under the [MIT License](LICENSE). Third-party software, model weights, and assets are subject to their own terms, not this repository’s MIT license.

The [head and garment worker](head_worker/README.md#what-it-needs) uses Tencent’s Hunyuan3D-2mini. Its [community license](https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE) does not grant rights in the EU, UK, or South Korea and restricts use, distribution, and display of model outputs outside its permitted territory. This matters for the bundled demo garments, which were generated with Hunyuan3D. Obtain separate permission or replace the model and affected assets before using them in those markets.

The [live body tracking](web/README.md#what-is-real-and-what-is-simulated) runs in the browser with MediaPipe and does not require the Hunyuan worker. It can be demonstrated with independently licensed mannequin and garment assets.
