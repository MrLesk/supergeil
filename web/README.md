# Supergeil website

The fitting mirror: one screen with the avatar, the wardrobe dock and a first-run setup wizard.
It is built from the design system in [`../design/`](../design/readme.md).

## Run it

The usual way is one command in the repo root. It starts the local server and the website together:
see [Run the demo](../README.md#run-the-demo).

To start only the website:

```bash
cd web
npm install
npm run dev
```

Then open <http://localhost:5173>. The port is fixed so it matches the local Auth0 settings.
For a shareable HTTPS link to this dev server, see the [Cloudflare Tunnel setup](../docs/cloudflare-tunnel.md).

Select **Get outfit feedback** in the mirror or during signed-in setup. GPT reviews start once your signed-in mirror
shows an avatar wearing clothes. You can also open the critics in the demo. The mirror sends a JPEG of the rendered
avatar to the local server. GPT reviews the frame and writes six imagined critiques, one per personality. The pop-up
shows the frame used for the review. The feature uses the server's `OPENAI_KEY`.

Each critic explains a verdict using visible details. A strong outfit can get praise alone. A weak outfit gets a
roast of the styling and one concrete fix.

Select **Listen** on a comment to hear it with that critic’s assigned ElevenLabs voice. It uses the server’s
`ELEVENLABS_KEY`. On a smaller screen, select a critic first to see their comment and Listen button.

The website sends its `/api` calls to the server in [`../server/`](../server/README.md) (see `API_SERVER` in
`vite.config.ts`). Without the server, the demo studio still works. A signed-in user then sees the message
"Your details did not load." Voice control, outfit feedback and the naming of uploaded clothes also need the server.

The site reads two values from the `.env` file in the repo root: `AUTH0_TENANT_DOMAIN` and `AUTH0_CLIENT_ID`.
Both are public values. The site does not use the client secrets, and they must never be added to `vite.config.ts`.

Other commands: `npm run typecheck` checks the TypeScript types. `npm run build` checks the types and builds the site into `dist/`.

## Auth0 settings

In the Auth0 dashboard, under Applications > the app > Settings:

- Application Type: Single Page Application
- Allowed Callback URLs, Allowed Logout URLs and Allowed Web Origins: `http://localhost:5173`

## What is real and what is simulated

| Part | State |
| --- | --- |
| Sign-in and sign-out | Real, through Auth0's hosted login page. |
| Gender, height and weight | Real. Saved per user in the SQLite database of the local server in [`../server/`](../server/README.md). The gender picks the male or the female mannequin. Height and weight make it wider or slimmer. The demo studio has no body details and shows the male mannequin. |
| Backdrop choice | Real. The browser remembers it per user (localStorage). For a signed-in user it is also saved in the SQLite database of the local server, so it is the same on every device. |
| Music | Real. One looping track per backdrop. It starts off and is not saved, because browsers only allow sound after a click. |
| Live movement | Real. MediaPipe Pose Landmarker tracks the body in the webcam picture, inside the browser. The mannequin follows the lean and the twist of the upper body, the head (it turns, nods and tilts), and both arms and legs. Arms and legs bend at the elbows and the knees, and the arms can cross in front of the body. The lower foot stays on the floor. The clothes are bound to the same skeleton, so they move with the body. |
| Face photos by webcam | Real. MediaPipe Face Landmarker tracks the face in the webcam picture, inside the browser. A guide tells the user to move closer or back and to turn the head 45 degrees to each side, and it takes the three photos by itself. A button below the preview takes a photo by hand. |
| Body photo by webcam | Real. MediaPipe Pose Landmarker tracks the body in the webcam picture, inside the browser. A guide tells the user to step back or come closer until the whole body fits in a frame, and it takes the photo by itself. A button below the preview takes the photo by hand. |
| Voice control | Real, for signed-in users. "I want to wear the blue jeans" puts the garment on the avatar. It uses OpenAI's voice model GPT-Live, and OpenAI bills every minute it is on. See [Voice control](#voice-control). |
| Names and tags of uploaded clothes | Real, for signed-in users. An OpenAI model looks at the normalized picture of each garment (the clean cutout from the 3D build, not the raw photo) and gives the garment a name, a description, a category and tags. OpenAI bills every picture. See [Names, tags and the filter](#names-tags-and-the-filter). |
| 3D head | Real. The face photos go to the local server and its Python worker ([`../head_worker/`](../head_worker/README.md)). The worker sends them to OpenAI's image model, which redraws them as even studio photos and adds side and back views. A model on this computer (Hunyuan3D) then shapes the head. A build takes about two minutes, and OpenAI bills every build. A signed-in user's head is saved in the account. In the demo studio it lasts until the page reloads. |
| Body photo | Simulated. The photo is taken, but no code reads it. See `USE_MOCK_API` in [`src/services/api.ts`](src/services/api.ts). |
| 3D clothes from a photo | Real, also in the demo studio. The local server and its Python worker build a 3D garment from each uploaded photo. A signed-in user starts a build with their sign-in. The demo studio starts it without sign-in, which only works on this computer's own address: through the Cloudflare Tunnel link, a visitor who is not signed in gets the simple shape of a failed build. A photo that is not a clean cutout goes to OpenAI's image model first, so OpenAI bills such a photo. A build has two stages: first the photo is normalized (made into a clean cutout), then the 3D garment is shaped from the cutout. The tile shows them: a progress ring whose first half stands for the first stage and whose second half stands for the second, the name of the stage under the tile, and the normalized picture as soon as the server has it. Inside a stage the ring is an estimate from the time the stage has run, because the server only reports when a stage starts (`src/components/wardrobe/BuildProgressRing.tsx`). When a build fails, the garment is a simple shape in the average colour of the photo, and a bubble says so. |
| Try-on | In the browser. A click puts the 3D garment on the mannequin. The short "Fitting…" wait is simulated (`equipGarment` in `src/services/api.ts`). |
| Avatar | A realistic mannequin (one male, one female 3D model) with the user's 3D head, when one is built. Without a head of their own, a user sees the mannequin's plain head. |
| Wardrobe | The demo wardrobe is built in. The clothes a signed-in user uploads are saved in the SQLite database of the local server, each with the picture on its tile (the normalized clothing, not the raw photo): they are there again after a reload and on every device. Uploads in the demo studio are gone after a reload. The outfit the avatar wears is not saved. |

The local server stores what belongs to a user, starts voice sessions, names clothing photos, and passes the builds
of the 3D head and the 3D clothes to its Python worker. Only the body photo still has no backend: its call in
`src/services/api.ts` comes from the design handoff and is an assumption. Check it before you set `USE_MOCK_API`
to `false`.

## Voice control

The microphone button next to the music button turns voice control on and off. Only signed-in users see it,
because every session costs money at OpenAI. It needs the local server and `OPENAI_KEY` in the `.env` file
(see [`../server/README.md`](../server/README.md)).

How one request travels, for example "I want to wear the blue hoodie and the jeans":

1. The browser sends the microphone sound directly to GPT-Live, OpenAI's voice model. The local server only starts
   the session, because it holds the secret OpenAI key.
2. GPT-Live hands the request to OpenAI's Decisions API. This API does not write text. It answers fixed questions
   by picking one of the choices we give it. We ask one question per clothing category (top, outer layer, bottom),
   and the choices are the garments of that category. So the answer can only be a garment that is in the wardrobe.
3. The answers arrive in the browser. The website changes the outfit and sends a short report back. GPT-Live says
   the report aloud, and the mirror shows it as a caption in the top bar.

GPT-Live never changes the outfit itself and does not know the wardrobe. It only says what the website reports.

Measured in December 2026 with recorded sentences: the avatar changes 1.1 to 1.4 seconds after the sentence ends.

Cost in December 2026: $0.05 per minute while somebody speaks or the voice answers, and $0.02 per minute in
standby. A session goes to standby after 20 quiet seconds and wakes up when somebody speaks. Turning the button
off ends the session and the billing.

Limits of this first version:

- Voice control finds a garment by its name, its `description` ("blue jeans") and its tags. The demo wardrobe has
  them in `src/data/demoWardrobe.ts`. An uploaded garment gets them from the naming step (see
  [Names, tags and the filter](#names-tags-and-the-filter)). In the demo studio there is no naming, so only the
  file name of an upload can match.
- There are three categories. A dress or shoes fit none of them, so the mirror answers that nothing matches.
- The questions only see the spoken request. They do not know what the avatar wears at that moment.
- Not tested yet: a real microphone at the distance of a mirror, and voice control while the music plays.

The wording of the questions (`src/voice/outfitQuestions.ts`) and of the voice's instructions
(`../server/src/voice.ts`) was tested with real sessions. Small changes there change the answers. Test with real
sentences again after you change them.

## Names, tags and the filter

Every garment has a name, a short description, a category and tags. The tags are fixed words such as "blue",
"hoodie", "logo" and "casual". The full list is in [`../shared/garmentVocabulary.ts`](../shared/garmentVocabulary.ts).
The website and the local server both import this file, so the list exists only once.

Where the words come from:

- The demo wardrobe has them in `src/data/demoWardrobe.ts`.
- For a signed-in user, the normalized picture of each upload goes to the local server, and an OpenAI model looks
  at it (`src/services/garmentLabels.ts`, and [`../server/README.md`](../server/README.md#garment-labels)). The
  normalized picture is the clean cutout that the build makes from the photo as its first stage. The naming
  starts as soon as that picture is there, and runs at the same time as the second stage, the 3D garment. The raw
  photo is not used: it can show a room or a person, and the model would describe those too. The naming takes
  about 4 seconds and costs less than 0.05 cents per picture. A garment turns ready only after its naming has
  ended. A garment whose build failed before the photo was normalized is not named.
- In the demo studio, and when the naming fails, an upload keeps its file name and has no tags.

Where the words are used:

- The wardrobe shows the name under each garment, cut after two lines. With a mouse or the keyboard, a hint above
  the garment shows the full name and the description (`src/studio/GarmentHint.tsx`). A touch screen has no hint.
- The "Filter" button above the garments opens the tag filter (`src/studio/TagFilterSheet.tsx`). It offers only
  the tags that a garment in the wardrobe has. Tags of one group widen the choice: "blue" and "black" shows
  garments that are blue or black. Groups narrow it: "blue" and "casual" shows garments that are both. The rules
  are in `src/studio/wardrobeFilter.ts`.
- Voice control reads the tags too, so "the one with the logo" can find a garment.

Limits:

- A garment without tags is hidden while a tag filter is on.
- A new upload switches the filter off, so the new garments show.
- The narrow side layout (a wide and low screen) has no filter and no hint.

## Explainer bubbles

Small black speech bubbles with an arrow. They tell the audience of the demo what the app is doing right now, and
with which model or tool. They come and go by themselves. A click goes through them to the mirror or the dock.

| When | Bubbles |
| --- | --- |
| An avatar head is built | One for each build step: normalizing the photos, shaping the 3D mesh, unwrapping the mesh, painting the texture. The second one shows the three normalized photos. At the end, "Head ready" stands beside the new head. |
| The setup wizard has saved the body details | "Body sized", beside the avatar. |
| Clothes are uploaded | One for each stage: "Normalizing the photos", then "Photo normalized", which shows the clean cutout and says what runs now, then "3D clothes ready". A signed-in user and a visitor of the demo studio get different texts for the second one, because only a signed-in user's clothes are also named by a model. When a build failed, "3D build failed" comes in place of the last one. |

The rules are in `src/explainer/useExplainer.ts`:

- One bubble at a time. Each one stays at least 12 seconds (`MINIMUM_VISIBLE_MS`), so the presenter has time to
  talk about it.
- A bubble that comes during that time waits for its turn. So the bubbles can run behind the real steps.
- A bubble about work that is still running stays until the next bubble comes. A bubble about a result leaves by itself.
- The end of an avatar build removes the bubbles of the build steps at once. They stand in the middle of the
  mirror, where the avatar appears again.

All texts are in `src/explainer/explainerBubbles.ts`, and only there. Every text must say what the code really
does. When you change a model or a technique, change its text in the same commit.

To add a bubble, add an entry to `EXPLAINER_BUBBLES` and call `explainer.show(...)` with its name in
`src/studio/Studio.tsx`, where the work starts or ends. Work that can end without a "result" bubble must call
`explainer.clear()`, or its last bubble stays on screen.

The places of the bubbles are plain CSS (`src/styles/product.css`, "Explainer bubbles"). The bubble beside the
avatar's head does not follow the avatar: after the user zooms or pans, its arrow no longer points at the head.

## Where things are

| Folder | Content |
| --- | --- |
| `src/studio/` | The product screen. `Studio.tsx` owns the state; the other files are its parts (top bar, dock, sheets, wizard). |
| `src/components/` | Small reusable pieces from the design system: buttons, sheet, tiles, the mirror stage. |
| `src/avatar/` | The avatar in the mirror (three.js). `mannequinRig.ts` loads the mannequin models from `public/mannequins/`, puts the user's 3D head on the neck and dresses the body with 3D clothes. `mannequinNeckMeta.ts` has the measures of the two necks, which the head needs to sit right. `limbPose.ts` holds the math for the poses of arms and legs. `headPortrait.ts` draws the small 3D face in the account button. |
| `public/mannequins/`, `public/demo-garments/` | The 3D models of the two mannequins and of the demo wardrobe (`.glb` files), and the tile pictures of the demo clothes. They are made by `../scripts/build_realistic_mannequins.py` and `../scripts/build_photoreal_demo_wardrobe.py`. The mannequins come from Blender Studio's Human Base Meshes (CC0 licence). The demo clothes are generated: an OpenAI image model drew the pictures, and Hunyuan3D shaped the models. |
| `src/pose/` | Live movement. `webcamPoseTracker.ts` runs MediaPipe on the webcam picture. `poseFromLandmarks.ts` turns the body points into the avatar's pose: angles for the upper body and the head, directions for the arms and legs. `poseLandmarker.ts` loads the MediaPipe pose model, for Live movement and for the guided body photo. |
| `src/assets/pose/` | The MediaPipe pose model file, from Google (Apache 2.0 licence). |
| `src/faceCapture/` | Guided face photos. `faceTracker.ts` runs MediaPipe on the webcam picture. `captureGuide.ts` has the rules and every number that tunes the guide. The screen is `src/studio/GuidedFaceCapture.tsx`. |
| `src/assets/face/` | The MediaPipe face model file, from Google (Apache 2.0 licence). |
| `src/bodyCapture/` | Guided body photo. It is built like `src/faceCapture/`: `bodyTracker.ts` runs MediaPipe on the webcam picture, and `captureGuide.ts` has the rules and every number that tunes the guide. The screen is `src/studio/GuidedBodyCapture.tsx`. |
| `src/photoFromVideo.ts` | Shared by the face guide and the body guide. It makes the photo file from the camera picture. |
| `src/studio/useHoldStillPhoto.ts` | Shared by the face guide and the body guide. It waits until the user holds still, and it shows the check mark after a photo. |
| `src/cameraPictures.ts` | Shared by the three webcam trackers. It lets a tracker run about once per camera picture, not once per screen refresh. |
| `src/voice/` | Voice control. `liveSession.ts` is the audio connection to OpenAI. `outfitQuestions.ts` turns the wardrobe into questions and the answers into outfit changes. `useVoiceControl.ts` connects both to the studio. |
| `src/explainer/` | Explainer bubbles. `explainerBubbles.ts` has every text, `useExplainer.ts` decides which bubble is on screen and for how long, and `ExplainerBubble.tsx` draws it. See [Explainer bubbles](#explainer-bubbles). |
| `src/assets/soundtracks/` | The three music tracks, one folder per backdrop. `src/studio/useBackdropMusic.ts` plays them in a loop without a break. |
| `src/auth/` | Auth0. The rest of the app only uses the `useSession` hook. |
| `src/services/` | `api.ts` (the upload that builds 3D clothes, and the two calls that are still simulated), `avatar.ts` (builds and loads the user's 3D head through the local server), `bodyProfile.ts` (gender, height and weight, saved on the local server), `garmentLabels.ts` (asks the local server to name a garment from its normalized picture), `preferences.ts` (what the browser remembers, and the backdrop choice that the local server keeps for a signed-in user), `wardrobe.ts` (the uploaded clothes of a signed-in user, saved on the local server) and `privateFile.ts` (downloads a file as data, with the sign-in when the file needs it). `src/studio/useAccountWardrobe.ts` connects `wardrobe.ts` to the studio. |
| `../shared/` | Code that the website and the local server both import: the fixed lists of garment categories and tags, and of backdrops. |
| `src/styles/` | The design system's CSS and fonts, and `product.css` with the rules the product added. |
| `src/types.ts` | Shared data shapes such as `Garment` and `Mood`. |

## How this relates to `design/`

`design/` is the reference from Claude Design. `web/` is the product. Change the product here, not in `design/`.

- `src/styles/` is a copy of `design/styles.css`, `design/tokens/`, the four CSS files in `design/components/`,
  the fonts, and `design/ui_kits/mirror/kit.css`. After a design update, copy those files again and keep the
  two comment lines at the top of `kit.css`.
- `src/styles/product.css` is not a copy. It holds the CSS rules that only the product has. Add new rules there.
- The components in `src/components/` and `src/studio/` are TypeScript ports of `design/components/` and
  `design/ui_kits/mirror/`. Only the options the app uses were ported.
- The app keeps the design system's CSS class names (`sg-…`, `kit-…`). Tailwind is not installed.

Differences from the design prototype:

- Sign-in is real. After Auth0 sends the user back, the wizard continues at the body step.
- The wizard has one more step: gender, height and weight (`src/studio/BodyDetailsForm.tsx`). Its last step saves
  them on the local server. The wizard opens for every signed-in user who has no saved body details. A user who
  has them goes straight to the mirror.
- The account button shows the user's 3D face once a head is built, and the face turns towards the cursor
  (`src/studio/AccountButton.tsx`). Before that, and in the prototype, it shows a user icon.
- New uploads scroll the garment rail back to its start. In the prototype they were hidden off-screen.
- Each garment shows its name under its tile, and a hint with the full name and the description. In the prototype
  the name was only a browser tooltip.
- The dock has a "Filter" button that opens a sheet with tags. The prototype only has the category tabs.
- While a garment is built, its tile shows a progress ring in its middle, and the text under the tile names the
  stage of the build. The prototype shows a small spinner in the corner of the tile.
- The × on a garment tile opens a popup that asks before the garment is removed
  (`src/studio/RemoveGarmentSheet.tsx`). In the prototype the garment is removed at once.
- The "Add clothes" button is an icon without a label: a shirt with a small plus. The prototype shows a plus with
  the label "Add clothes" under it. On a phone the label took the room of a garment.
- The avatar turns at most 45 degrees to each side, because its back has no high-quality model. In the prototype
  it turned all the way around. The limit is `MAX_ROTATION_DEGREES` in `src/components/mirror/MirrorViewport.tsx`.
- The three backdrop dots on the mirror show their name in a tooltip. The design system has no tooltip.
- A music button sits next to the backdrop dots.
- A voice control button sits next to the music button, and a caption in the top bar shows what voice control did.
  The prototype has no voice control.
- Explainer bubbles on the mirror say what the app is doing while an avatar is built and while clothes are
  uploaded. The prototype has none. See [Explainer bubbles](#explainer-bubbles).
- Live movement does not use the backend. The design handoff planned a pose WebSocket (`ws/pose`). The browser
  now tracks the body itself, so `src/services/api.ts` has no pose call.
- The webcam takes the face photos by itself. The prototype shows a small preview and a "Capture" button. The
  product shows a round preview with a ring of marks that guides the user, like the face setup on a phone.
  The marks use `--signal-ok`: acid green in the Edit avatar sheet, white in the setup wizard.
  A button below the preview still takes a photo by hand, at once and without the guide's checks.
  While the user holds still, small movements and short slips do not restart the waiting time.
- The webcam can take the body photo too. The prototype only takes face photos by webcam. The product shows
  an upright preview with a frame. The corners of the frame turn green when the head and the feet are inside,
  because the user stands too far away to read the words.
- While the webcam is on, the avatar form shows only the webcam guide. The photo slots and the other section
  are hidden, so the form stays short. They come back when the webcam stops. The prototype keeps everything
  on screen. "Retake with webcam" keeps each old photo until its new photo replaces it.
- A webcam photo is saved as the camera sees it. The preview is flipped like a mirror, the photo is not.
- The three face slots are shown as left, front, right, with the front photo in the middle. The prototype shows
  the front first. The webcam still takes the front photo first.
- The top-left corner shows the Supergeil logo. The prototype shows the `studio.` wordmark there.
- A small QR code button sits in the lower right corner of the mirror. It opens a popup with a big QR code of the
  project's GitHub repository, so somebody can get the code and run Supergeil on their own computer
  (`src/studio/QrCodeSheet.tsx`). The code does not point at the website, because a public address of the website
  is a tunnel to one developer's computer. The `qrcode.react` library draws the code from `GITHUB_REPO_URL` in
  `src/config.ts`. To change the address, change it there. No picture has to be made again. The prototype has no
  QR code.
