# Supergeil server

A small local service for the demo website in [`../web/`](../web/README.md).

- It stores the body details of each signed-in user (gender, height and weight) in a SQLite database.
- It starts the voice control sessions at OpenAI.
- It names uploaded clothing photos: an OpenAI model looks at a photo and gives the garment a name and tags.
- It sends a mirror frame to GPT for six imagined outfit critiques.

## Run it

```bash
cd server
npm install
npm start
```

The server needs Node.js 24 or newer. Node runs the TypeScript files directly, so there is no build step.
It listens on <http://127.0.0.1:8787>. Only programs on this computer can reach it.

The server reads three values from the `.env` file in the repo root:

- `AUTH0_TENANT_DOMAIN` and `AUTH0_CLIENT_ID`. Both are public values. The server does not read the Auth0 client
  secrets.
- `OPENAI_KEY` enables voice control, garment naming and outfit feedback. The server reads this secret when it
  makes one of those requests and sends it only to OpenAI.

On start, Node prints one warning that SQLite is an experimental feature. That is expected.

Other commands: `npm test` runs the tests. `npm run typecheck` checks the TypeScript types.
`npm run label-photo -- path/to/photo.jpg` names one photo with a real call to OpenAI (see [Garment labels](#garment-labels)).

## The API

Every call needs the header `Authorization: Bearer <Auth0 ID token>`.

| Call | Answer |
| --- | --- |
| `GET /api/profile` | `{ "profile": { "gender": "female", "heightCm": 168, "weightKg": 61 } }`, or `{ "profile": null }` when the user has saved nothing yet. |
| `PUT /api/profile` with the body `{ "gender": "female", "heightCm": 168, "weightKg": 61 }` | Saves the details and answers like `GET`. |
| `POST /api/voice/session` with the body `{ "sdp": "…", "questions": [ … ] }` | Starts a voice session at OpenAI and answers `{ "sdp": "…" }` with status 201. See [Voice sessions](#voice-sessions). |
| `POST /api/garments/labels` with one photo as the body, and its type in the `Content-Type` header (`image/jpeg`, `image/png` or `image/webp`) | `{ "labels": { "name": "OpenAI DevDay blue hoodie", "description": "blue hoodie", "category": "tops", "tags": ["blue", "hoodie", "logo", "casual"] } }`. See [Garment labels](#garment-labels). |
| `POST /api/critics/review` with an `image/jpeg` body | Reviews a mirror frame using GPT-5.4 mini. Returns `{ "critiques": { "cruella": "…", "anna": "…", "karl": "…", "tim": "…", "law": "…", "iris": "…" } }`. |

Errors come back as `{ "error": "…" }`. Status 401 means that the token is missing or not valid. Status 400 means
that the details, the voice request or the image are not valid. Status 413 means that the image exceeds its size limit.
For OpenAI calls, status 503 means that `OPENAI_KEY` is missing, and status 502 means that OpenAI gave no usable answer.

Outfit feedback accepts JPEG frames up to 512 KiB. It sends the rendered image to the OpenAI Responses API with
`store: false` and does not save the image or critiques in the local database.

The rules for the details are in `src/bodyProfile.ts`:

- `gender` is `"female"` or `"male"`.
- `heightCm` is a whole number from 100 to 250.
- `weightKg` is a whole number from 30 to 300.

The website has the same options and limits in `web/src/services/bodyProfile.ts`. Change both files together.

## Voice sessions

Voice control lets the user tell the mirror what to wear. The website explains the whole flow in
[`../web/README.md`](../web/README.md#voice-control). The server's part is small:

1. The browser sends its "SDP offer" (a text that describes its audio connection) and the wardrobe questions.
2. The server adds the OpenAI key and the session settings, and asks OpenAI to start a session (`src/voice.ts`).
3. OpenAI's answer goes back to the browser. From then on the browser and OpenAI exchange the audio directly.
   No audio passes through this server.

**Every started session costs money.** OpenAI bills it per minute until it is closed. This is why the route goes
through `forSignedInUser` like every other route. Do not add a way to start a session without a sign-in.

The settings of a session are constants in `src/voice.ts`: the model, the instructions for the voice, and the
number of quiet seconds before standby.

## Garment labels

When a signed-in user uploads a clothing photo, the website asks this server for the garment's labels: a name, a
short description, the category and the tags. The wardrobe shows the name under the garment. The wardrobe filter
uses the tags. Voice control finds a garment by all of them.

1. The browser makes the photo smaller and sends it as the body of the request.
2. The server sends the photo to an OpenAI model that can look at images (`src/garmentLabels.ts`). The request also
   holds the form of the answer, so the model can only choose a category and tags from our fixed lists.
3. The server checks the answer, drops every word that is not in the lists, and sends the labels to the browser.

The server does not save the photo or the labels.

The fixed lists are in [`../shared/garmentVocabulary.ts`](../shared/garmentVocabulary.ts). The server and the
website both import this file. Its first lines say how to add a tag.

**Every photo costs money**: one call to OpenAI, less than 0.05 cents in December 2026. This is why the route goes
through `forSignedInUser`. Do not add a way to name a photo without a sign-in.

The model, the wording of the instructions and the image detail are constants in `src/garmentLabels.ts`. The
wording was tested with real photos, and small changes there change the names. After a change, check the result
with a real call:

```bash
cd server
npm run label-photo -- path/to/photo.jpg
```

Measured in December 2026 with one photo of a hoodie with small print: an answer takes about 4 seconds.

Limits of this first version:

- Tested with one clear photo of one garment. Not tested yet: a garment without anything special, a photo with
  several garments, and a photo of a person who wears the garment.
- The browser cannot read every photo format, for example HEIC photos from an iPhone in most browsers. Such a
  garment keeps its file name.
- There are three categories. The model must choose one of them, also for a dress or for shoes.

## How the server knows who the user is

1. The user signs in at Auth0. Auth0 gives the website an ID token: a text that says who the user is, signed by Auth0.
2. The website sends this token with every call.
3. The server checks the token (`src/auth.ts`): Auth0 signed it, it comes from our Auth0 tenant, it was made for our
   website, and it has not expired. The server gets Auth0's public keys from the tenant for this check.
4. The user id in the token (`sub`) is the key of the user's row in the database.

The server never takes a user id from the URL or from the request body. This is what keeps each user in their own
row. Keep it that way: put every new route through `forSignedInUser` in `src/app.ts`.

Two limits of this setup:

- An ID token is valid for some hours after sign-in (Auth0's default is 10). After that the server answers 401, and
  the website asks the user to sign in again.
- ID tokens are made for the website itself. A real product would create an "API" in the Auth0 dashboard and send
  access tokens instead. The demo uses ID tokens because they need no change in the Auth0 dashboard.

## Where the data is

The database is the file `data/supergeil.sqlite`. The server creates it on first start. It has one table, `users`,
with one row per user:

| Column | Content |
| --- | --- |
| `auth0_user_id` | The key. The user's id at Auth0, for example `auth0|abc123`. |
| `email` | From the token. Empty when the sign-in method gives no email address. |
| `gender`, `height_cm`, `weight_kg` | The body details. |
| `created_at`, `updated_at` | Times in UTC. |

To look at the rows, run this in the repo root:

```bash
sqlite3 -header -column server/data/supergeil.sqlite "select * from users"
```

**Never commit the `data/` folder.** It holds personal data, and the GitHub repository is public. The folder is in
`.gitignore`. Do not remove it from there.

To start with an empty database, stop the server and delete the file.

If you change the columns in `src/usersDb.ts`, also delete the file. The server only creates the table when it is
missing. It does not change a table that already exists. That is fine for the demo. A real product needs migrations
(scripts that change an existing database step by step).

## Where things are

| File | Content |
| --- | --- |
| `src/main.ts` | Starts the server. |
| `src/config.ts` | The port, the path of the database file, and the values from `.env`. |
| `src/auth.ts` | Checks an Auth0 ID token. |
| `src/app.ts` | The routes of the API. |
| `src/bodyProfile.ts` | The rules for gender, height and weight. |
| `src/usersDb.ts` | Reads and writes the SQLite database. |
| `src/voice.ts` | Starts a voice session at OpenAI. |
| `src/garmentLabels.ts` | Asks OpenAI for the labels of a clothing photo. |
| `../shared/garmentVocabulary.ts` | The fixed lists of categories and tags. The website imports the same file. |
| `scripts/labelPhoto.ts` | Names one photo with a real call to OpenAI: `npm run label-photo -- <photo>`. |
| `src/critics.ts` | Defines the six personalities and sends a mirror frame to GPT for feedback. |
| `test/profileApi.test.ts` | Tests the API through real HTTP calls, with test tokens and a temporary database. |
| `test/voiceApi.test.ts` | Tests the voice route with a stand-in for OpenAI. It never calls OpenAI. |
| `test/garmentLabels.test.ts` | Tests the labels route with a stand-in for OpenAI, and the check of OpenAI's answer. It never calls OpenAI. |
| `test/criticsApi.test.ts` | Checks authentication, image validation and response handling with a stand-in for OpenAI. |
