# Supergeil server

A small local service for the demo. It stores the body details of each signed-in user (gender, height and weight)
in a SQLite database, and it starts the voice control sessions at OpenAI. The website in
[`../web/`](../web/README.md) calls it.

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
- `OPENAI_KEY`, only for voice control. This one is a secret. The server reads it at the moment a voice session
  starts and sends it only to OpenAI. Without it, everything except voice control works.

On start, Node prints one warning that SQLite is an experimental feature. That is expected.

Other commands: `npm test` runs the tests. `npm run typecheck` checks the TypeScript types.

## The API

Every call needs the header `Authorization: Bearer <Auth0 ID token>`.

| Call | Answer |
| --- | --- |
| `GET /api/profile` | `{ "profile": { "gender": "female", "heightCm": 168, "weightKg": 61 } }`, or `{ "profile": null }` when the user has saved nothing yet. |
| `PUT /api/profile` with the body `{ "gender": "female", "heightCm": 168, "weightKg": 61 }` | Saves the details and answers like `GET`. |
| `POST /api/voice/session` with the body `{ "sdp": "…", "questions": [ … ] }` | Starts a voice session at OpenAI and answers `{ "sdp": "…" }` with status 201. See [Voice sessions](#voice-sessions). |

Errors come back as `{ "error": "…" }`. Status 401 means that the token is missing or not valid. Status 400 means
that the details or the voice request are not valid. For a voice session, status 503 means that `OPENAI_KEY` is
missing, and status 502 means that OpenAI did not start the session.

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
| `test/profileApi.test.ts` | Tests the API through real HTTP calls, with test tokens and a temporary database. |
| `test/voiceApi.test.ts` | Tests the voice route with a stand-in for OpenAI. It never calls OpenAI. |
