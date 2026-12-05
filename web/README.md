# Supergeil website

The fitting mirror: one screen with the avatar, the wardrobe dock and a first-run setup wizard.
It is built from the design system in [`../design/`](../design/readme.md).

## Run it

```bash
cd web
npm install
npm run dev
```

Then open <http://localhost:5173>. The port is fixed, because Auth0 only accepts logins from this address.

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
| Backdrop choice and "setup finished" | Saved per user in the browser (localStorage). |
| Avatar build, clothes upload, try-on, live movement | Simulated in the browser. See `USE_MOCK_API` in [`src/services/api.ts`](src/services/api.ts). |
| Avatar | A placeholder clay mannequin, not the user's face and body. |
| Wardrobe | In memory only. A page reload brings back the demo wardrobe. |

The backend that `src/services/api.ts` describes does not exist yet. Its paths and message shapes come from the
design handoff and are assumptions. Check them before you set `USE_MOCK_API` to `false`.

## Where things are

| Folder | Content |
| --- | --- |
| `src/studio/` | The product screen. `Studio.tsx` owns the state; the other files are its parts (top bar, dock, sheets, wizard). |
| `src/components/` | Small reusable pieces from the design system: buttons, sheet, tiles, the mirror stage. |
| `src/avatar/` | The placeholder mannequin (three.js). Replace it here when the real avatar viewer exists. |
| `src/auth/` | Auth0. The rest of the app only uses the `useSession` hook. |
| `src/services/` | `api.ts` (backend calls, mocked) and `preferences.ts` (what the browser remembers). |
| `src/styles/` | The design system's CSS and fonts. |
| `src/types.ts` | Shared data shapes such as `Garment` and `Mood`. |

## How this relates to `design/`

`design/` is the reference from Claude Design. `web/` is the product. Change the product here, not in `design/`.

- `src/styles/` is a copy of `design/styles.css`, `design/tokens/`, the four CSS files in `design/components/`,
  the fonts, and `design/ui_kits/mirror/kit.css`. After a design update, copy those files again. `kit.css` has two
  product rules at its end; keep them.
- The components in `src/components/` and `src/studio/` are TypeScript ports of `design/components/` and
  `design/ui_kits/mirror/`. Only the options the app uses were ported.
- The app keeps the design system's CSS class names (`sg-…`, `kit-…`). Tailwind is not installed.

Differences from the design prototype:

- Sign-in is real. After Auth0 sends the user back, the wizard continues at the avatar step. A user who finished
  the wizard once goes straight to the mirror.
- New uploads scroll the garment rail back to its start. In the prototype they were hidden off-screen.
