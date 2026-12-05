import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig, loadEnv } from 'vite';

// The repo keeps one .env file in its root folder, one level above web/.
const REPO_ROOT = fileURLToPath(new URL('..', import.meta.url));

// Auth0 only accepts logins from addresses in its "Allowed Callback URLs" list.
// That list contains http://localhost:5173, so the port must stay fixed.
const DEV_PORT = 5173;

// The website calls /api/... on its own address. Vite passes those calls on to the local server in server/,
// so the browser only ever talks to one address. The port is PORT in server/src/config.ts. Change both together.
const API_SERVER = 'http://127.0.0.1:8787';

export default defineConfig(({ mode }) => {
  // This reads the AUTH0_* values into the Node process that runs Vite. Nothing reaches the browser from this line.
  const env = loadEnv(mode, REPO_ROOT, 'AUTH0_');
  const auth0Domain = (env.AUTH0_TENANT_DOMAIN ?? '').replace(/^https?:\/\//, '').replace(/\/$/, '');
  const auth0ClientId = env.AUTH0_CLIENT_ID ?? '';
  if (!auth0Domain || !auth0ClientId) {
    throw new Error('Auth0 is not configured. Add AUTH0_TENANT_DOMAIN and AUTH0_CLIENT_ID to the .env file in the repo root.');
  }

  return {
    plugins: [react()],
    server: { port: DEV_PORT, strictPort: true, proxy: { '/api': API_SERVER } },
    preview: { port: DEV_PORT, strictPort: true, proxy: { '/api': API_SERVER } },
    // SECURITY: every value in `define` is copied into the public JavaScript that the browser downloads.
    // Only public values belong here. Never add AUTH0_CLIENT_SECRET or any other secret.
    define: {
      __AUTH0_DOMAIN__: JSON.stringify(auth0Domain),
      __AUTH0_CLIENT_ID__: JSON.stringify(auth0ClientId),
    },
  };
});
