import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parseEnv } from 'node:util';

// The repo keeps one .env file in its root folder, two levels above this file.
const ENV_FILE = fileURLToPath(new URL('../../.env', import.meta.url));

/** The SQLite database file. Its folder is in .gitignore, because the file holds personal data. */
export const DATABASE_FILE = fileURLToPath(new URL('../data/supergeil.sqlite', import.meta.url));

/** The website sends its /api calls to this port (API_SERVER in web/vite.config.ts). Change both together. */
export const PORT = 8787;

export interface Auth0Settings {
  /** The Auth0 tenant, for example "dev-abc123.eu.auth0.com". */
  domain: string;
  /** The id of the website's Auth0 application. */
  clientId: string;
}

/**
 * Reads the two Auth0 values the server needs from the .env file. Both are public values.
 * The file is parsed here and not loaded into the process, so the secrets in it never enter this server.
 */
export function readAuth0Settings(): Auth0Settings {
  let env: Record<string, string | undefined> = {};
  try {
    env = parseEnv(readFileSync(ENV_FILE, 'utf8'));
  } catch {
    // No .env file. The check below reports it.
  }
  const domain = (env.AUTH0_TENANT_DOMAIN ?? '').replace(/^https?:\/\//, '').replace(/\/$/, '');
  const clientId = env.AUTH0_CLIENT_ID ?? '';
  if (!domain || !clientId) {
    throw new Error('Auth0 is not configured. Add AUTH0_TENANT_DOMAIN and AUTH0_CLIENT_ID to the .env file in the repo root.');
  }
  return { domain, clientId };
}
