// Starts the Supergeil server. Run it with "npm start" in the server/ folder.

import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createRemoteJWKSet } from 'jose';
import { createApp } from './app.ts';
import { createTokenVerifier } from './auth.ts';
import { DATABASE_FILE, HEAD_WORKER_URL, PORT, readAuth0Settings } from './config.ts';
import { openUsersDb } from './usersDb.ts';

const PYTHON_BIN = fileURLToPath(new URL('../../.venv/bin/python', import.meta.url));
const WORKER_SCRIPT = fileURLToPath(new URL('../../head_worker/service.py', import.meta.url));

let workerChild: ChildProcess | null = null;

/**
 * Makes sure that the Python worker runs. The worker builds the 3D heads and the 3D clothes: see
 * ../../head_worker/README.md. The server itself also works without it, only these two builds then answer with an error.
 *
 * - A worker that already answers at HEAD_WORKER_URL is used as it is.
 * - If none answers, this starts one as a child process. It stops together with the server.
 * - If the Python environment (.venv in the repo root) is missing, this only prints a warning.
 */
async function ensureHeadWorker(): Promise<void> {
  try {
    const res = await fetch(`${HEAD_WORKER_URL}/health`);
    if (res.ok) {
      console.log(`3D head worker already active at ${HEAD_WORKER_URL}`);
      return;
    }
  } catch {
    // Worker not running yet; start it automatically if .venv exists.
  }

  if (!existsSync(PYTHON_BIN) || !existsSync(WORKER_SCRIPT)) {
    console.warn('Python .venv or head_worker/service.py not found; start head_worker manually if needed.');
    return;
  }

  // The worker must listen on the port that the server calls, so the port comes from the same address.
  const workerPort = new URL(HEAD_WORKER_URL).port;
  workerChild = spawn(PYTHON_BIN, [WORKER_SCRIPT, '--port', workerPort, '--preload'], {
    stdio: 'inherit',
  });
  const cleanup = () => {
    if (workerChild && !workerChild.killed) workerChild.kill('SIGTERM');
  };
  process.on('SIGINT', () => { cleanup(); process.exit(0); });
  process.on('SIGTERM', () => { cleanup(); process.exit(0); });
  process.on('exit', cleanup);
}

const auth0 = readAuth0Settings();
const issuer = `https://${auth0.domain}/`;

const verifyToken = createTokenVerifier({
  issuer,
  audience: auth0.clientId,
  // Auth0 publishes its public keys at this address. They are downloaded on first use and then kept in memory.
  keys: createRemoteJWKSet(new URL('.well-known/jwks.json', issuer)),
});
const users = openUsersDb(DATABASE_FILE);

void ensureHeadWorker();

// 127.0.0.1 means that only programs on this computer can reach the server.
createApp({ verifyToken, users }).listen(PORT, '127.0.0.1', error => {
  // Express also calls this function when the server could not start, for example because another program
  // already uses the port. Then it passes the error.
  if (error) {
    console.error(`The Supergeil server could not start at http://127.0.0.1:${PORT}: ${error.message}`);
    process.exit(1);
  }
  console.log(`Supergeil server is running at http://127.0.0.1:${PORT}`);
  console.log(`Database: ${DATABASE_FILE}`);
});
