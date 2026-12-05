// Starts the Supergeil server. Run it with "npm start" in the server/ folder.

import { createRemoteJWKSet } from 'jose';
import { createApp } from './app.ts';
import { createTokenVerifier } from './auth.ts';
import { DATABASE_FILE, PORT, readAuth0Settings } from './config.ts';
import { openUsersDb } from './usersDb.ts';

const auth0 = readAuth0Settings();
const issuer = `https://${auth0.domain}/`;

const verifyToken = createTokenVerifier({
  issuer,
  audience: auth0.clientId,
  // Auth0 publishes its public keys at this address. They are downloaded on first use and then kept in memory.
  keys: createRemoteJWKSet(new URL('.well-known/jwks.json', issuer)),
});
const users = openUsersDb(DATABASE_FILE);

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
