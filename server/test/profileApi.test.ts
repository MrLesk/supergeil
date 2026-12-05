// Tests of the HTTP API, run with "npm test". They check two promises:
// 1. Only a request with a valid Auth0 token gets in.
// 2. Each user reads and writes only their own row.
//
// The tests do not call Auth0. They make their own key pair and sign their own tokens with it, and the server under
// test is told to trust that key. The checks on the token are the same ones the real server runs.

import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { after, before, test } from 'node:test';
import { createLocalJWKSet, exportJWK, generateKeyPair, SignJWT } from 'jose';
import { createApp } from '../src/app.ts';
import { createTokenVerifier } from '../src/auth.ts';
import { openUsersDb } from '../src/usersDb.ts';

const ISSUER = 'https://test-tenant.example/';
const AUDIENCE = 'test-client-id';
const KEY_ID = 'test-key';

const ANNA = { sub: 'auth0|anna', email: 'anna@example.com' };
const BEN = { sub: 'auth0|ben', email: 'ben@example.com' };

const folder = mkdtempSync(join(tmpdir(), 'supergeil-server-test-'));
const databaseFile = join(folder, 'test.sqlite');
const trusted = await generateKeyPair('RS256');
const stranger = await generateKeyPair('RS256');

let baseUrl = '';
let stopServer = () => {};

before(async () => {
  const publicKey = { ...(await exportJWK(trusted.publicKey)), kid: KEY_ID, alg: 'RS256' };
  const verifyToken = createTokenVerifier({ issuer: ISSUER, audience: AUDIENCE, keys: createLocalJWKSet({ keys: [publicKey] }) });
  const users = openUsersDb(databaseFile);
  const server = createApp({ verifyToken, users }).listen(0, '127.0.0.1');
  await new Promise(resolve => server.once('listening', resolve));
  baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  stopServer = () => {
    server.close();
    users.close();
  };
});

after(() => {
  stopServer();
  rmSync(folder, { recursive: true });
});

interface TokenOptions {
  issuer?: string;
  audience?: string;
  expiresAt?: string;
  signingKey?: CryptoKey;
}

/** Signs an ID token like the ones Auth0 gives the website. The options make it wrong in one way. */
function tokenFor(user: { sub: string; email: string }, options: TokenOptions = {}): Promise<string> {
  return new SignJWT({ email: user.email })
    .setProtectedHeader({ alg: 'RS256', kid: KEY_ID })
    .setSubject(user.sub)
    .setIssuer(options.issuer ?? ISSUER)
    .setAudience(options.audience ?? AUDIENCE)
    .setIssuedAt()
    .setExpirationTime(options.expiresAt ?? '1h')
    .sign(options.signingKey ?? trusted.privateKey);
}

async function callProfile(method: 'GET' | 'PUT', token: string | null, body?: unknown) {
  const response = await fetch(baseUrl + '/api/profile', {
    method,
    headers: {
      ...(token ? { Authorization: 'Bearer ' + token } : {}),
      ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return { status: response.status, body: await response.json() };
}

/** Reads the table directly, to see what is really stored. */
function storedRows() {
  const database = new DatabaseSync(databaseFile);
  const rows = database.prepare('SELECT auth0_user_id, email, gender, height_cm, weight_kg FROM users ORDER BY auth0_user_id').all();
  database.close();
  return rows.map(row => ({ ...row }));
}

test('refuses a request without a valid token', async () => {
  const badTokens: Record<string, string | null> = {
    'no token': null,
    'text that is not a token': 'not-a-token',
    'signed by another key': await tokenFor(ANNA, { signingKey: stranger.privateKey }),
    'made for another application': await tokenFor(ANNA, { audience: 'another-client-id' }),
    'issued by another tenant': await tokenFor(ANNA, { issuer: 'https://another-tenant.example/' }),
    expired: await tokenFor(ANNA, { expiresAt: '-1h' }),
  };
  for (const [name, token] of Object.entries(badTokens)) {
    assert.equal((await callProfile('GET', token)).status, 401, `GET with ${name}`);
    assert.equal((await callProfile('PUT', token, { gender: 'female', heightCm: 170, weightKg: 60 })).status, 401, `PUT with ${name}`);
  }
  assert.deepEqual(storedRows(), [], 'a refused request must not write anything');
});

test('a new user has no profile', async () => {
  assert.deepEqual(await callProfile('GET', await tokenFor(ANNA)), { status: 200, body: { profile: null } });
});

test('each user reads and writes only their own row', async () => {
  const anna = await tokenFor(ANNA);
  const ben = await tokenFor(BEN);
  const annaProfile = { gender: 'female', heightCm: 168, weightKg: 61 };
  const benProfile = { gender: 'male', heightCm: 185, weightKg: 82 };

  assert.deepEqual(await callProfile('PUT', anna, annaProfile), { status: 200, body: { profile: annaProfile } });
  assert.deepEqual((await callProfile('GET', ben)).body, { profile: null }, 'Ben must not see the profile of Anna');

  // Ben names Anna's id in the body. The server must ignore it and use the user from the token.
  await callProfile('PUT', ben, { ...benProfile, userId: ANNA.sub, auth0_user_id: ANNA.sub });

  assert.deepEqual((await callProfile('GET', anna)).body, { profile: annaProfile });
  assert.deepEqual((await callProfile('GET', ben)).body, { profile: benProfile });
  assert.deepEqual(storedRows(), [
    { auth0_user_id: ANNA.sub, email: ANNA.email, gender: 'female', height_cm: 168, weight_kg: 61 },
    { auth0_user_id: BEN.sub, email: BEN.email, gender: 'male', height_cm: 185, weight_kg: 82 },
  ]);
});

test('saving again updates the same row', async () => {
  const anna = await tokenFor(ANNA);
  const changed = { gender: 'female', heightCm: 169, weightKg: 63 };
  await callProfile('PUT', anna, changed);
  assert.deepEqual((await callProfile('GET', anna)).body, { profile: changed });
  assert.equal(storedRows().length, 2, 'still one row for Anna and one for Ben');
});

test('refuses body details that are missing or out of range', async () => {
  const anna = await tokenFor(ANNA);
  const before = (await callProfile('GET', anna)).body;
  const badBodies = [
    {},
    { gender: 'robot', heightCm: 170, weightKg: 60 },
    { gender: 'female', heightCm: 20, weightKg: 60 },
    { gender: 'female', heightCm: 170.5, weightKg: 60 },
    { gender: 'female', heightCm: '170', weightKg: 60 },
    { gender: 'female', heightCm: 170, weightKg: 900 },
    { gender: 'female', heightCm: 170 },
  ];
  for (const body of badBodies) {
    const response = await callProfile('PUT', anna, body);
    assert.equal(response.status, 400, JSON.stringify(body));
    assert.equal(typeof response.body.error, 'string');
  }
  assert.deepEqual((await callProfile('GET', anna)).body, before, 'a refused save must not change the row');
});
