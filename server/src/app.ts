import express, { type ErrorRequestHandler, type Request, type Response } from 'express';
import type { AuthUser, VerifyToken } from './auth.ts';
import { parseBodyProfile } from './bodyProfile.ts';
import type { UsersDb } from './usersDb.ts';

interface AppParts {
  verifyToken: VerifyToken;
  users: UsersDb;
}

/** The token from an "Authorization: Bearer <token>" header, or null. */
function bearerToken(request: Request): string | null {
  const match = /^Bearer (.+)$/.exec(request.headers.authorization ?? '');
  return match ? match[1] : null;
}

/**
 * Builds the HTTP API. It has one resource: the body details of the signed-in user.
 *
 *   GET /api/profile   -> { profile: { gender, heightCm, weightKg } }, or { profile: null } when nothing is saved yet
 *   PUT /api/profile   <- { gender, heightCm, weightKg }   -> { profile: ... }
 *
 * Every request needs the header "Authorization: Bearer <Auth0 ID token>".
 */
export function createApp({ verifyToken, users }: AppParts) {
  const app = express();
  app.use(express.json());

  /**
   * Wraps a route so it only runs for a request with a valid Auth0 token.
   * The route gets the user from the token. It must never take a user id from the URL or the request body:
   * that would let one user read or change the row of another.
   */
  const forSignedInUser = (route: (user: AuthUser, request: Request, response: Response) => void) =>
    async (request: Request, response: Response) => {
      const token = bearerToken(request);
      const user = token ? await verifyToken(token) : null;
      if (!user) {
        response.status(401).json({ error: 'Sign in again.' });
        return;
      }
      route(user, request, response);
    };

  app.get('/api/profile', forSignedInUser((user, _request, response) => {
    response.json({ profile: users.getProfile(user.userId) });
  }));

  app.put('/api/profile', forSignedInUser((user, request, response) => {
    const result = parseBodyProfile(request.body);
    if ('error' in result) {
      response.status(400).json({ error: result.error });
      return;
    }
    users.saveProfile(user, result.profile);
    response.json({ profile: result.profile });
  }));

  app.use((_request, response) => {
    response.status(404).json({ error: 'Not found.' });
  });

  // Express calls this for every error thrown above. It needs all four parameters to count as an error handler.
  const onError: ErrorRequestHandler = (error, _request, response, _next) => {
    // express.json() marks a request body that is not valid JSON with status 400.
    if (error?.status === 400) {
      response.status(400).json({ error: 'The request body is not valid JSON.' });
      return;
    }
    console.error(error);
    response.status(500).json({ error: 'The server had a problem.' });
  };
  app.use(onError);

  return app;
}
