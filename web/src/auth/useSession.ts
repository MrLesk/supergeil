import { useAuth0 } from '@auth0/auth0-react';
import { useEffect } from 'react';

/** Who is using the mirror: a visitor in the demo studio, or a signed-in user. */
export type Session =
  | { kind: 'demo' }
  | { kind: 'user'; userId: string; email: string };

/**
 * The only place the app asks Auth0 who is signed in. The rest of the app uses this hook and does not import Auth0.
 * Sign-in and sign-out both leave the page for Auth0 and come back, so the app always restarts with a fresh session.
 */
export function useSession() {
  const { isLoading, isAuthenticated, user, error, loginWithRedirect, logout } = useAuth0();

  // A failed sign-in leaves "?error=…" in the address bar. Remove it, so a page reload does not show the old error again.
  useEffect(() => {
    if (error) window.history.replaceState({}, document.title, window.location.pathname);
  }, [error]);

  const session: Session = isAuthenticated && user?.sub
    // Some sign-in methods give no email address. Then show the name instead.
    ? { kind: 'user', userId: user.sub, email: user.email ?? user.name ?? 'your account' }
    : { kind: 'demo' };

  return {
    /** True while Auth0 restores the session or finishes a sign-in. Show nothing user-specific until it is false. */
    isLoading,
    session,
    /** Why the last sign-in failed, or null. */
    signInError: error ? error.message : null,
    /** Goes to Auth0's hosted page. Sign-in and sign-up are the same flow there. */
    signIn: () => loginWithRedirect(),
    /** Ends the Auth0 session and returns to the demo studio. */
    signOut: () => logout({ logoutParams: { returnTo: window.location.origin } }),
  };
}
