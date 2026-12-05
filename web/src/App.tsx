import { useSession } from './auth/useSession';
import { Spinner } from './components/core/Spinner';
import { Studio } from './studio/Studio';

/** Waits until Auth0 knows who is signed in, then shows the studio for that session. */
export function App() {
  const { isLoading, session, signInError, signIn, signOut } = useSession();

  // This takes a moment after a sign-in redirect. Without the wait, a signed-in user would first see the demo studio.
  if (isLoading) {
    return (
      <div className="kit-splash sg-neutral">
        <Spinner size={20} />
      </div>
    );
  }

  return <Studio session={session} signInError={signInError} onSignIn={signIn} onSignOut={signOut} />;
}
