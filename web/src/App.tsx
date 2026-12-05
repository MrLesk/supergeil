import { useEffect, useState } from 'react';
import { useSession } from './auth/useSession';
import { Button } from './components/core/Button';
import { Spinner } from './components/core/Spinner';
import { TextButton } from './components/core/TextButton';
import { BodyProfileError, loadBodyProfile, type BodyProfile } from './services/bodyProfile';
import { Studio, type StudioProps } from './studio/Studio';

/** Full-screen spinner for the moments before the studio can open. */
function Splash() {
  return (
    <div className="kit-splash sg-neutral">
      <Spinner size={20} />
    </div>
  );
}

/** Where the loading of the saved body details stands. */
type Load =
  | { status: 'loading' }
  | { status: 'loaded'; profile: BodyProfile | null }
  // signedOut: the server did not accept the sign-in. Otherwise the server could not be reached.
  | { status: 'failed'; signedOut: boolean };

/**
 * The studio of a signed-in user. It first asks the server for the user's saved body details, because the studio
 * needs them to decide whether the setup wizard must open.
 */
function SignedInStudio(props: Omit<StudioProps, 'savedBodyProfile'>) {
  const { getIdToken, onSignIn, onSignOut } = props;
  const [load, setLoad] = useState<Load>({ status: 'loading' });
  // "Try again" raises this number, which runs the effect below again.
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    // Set when this run is out of date: "Try again" started a newer one, or the component is gone.
    let outdated = false;
    getIdToken()
      .then(loadBodyProfile)
      .then(
        profile => {
          if (!outdated) setLoad({ status: 'loaded', profile });
        },
        (error: unknown) => {
          if (!outdated) setLoad({ status: 'failed', signedOut: error instanceof BodyProfileError && error.reason === 'signed-out' });
        },
      );
    return () => {
      outdated = true;
    };
  }, [getIdToken, attempt]);

  const tryAgain = () => {
    setLoad({ status: 'loading' });
    setAttempt(count => count + 1);
  };

  if (load.status === 'loading') return <Splash />;
  if (load.status === 'failed') {
    return (
      <div className="kit-splash sg-neutral">
        <div className="kit-notice" role="alert">
          <p className="kit-notice__text">
            {load.signedOut ? 'Your sign-in has ended.' : 'Your details did not load. Check that the Supergeil server is running.'}
          </p>
          {load.signedOut
            ? <Button onClick={() => void onSignIn()}>Sign in</Button>
            : <Button onClick={tryAgain}>Try again</Button>}
          <TextButton tone="quiet" onClick={onSignOut}>Sign out</TextButton>
        </div>
      </div>
    );
  }
  return <Studio {...props} savedBodyProfile={load.profile} />;
}

/** Waits until Auth0 knows who is signed in, then shows the studio for that session. */
export function App() {
  const { isLoading, session, signInError, signIn, signOut, getIdToken } = useSession();

  // This takes a moment after a sign-in redirect. Without the wait, a signed-in user would first see the demo studio.
  if (isLoading) return <Splash />;

  const studioProps = { session, signInError, onSignIn: signIn, onSignOut: signOut, getIdToken };
  // The demo studio has no user, so there is nothing to load from the server.
  return session.kind === 'user' ? <SignedInStudio {...studioProps} /> : <Studio {...studioProps} savedBodyProfile={null} />;
}
