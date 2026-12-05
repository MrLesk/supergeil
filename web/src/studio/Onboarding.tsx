import { useState } from 'react';
import { Button } from '../components/core/Button';
import { Logo } from '../components/core/Logo';
import { TextButton } from '../components/core/TextButton';
import { BackdropPicker } from '../components/overlay/BackdropPicker';
import type { AvatarFiles, FacePhotos, Mood, Photo } from '../types';
import { AvatarCapture, hasPhotos, toAvatarFiles } from './AvatarCapture';

const STEPS = [
  { title: 'Get in.', description: 'Sign in or sign up. It is the same flow.' },
  { title: 'Build your avatar.', description: 'Three shots of your face, one of your body. You can redo it later.' },
  { title: 'Pick your backdrop.', description: 'Change it any time, right on the mirror.' },
];
const SIGN_IN_STEP = 0;
const AVATAR_STEP = 1;
const BACKDROP_STEP = 2;

/** What the user chose in the wizard. */
export interface SetupResult {
  mood: Mood;
  /** Null when the user skipped the photos. */
  avatarFiles: AvatarFiles | null;
}

interface OnboardingProps {
  /** A signed-in user starts at the avatar step. A visitor starts at the sign-in step. */
  signedIn: boolean;
  /** Why the last sign-in failed, or null. Shown on the sign-in step. */
  signInError: string | null;
  /** The backdrop that is selected when the wizard opens. */
  initialMood: Mood;
  /** Leaves the page for Auth0. When the user comes back signed in, the app opens the wizard at the avatar step. */
  onSignIn: () => Promise<void>;
  /** Closes the wizard and stays in the demo studio. */
  onEnterDemo: () => void;
  /** The signed-in user finished the last step. */
  onDone: (result: SetupResult) => void;
}

/**
 * First-run setup in three steps: sign in, avatar photos, backdrop. A full-screen takeover in logo colours only
 * (the sg-neutral class); colour first appears on the backdrop step.
 */
export function Onboarding({ signedIn, signInError, initialMood, onSignIn, onEnterDemo, onDone }: OnboardingProps) {
  const firstStep = signedIn ? AVATAR_STEP : SIGN_IN_STEP;
  const [step, setStep] = useState(firstStep);
  const [leavingForAuth0, setLeavingForAuth0] = useState(false);
  const [face, setFace] = useState<FacePhotos>({});
  const [body, setBody] = useState<Photo | null>(null);
  const [mood, setMood] = useState<Mood>(initialMood);

  const signIn = () => {
    setLeavingForAuth0(true);
    // On success the browser leaves this page. Only a failure (for example no network) comes back here.
    onSignIn().catch(() => setLeavingForAuth0(false));
  };
  const finish = () => onDone({ mood, avatarFiles: hasPhotos(face, body) ? toAvatarFiles(face, body) : null });

  return (
    <div className="kit-onb sg-neutral">
      <header className="kit-onb__bar">
        <Logo height={34} />
        <div className="kit-onb__nav">
          {step > firstStep ? <TextButton tone="quiet" onClick={() => setStep(step - 1)}>Back</TextButton> : null}
          <span>{step + 1} / {STEPS.length}</span>
        </div>
      </header>
      <div className="kit-onb__body">
        <div className="kit-onb__intro">
          <h1 className="kit-onb__title">{STEPS[step].title}</h1>
          <p className="kit-onb__desc">{STEPS[step].description}</p>
        </div>
        {/* The key restarts the entry animation on every step. */}
        <div className="kit-onb__step" key={step}>
          {step === AVATAR_STEP ? <AvatarCapture face={face} setFace={setFace} body={body} setBody={setBody} />
            : step === BACKDROP_STEP ? <BackdropPicker size="lg" value={mood} onChange={setMood} />
            // The sign-in step has no content. The empty element keeps the buttons in the same place as on the other steps.
            : <span />}
          <div className="kit-onb__actions">
            {step === SIGN_IN_STEP ? (
              <>
                <Button size="lg" block loading={leavingForAuth0} onClick={signIn}>Sign in</Button>
                {signInError ? <p className="kit-onb__error" role="alert">Sign-in failed. {signInError}</p> : null}
                <TextButton tone="quiet" onClick={onEnterDemo}>Enter demo studio</TextButton>
              </>
            ) : step === AVATAR_STEP ? (
              <>
                <Button size="lg" block disabled={!hasPhotos(face, body)} onClick={() => setStep(BACKDROP_STEP)}>Continue</Button>
                <TextButton tone="quiet" onClick={() => setStep(BACKDROP_STEP)}>Skip for now</TextButton>
              </>
            ) : (
              <Button size="lg" block onClick={finish}>Open studio</Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
