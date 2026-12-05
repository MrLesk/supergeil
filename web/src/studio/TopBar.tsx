import { Button } from '../components/core/Button';
import { IconButton } from '../components/core/IconButton';
import { Logo } from '../components/core/Logo';
import { TextButton } from '../components/core/TextButton';

interface TopBarProps {
  signedIn: boolean;
  onEditAvatar: () => void;
  /** Opens the account sheet. Only reachable when signed in. */
  onAccount: () => void;
  /** Opens the setup wizard. Only reachable in the demo studio. */
  onSignIn: () => void;
}

/** Floating top bar: the Supergeil logo on the left; "Edit avatar" plus "Sign in" (demo studio) or the account button (signed in) on the right. */
export function TopBar({ signedIn, onEditAvatar, onAccount, onSignIn }: TopBarProps) {
  return (
    <header className="kit-top">
      <Logo height={34} />
      <div className="kit-top__actions">
        <TextButton onClick={onEditAvatar}>Edit avatar</TextButton>
        {signedIn
          ? <IconButton icon="user-round" label="Account" size="sm" variant="solid" onClick={onAccount} />
          : <Button variant="solid" size="sm" onClick={onSignIn}>Sign in</Button>}
      </div>
    </header>
  );
}
