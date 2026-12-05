import { Button } from '../components/core/Button';
import { Sheet } from '../components/overlay/Sheet';

interface AccountSheetProps {
  email: string;
  onClose: () => void;
  onSignOut: () => void;
}

/** Sheet for a signed-in user: who they are, and the way out. */
export function AccountSheet({ email, onClose, onSignOut }: AccountSheetProps) {
  return (
    <Sheet
      title="Account" description={'Signed in as ' + email} onClose={onClose}
      footer={<Button variant="outline" block onClick={onSignOut}>Sign out</Button>}
    />
  );
}
