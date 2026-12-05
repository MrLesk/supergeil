import { useState } from 'react';
import { Button } from '../components/core/Button';
import { Sheet } from '../components/overlay/Sheet';
import type { AvatarFiles, FacePhotos, Photo } from '../types';
import { AvatarCapture, toAvatarFiles } from './AvatarCapture';

interface EditAvatarSheetProps {
  onClose: () => void;
  /** Starts the avatar build. The parent closes the sheet; progress then shows on the mirror itself. */
  onBuild: (files: AvatarFiles) => void;
}

/** Sheet to replace the face photos, the body photo, or both. */
export function EditAvatarSheet({ onClose, onBuild }: EditAvatarSheetProps) {
  const [face, setFace] = useState<FacePhotos>({});
  const [body, setBody] = useState<Photo | null>(null);
  return (
    <Sheet
      title="Edit avatar" description="Face and body are separate. Update either." onClose={onClose}
      footer={<Button size="lg" block onClick={() => onBuild(toAvatarFiles(face, body))}>Build avatar</Button>}
    >
      <AvatarCapture face={face} setFace={setFace} body={body} setBody={setBody} />
    </Sheet>
  );
}
