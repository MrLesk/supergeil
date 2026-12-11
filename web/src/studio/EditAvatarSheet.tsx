import { useState } from 'react';
import { Button } from '../components/core/Button';
import { Sheet } from '../components/overlay/Sheet';
import type { BodyProfile } from '../services/bodyProfile';
import type { AvatarFiles, FacePhotos, Photo } from '../types';
import { AvatarCapture, hasPhotos, toAvatarFiles } from './AvatarCapture';
import { BodyDetailsForm, toBodyDetailsDraft, toBodyProfile } from './BodyDetailsForm';

interface EditAvatarSheetProps {
  onClose: () => void;
  demo?: { hasHead: boolean; toggleModel: () => void; profile: BodyProfile };
  onBuild: (files: AvatarFiles, demoProfile?: BodyProfile) => void;
}

/** Guests can adjust the same measurements that a signed-in user edits in Account. */
export function EditAvatarSheet({ onClose, onBuild, demo }: EditAvatarSheetProps) {
  const [face, setFace] = useState<FacePhotos>({});
  const [body, setBody] = useState<Photo | null>(null);
  const [draft, setDraft] = useState(() => toBodyDetailsDraft(demo?.profile ?? null));
  const next = demo && toBodyProfile(draft);
  const changed = next && (next.gender !== demo?.profile.gender ||
    next.heightCm !== demo?.profile.heightCm || next.weightKg !== demo?.profile.weightKg);
  const partialFace = !face.front && !!(face.left || face.right);
  const ready = !partialFace && (!demo || !!next) && (changed || hasPhotos(face, body));
  const submit = () => {
    if (!ready) return;
    onBuild(toAvatarFiles(face, body), next ? { ...demo?.profile, ...next } : undefined);
  };
  return (
    <Sheet
      title="Edit avatar" description="Face and body are separate. Update either." onClose={onClose}
      footer={<Button size="lg" block disabled={!ready} onClick={submit}>Build avatar</Button>}
    >
      {demo && (
        <details className="demo-measurements">
          <summary>Body details · {draft.gender === 'female' ? 'Female' : 'Male'} · {draft.heightCm} cm · {draft.weightKg} kg</summary>
          <BodyDetailsForm value={draft} onChange={setDraft} />
        </details>
      )}
      <AvatarCapture face={face} setFace={setFace} body={body} setBody={setBody} />
      {demo && <Button variant="quiet" block onClick={demo.toggleModel}>{demo.hasHead ? 'Use plain mannequin' : 'Use studio model'}</Button>}
    </Sheet>
  );
}
