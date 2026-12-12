import { useEffect, useRef, useState } from 'react';
import { matchStudioViews } from '../../../shared/studioViews';
import { Button } from '../components/core/Button';
import { Eyebrow } from '../components/core/Eyebrow';
import { TextButton } from '../components/core/TextButton';
import { Sheet } from '../components/overlay/Sheet';
import { headBuildOptions } from '../services/avatar';
import type { BodyProfile } from '../services/bodyProfile';
import { isLocalHead } from '../services/localHead';
import type { AvatarFiles, FacePhotos, Photo } from '../types';
import { AvatarCapture, hasPhotos, toAvatarFiles } from './AvatarCapture';
import { BodyDetailsForm, toBodyDetailsDraft, toBodyProfile } from './BodyDetailsForm';

interface EditAvatarSheetProps {
  onClose: () => void;
  demo?: { hasHead: boolean; toggleModel: () => void; profile: BodyProfile };
  onBuild: (files: AvatarFiles, demoProfile?: BodyProfile) => void;
  previewing: boolean;
  onPreview: (file: File | null) => void;
}

/** Guests can adjust the same measurements that a signed-in user edits in Account. */
export function EditAvatarSheet({ onClose, onBuild, demo, previewing, onPreview }: EditAvatarSheetProps) {
  const picker = useRef<HTMLInputElement>(null);
  const viewsPicker = useRef<HTMLInputElement>(null);
  const [options, setOptions] = useState({ studio: false, flux: false });
  const [flux, setFlux] = useState(false);
  const [studio, setStudio] = useState<File[]>();
  const [invalidSet, setInvalidSet] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    headBuildOptions(controller.signal).then(setOptions).catch(() => {});
    return () => controller.abort();
  }, []);
  const chooseViews = (input: HTMLInputElement) => {
    const files = Array.from(input.files ?? []);
    input.value = '';
    if (!files.length) return;
    const matched = matchStudioViews(files);
    setInvalidSet(!matched);
    if (matched) setStudio(files);
  };
  const [invalid, setInvalid] = useState(false);
  const [checking, setChecking] = useState(false);
  const openHead = async (input: HTMLInputElement) => {
    const file = input.files?.[0];
    if (!file) return;
    input.value = '';
    setChecking(true);
    const valid = await isLocalHead(file);
    setChecking(false);
    if (!input.isConnected) return;
    setInvalid(!valid);
    if (valid) onPreview(file);
  };
  const [face, setFace] = useState<FacePhotos>({});
  const [body, setBody] = useState<Photo | null>(null);
  const [draft, setDraft] = useState(() => toBodyDetailsDraft(demo?.profile ?? null));
  const next = demo && toBodyProfile(draft);
  const changed = next && (next.gender !== demo?.profile.gender ||
    next.heightCm !== demo?.profile.heightCm || next.weightKg !== demo?.profile.weightKg);
  const partialFace = flux ? !(face.front && face.left && face.right) : !face.front && !!(face.left || face.right);
  const ready = !partialFace && (!demo || !!next) && (changed || hasPhotos(face, body) || !!studio);
  const submit = () => {
    if (!ready) return;
    const files: AvatarFiles = studio ? { face: { studio } } : toAvatarFiles(face, body);
    if (flux) files.face.flux = true;
    onBuild(files, next ? { ...demo?.profile, ...next } : undefined);
  };
  return (
    <Sheet
      title="Edit avatar" description="Face and body are separate. Update either." onClose={onClose}
      footer={<Button size="lg" block disabled={!ready || checking} onClick={submit}>Build avatar</Button>}
    >
      {demo && (
        <details className="demo-measurements">
          <summary>Body details · {draft.gender === 'female' ? 'Female' : 'Male'} · {draft.heightCm} cm · {draft.weightKg} kg</summary>
          <BodyDetailsForm value={draft} onChange={setDraft} />
        </details>
      )}
      {!studio && <AvatarCapture face={face} setFace={setFace} body={body} setBody={setBody}
        flux={flux} onFluxChange={options.flux ? setFlux : undefined} />}
      {options.studio && !flux && !hasPhotos(face, body) && !partialFace && (
        <section className="kit-section">
          <div className="kit-section__head">
            <Eyebrow as="h3">4K studio head</Eyebrow>
            <input ref={viewsPicker} hidden type="file" accept=".png" multiple onChange={event => chooseViews(event.currentTarget)} />
            {studio
              ? <TextButton onClick={() => setStudio(undefined)}>Remove views</TextButton>
              : <TextButton onClick={() => viewsPicker.current?.click()}>Choose six PNGs</TextButton>}
          </div>
          <p className="fit-guidance">
            {studio ? 'Six views ready. Building the head on this Mac takes a few minutes.'
              : 'Use the six cutouts from a Supergeil 1 studio build. Keep their original file names.'}
          </p>
          {invalidSet && <p className="fit-guidance" role="alert">Choose the front, left, right, both profiles and back together.</p>}
        </section>
      )}
      {!studio && !hasPhotos(face, body) && !changed && (
        <section className="kit-section">
          <div className="kit-section__head">
            <Eyebrow as="h3">Saved 3D head</Eyebrow>
            <input ref={picker} type="file" accept=".glb" hidden onChange={event => openHead(event.currentTarget)} />
            <TextButton icon="rotate" disabled={checking} onClick={() => picker.current?.click()}>
              {checking ? 'Checking file…' : 'Open .glb'}
            </TextButton>
          </div>
          <p className="fit-guidance">Preview a Supergeil or FLAME + FLUX head on this device. Your saved avatar stays unchanged.</p>
          {invalid && <p className="fit-guidance" role="alert">Choose a complete Supergeil head file with embedded textures.</p>}
          {previewing && <Button variant="outline" block onClick={() => onPreview(null)}>Restore previous head</Button>}
        </section>
      )}
      {demo && <Button variant="quiet" block onClick={demo.toggleModel}>{demo.hasHead ? 'Use plain mannequin' : 'Use studio model'}</Button>}
    </Sheet>
  );
}
