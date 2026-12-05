import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import portraits from '../assets/critics/portraits.webp';
import type { AvatarCaptureHandle } from '../avatar/MannequinAvatar';
import { Button } from '../components/core/Button';
import { IconButton } from '../components/core/IconButton';
import { Spinner } from '../components/core/Spinner';
import type { Garment } from '../types';
import { CRITICS, fetchCritiques, type CritiqueNotes } from './critics';

type Review =
  | { status: 'loading'; preview?: string }
  | { status: 'ready'; preview: string; critiques: CritiqueNotes }
  | { status: 'error'; preview?: string; message: string };

interface CriticsSheetProps {
  outfit: readonly Garment[];
  signedIn: boolean;
  captureOutfit: AvatarCaptureHandle['captureOutfit'];
  getIdToken: () => Promise<string>;
  onSignIn: () => Promise<void>;
  onClose: () => void;
}

export function CriticsSheet({ outfit, signedIn, captureOutfit, getIdToken, onSignIn, onClose }: CriticsSheetProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [review, setReview] = useState<Review>({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  const hasOutfit = outfit.length > 0;

  useLayoutEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const opener = document.activeElement;
    dialog.showModal();
    return () => {
      dialog.close();
      if (opener instanceof HTMLElement) opener.focus();
    };
  }, []);

  useEffect(() => {
    if (!signedIn || !hasOutfit) return;
    const controller = new AbortController();
    const { signal } = controller;
    let preview: string | undefined;

    async function runReview() {
      try {
        const image = await captureOutfit(signal);
        if (signal.aborted) return;
        if (!image) throw new Error('The mirror image is unavailable. Try again when the avatar is visible.');
        preview = URL.createObjectURL(image);
        setReview({ status: 'loading', preview });
        const idToken = await getIdToken().catch(() => {
          throw new Error('Your sign-in has ended. Sign in again to get feedback.');
        });
        if (signal.aborted) return;
        const critiques = await fetchCritiques(image, idToken, signal);
        if (!signal.aborted) setReview({ status: 'ready', preview, critiques });
      } catch (error) {
        if (!signal.aborted) {
          setReview({ status: 'error', preview, message: error instanceof Error ? error.message : 'Outfit feedback is unavailable.' });
        }
      }
    }

    void runReview();
    return () => {
      controller.abort();
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [attempt, captureOutfit, getIdToken, hasOutfit, signedIn]);

  const retry = () => {
    setReview({ status: 'loading' });
    setAttempt(count => count + 1);
  };

  return (
    <dialog
      ref={dialogRef} className="sg-sheet critics-sheet" aria-labelledby="critics-title"
      onCancel={event => { event.preventDefault(); onClose(); }}
      onClick={event => {
        if (event.target !== event.currentTarget) return;
        const { left, right, top, bottom } = event.currentTarget.getBoundingClientRect();
        if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) onClose();
      }}
    >
      <header className="sg-sheet__head critics-sheet__head">
        <div>
          <h2 className="sg-sheet__title" id="critics-title">The critics</h2>
          <p className="sg-sheet__desc">Six imagined takes from GPT, based on a frame of your mirror avatar.</p>
        </div>
        <IconButton icon="x" label="Close outfit feedback" variant="ghost" onClick={onClose} />
      </header>

      <div className="critics-sheet__body" tabIndex={0} role="region" aria-label="Outfit critiques">
        <div className="critics-review">
          <div>
            <section className="critics-outfit" aria-labelledby="reviewed-outfit">
              <h3 id="reviewed-outfit">In your mirror</h3>
              {hasOutfit ? (
                <ul>
                  {outfit.map(garment => (
                    <li key={garment.id}>
                      {garment.src
                        ? <img className="critics-outfit__swatch" src={garment.src} alt="" />
                        : <span className="critics-outfit__swatch" style={{ backgroundColor: garment.color }} aria-hidden="true" />}
                      {garment.name}
                    </li>
                  ))}
                </ul>
              ) : <p>Put on a piece in the mirror to get a critique.</p>}
            </section>
            {hasOutfit && !signedIn ? (
              <div className="critics-review__status">
                <p>Sign in to get GPT outfit feedback.</p>
                <Button size="sm" onClick={() => void onSignIn()}>Sign in</Button>
              </div>
            ) : null}
            {hasOutfit && signedIn && review.status === 'loading' ? (
              <div className="critics-review__status" role="status">
                <Spinner size={16} />
                <p>{review.preview ? 'The critics are reviewing your look…' : 'Capturing your outfit…'}</p>
              </div>
            ) : null}
            {hasOutfit && signedIn && review.status === 'error' ? (
              <div className="critics-review__status">
                <p role="alert">{review.message}</p>
                <Button size="sm" variant="outline" onClick={retry}>Try again</Button>
              </div>
            ) : null}
          </div>
          {review.preview ? (
            <figure className="critics-review__frame">
              <img src={review.preview} alt="The captured outfit on your mirror avatar" />
              <figcaption>Mirror frame</figcaption>
            </figure>
          ) : null}
        </div>

        <div className="critics-grid">
          {CRITICS.map((critic, index) => (
            <article key={critic.id} className="critic-card">
              <div className="critic-card__photo" aria-hidden="true">
                <div
                  className="critic-card__portrait"
                  style={{ backgroundImage: `url(${portraits})`, backgroundPosition: `${(index % 3) * 50}% ${index < 3 ? 0 : 100}%` }}
                />
              </div>
              <div className="critic-card__body">
                <h3>{critic.name}</h3>
                <p className="critic-card__lens">{critic.lens}</p>
                {review.status === 'ready' ? <p className="critic-card__note">{review.critiques[critic.id]}</p> : null}
              </div>
            </article>
          ))}
        </div>
      </div>
    </dialog>
  );
}
