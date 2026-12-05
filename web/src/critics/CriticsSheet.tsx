import { useLayoutEffect, useRef } from 'react';
import portraits from '../assets/critics/portraits.webp';
import { IconButton } from '../components/core/IconButton';
import type { Garment } from '../types';
import { getCritiques } from './critics';

interface CriticsSheetProps {
  outfit: readonly Garment[];
  onClose: () => void;
}

export function CriticsSheet({ outfit, onClose }: CriticsSheetProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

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
          <p className="sg-sheet__desc">Six imagined takes on your outfit.</p>
        </div>
        <IconButton icon="x" label="Close outfit feedback" variant="ghost" onClick={onClose} />
      </header>

      <div className="critics-sheet__body" tabIndex={0} role="region" aria-label="Outfit critiques">
        <section className="critics-outfit" aria-labelledby="reviewed-outfit">
          <h3 id="reviewed-outfit">In your mirror</h3>
          {outfit.length ? (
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

        <div className="critics-grid">
          {getCritiques(outfit).map((critic, index) => (
            <article key={critic.name} className="critic-card">
              <div className="critic-card__photo" aria-hidden="true">
                <div
                  className="critic-card__portrait"
                  style={{ backgroundImage: `url(${portraits})`, backgroundPosition: `${(index % 3) * 50}% ${index < 3 ? 0 : 100}%` }}
                />
              </div>
              <div className="critic-card__body">
                <h3>{critic.name}</h3>
                <p className="critic-card__lens">{critic.lens}</p>
                {critic.note ? <p className="critic-card__note">{critic.note}</p> : null}
              </div>
            </article>
          ))}
        </div>
      </div>
    </dialog>
  );
}
