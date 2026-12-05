import type { Category } from '../types';

// The order matches the portrait sheet, left to right and top to bottom.
export const CRITICS = [
  { id: 'cruella', name: 'Cruella de Vil', lens: 'Drama and contrast' },
  { id: 'anna', name: 'Anna Wintour', lens: 'The editorial edit' },
  { id: 'karl', name: 'Karl Lagerfeld', lens: 'Precision and tailoring' },
  { id: 'coco', name: 'Coco Chanel', lens: 'Ease and elegance' },
  { id: 'law', name: 'Law Roach', lens: 'Red-carpet storytelling' },
  { id: 'iris', name: 'Iris Apfel', lens: 'Colour and collecting' },
] as const;

export type CriticId = (typeof CRITICS)[number]['id'];
export type CritiqueNotes = Record<CriticId, string>;

export async function fetchCritiques(image: Blob, layers: readonly Category[], idToken: string, signal: AbortSignal): Promise<CritiqueNotes> {
  const response = await fetch('/api/critics/review', {
    method: 'POST',
    headers: { Authorization: `Bearer ${idToken}`, 'Content-Type': 'image/jpeg', 'X-Outfit-Layers': layers.join(',') },
    body: image,
    signal,
  });
  if (response.status === 401) throw new Error('Your sign-in has ended. Sign in again to get feedback.');
  if (response.status === 503) throw new Error('Outfit feedback is not set up on this server.');
  if (!response.ok) throw new Error('The critics could not review this image. Try again.');

  const answer = await response.json() as { critiques?: Partial<CritiqueNotes> };
  if (!answer.critiques || !CRITICS.every(({ id }) => typeof answer.critiques?.[id] === 'string' && answer.critiques[id]?.trim())) {
    throw new Error('The critics returned an incomplete review. Try again.');
  }
  return answer.critiques as CritiqueNotes;
}
