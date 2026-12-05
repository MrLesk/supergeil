// Asks our server for the labels of a clothing photo: its name, a short description, its category and its tags.
//
// The server passes the photo on to an OpenAI model that looks at it (server/src/garmentLabels.ts).
// Only signed-in users can do this, because every photo costs a little money at OpenAI.

import { CATEGORIES, TAG_GROUPS, type Category, type GarmentTag } from '../../../shared/garmentVocabulary';

/** What the server found out about one clothing photo. The fields have the same meaning as in the Garment type. */
export interface GarmentLabels {
  name: string;
  description: string;
  category: Category;
  tags: GarmentTag[];
}

// The photo is made smaller before it is sent. A phone photo has many megabytes, which the model does not need.
// At this size small print on a garment is still readable.
const MAX_SIDE_PX = 1600;
const JPEG_QUALITY = 0.85;

/** A smaller JPEG copy of a photo. See-through parts become white, because JPEG cannot be see-through. */
async function shrinkPhoto(photo: File): Promise<Blob> {
  const image = await createImageBitmap(photo);
  const scale = Math.min(1, MAX_SIDE_PX / Math.max(image.width, image.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('This browser cannot resize photos.');
  context.fillStyle = '#fff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  image.close();
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => (blob ? resolve(blob) : reject(new Error('This browser could not resize the photo.'))), 'image/jpeg', JPEG_QUALITY);
  });
}

/** The tags from a list that this version of the website knows, in the order of the wardrobe filter. Other entries are dropped. */
export function keepKnownTags(tags: unknown[]): GarmentTag[] {
  return TAG_GROUPS.flatMap(group => group.tags.filter((tag: GarmentTag) => tags.includes(tag)));
}

/** The labels in the server's answer, or null when the answer is not what we expect. */
function readLabels(answer: unknown): GarmentLabels | null {
  const labels = typeof answer === 'object' && answer !== null && 'labels' in answer ? answer.labels : null;
  if (typeof labels !== 'object' || labels === null) return null;
  const { name, description, category, tags } = labels as Record<string, unknown>;

  const knownCategory = CATEGORIES.find(known => known === category);
  if (typeof name !== 'string' || !name || typeof description !== 'string' || !knownCategory || !Array.isArray(tags)) return null;
  return { name, description, category: knownCategory, tags: keepKnownTags(tags) };
}

/**
 * Sends one clothing photo to the server and returns its labels. Takes about 5 seconds.
 * Throws when the photo cannot be read or the server gives no labels. The caller then keeps the name it has.
 */
export async function requestGarmentLabels(idToken: string, photo: File): Promise<GarmentLabels> {
  const smallPhoto = await shrinkPhoto(photo);
  const response = await fetch('/api/garments/labels', {
    method: 'POST',
    headers: { Authorization: 'Bearer ' + idToken, 'Content-Type': 'image/jpeg' },
    body: smallPhoto,
  });
  // When the server is not running, the answer can be an error page and not JSON.
  const answer: unknown = await response.json().catch(() => null);
  const labels = response.ok ? readLabels(answer) : null;
  if (!labels) throw new Error(`The server gave no labels for the photo (status ${response.status}).`);
  return labels;
}
