// The one place where the website talks to the backend.
//
// Sign-in is not here. Auth0 handles it: see src/auth/.
//
// The real backend does not exist yet, so the app ships with USE_MOCK_API = true and every call is simulated
// in the browser. The paths and message shapes in the real branches come from the design handoff
// (design/design_handoff_supergeil_mirror/README.md, "Backend contract"). They are assumptions and have never
// run against a server. Confirm them with whoever builds the backend before you set the switch to false.

import type { AvatarFiles, Category, LivePose } from '../types';

/** true: every call below is simulated in the browser. false: calls go to the local backend. */
export const USE_MOCK_API: boolean = true;

const API_BASE = 'http://localhost:8000';
const WS_GARMENTS = 'ws://localhost:8000/ws/garments';
const WS_POSE = 'ws://localhost:8000/ws/pose';

/** One clothing photo on its way to the backend. */
export interface ClothesUpload {
  /** Id the browser gives the garment before the backend knows it. */
  id: string;
  file: File;
  name: string;
  /** Local URL of the photo, shown on the tile while the garment is processed. */
  previewUrl: string;
}

/** What the backend reports when one uploaded garment is ready to wear. */
export interface ReadyGarment {
  /** Cutout image for the tile. */
  src: string;
  category: Category;
  color: string;
  meshUrl?: string;
}

const wait = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));

async function post(path: string, body: FormData | object): Promise<unknown> {
  const isForm = body instanceof FormData;
  const response = await fetch(API_BASE + path, {
    method: 'POST',
    credentials: 'include',
    body: isForm ? body : JSON.stringify(body),
    headers: isForm ? undefined : { 'Content-Type': 'application/json' },
  });
  if (!response.ok) throw new Error(`${path} failed with status ${response.status}`);
  return response.json();
}

/** Guess the category from the file name, for example "black-jeans.png" is bottoms. Anything unknown is a top. */
export function guessCategory(name: string): Category {
  const lower = name.toLowerCase();
  if (/(pant|trouser|jean|denim|skirt|short|legging|chino)/.test(lower)) return 'bottoms';
  if (/(coat|jacket|blazer|parka|trench|cardigan|gilet)/.test(lower)) return 'outerwear';
  return 'tops';
}

const FALLBACK_COLOR = '#9C958B';

/** Mock only: the average colour of a photo, so the placeholder mannequin can wear it. A white backdrop is ignored. */
function sampleColor(imageUrl: string): Promise<string> {
  return new Promise(resolve => {
    const image = new Image();
    image.onerror = () => resolve(FALLBACK_COLOR);
    image.onload = () => {
      const SIZE = 24;
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = SIZE;
      const context = canvas.getContext('2d');
      if (!context) return resolve(FALLBACK_COLOR);
      context.drawImage(image, 0, 0, SIZE, SIZE);
      const pixels = context.getImageData(0, 0, SIZE, SIZE).data;

      // Sum the colour of all visible pixels, and separately of the visible pixels that are not near-white.
      const all = { r: 0, g: 0, b: 0, count: 0 };
      const notWhite = { r: 0, g: 0, b: 0, count: 0 };
      for (let i = 0; i < pixels.length; i += 4) {
        const [r, g, b, alpha] = [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]];
        if (alpha < 128) continue;
        all.r += r; all.g += g; all.b += b; all.count += 1;
        if (r > 232 && g > 232 && b > 232) continue;
        notWhite.r += r; notWhite.g += g; notWhite.b += b; notWhite.count += 1;
      }
      // A garment that is white itself has no "not white" pixels, so fall back to all pixels.
      const sum = notWhite.count ? notWhite : all;
      if (!sum.count) return resolve(FALLBACK_COLOR);
      resolve(`rgb(${Math.round(sum.r / sum.count)},${Math.round(sum.g / sum.count)},${Math.round(sum.b / sum.count)})`);
    };
    image.src = imageUrl;
  });
}

/** Send the face photos. The backend reconstructs the head from them. */
export async function uploadFaceAngles(face: AvatarFiles['face']): Promise<void> {
  if (USE_MOCK_API) {
    await wait(2600);
    return;
  }
  const form = new FormData();
  if (face.front) form.append('front', face.front);
  if (face.left) form.append('left', face.left);
  if (face.right) form.append('right', face.right);
  await post('/avatar/face', form);
}

/**
 * Send the full-body photo. The backend sizes the body from it.
 * The real endpoint is expected to answer with the URL of the finished avatar (.glb file). Nothing reads that answer
 * yet, because the app still shows the placeholder mannequin.
 */
export async function uploadBodyPhoto(photo: File | undefined): Promise<void> {
  if (USE_MOCK_API) {
    await wait(2400);
    return;
  }
  const form = new FormData();
  if (photo) form.append('photo', photo);
  await post('/avatar/body', form);
}

/**
 * Upload clothing photos. The backend works through them one by one.
 * onReady runs once per item when its garment is ready. Call the returned function to stop listening.
 */
export function batchUploadClothes(items: ClothesUpload[], onReady: (id: string, garment: ReadyGarment) => void): () => void {
  if (USE_MOCK_API) {
    // The first garment is ready after 4s, then one more every 1.1s.
    const timers = items.map((item, index) =>
      setTimeout(async () => {
        onReady(item.id, { src: item.previewUrl, color: await sampleColor(item.previewUrl), category: guessCategory(item.name) });
      }, 4000 + index * 1100),
    );
    return () => timers.forEach(clearTimeout);
  }

  const socket = new WebSocket(WS_GARMENTS);
  socket.onmessage = event => {
    const message = JSON.parse(event.data);
    if (message.type === 'garment_ready') {
      onReady(message.clientId, { src: message.cutoutUrl, meshUrl: message.meshUrl, category: message.category, color: message.color });
    }
  };
  const form = new FormData();
  items.forEach(item => form.append('files', item.file));
  form.append('clientIds', items.map(item => item.id).join(','));
  post('/garments/batch', form).catch(error => console.error('Clothes upload failed', error));
  return () => socket.close();
}

/** Put a garment on the avatar (on = true) or take it off (on = false). */
export async function equipGarment(garmentId: string, on: boolean): Promise<void> {
  if (USE_MOCK_API) {
    await wait(850);
    return;
  }
  await post('/avatar/equip', { garmentId, on });
}

/**
 * Receive body-tracking frames while Live movement is on. Call the returned function to stop.
 * The mock sends a slow idle sway at 15 frames per second. It does not track the webcam.
 */
export function subscribeLivePose(onPose: (pose: LivePose) => void): () => void {
  if (USE_MOCK_API) {
    const start = performance.now();
    const timer = setInterval(() => {
      const seconds = (performance.now() - start) / 1000;
      onPose({
        lean: 0.05 * Math.sin(seconds * 0.9),
        twist: 0.14 * Math.sin(seconds * 0.5),
        armL: 0.32 + 0.3 * Math.sin(seconds * 1.1),
        armR: 0.24 + 0.24 * Math.sin(seconds * 0.8 + 1),
        head: 0.07 * Math.sin(seconds * 1.3),
      });
    }, 66);
    return () => clearInterval(timer);
  }

  const socket = new WebSocket(WS_POSE);
  socket.onmessage = event => onPose(JSON.parse(event.data));
  return () => socket.close();
}
