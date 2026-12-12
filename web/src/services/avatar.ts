// Loads and builds the user's 3D head via the local Supergeil server.
// A saved head belongs to an account (/api/avatar). A visitor in the demo studio is not signed in: they can build a head
// for the current visit (/api/demo/avatar). The worker removes these temporary heads after a day.

import type { AvatarFiles, FaceAngle } from '../types';
import { pollBuild } from './pollBuild';
import { fetchAsBlobUrl } from './privateFile';

export interface LoadedAvatarHead {
  /** Local blob: URL of the binary .glb model so Three.js GLTFLoader can load it without auth headers. */
  blobUrl: string;
  /** Sampled lit neck skin hex colour (e.g. "#bb866b") used to match the smooth mannequin body seamlessly. */
  neckSkinHex: string;
}

/** How far a head build is. buildAvatarHead reports this every time it has asked the server. */
export interface HeadBuildProgress {
  /** Index of the build step in progress, as the head worker counts them (head_worker/service.py). */
  step: number;
  /**
   * Local blob: URLs of the normalized face photos, in the order front, left, right.
   * Empty while the worker still normalizes them, and when they could not be downloaded.
   */
  normalizedFaceUrls: string[];
}

const FACE_ANGLES: FaceAngle[] = ['front', 'left', 'right'];

interface AvatarMetadataResponse {
  avatar: {
    headUrl: string;
    neckSkinHex: string;
  } | null;
}

interface JobPollResponse {
  jobId: string;
  status: 'queued' | 'running' | 'ready' | 'failed';
  step: number;
  message?: string;
  error?: string | null;
  /** Where to download the normalized face photos. Null while the worker still normalizes them. */
  normalizedFaceUrls?: Record<FaceAngle, string> | null;
  avatar?: {
    headUrl: string;
    neckSkinHex: string;
  };
}

const wait = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));

function authHeaders(idToken: string | null): HeadersInit {
  return idToken ? { Authorization: 'Bearer ' + idToken } : {};
}

// The normalized photos of the last build. A bubble on the mirror may still show them after the build has ended,
// so they are only freed when the next build brings new ones.
let lastNormalizedFaceUrls: string[] = [];

/**
 * Downloads the three normalized face photos as blob: URLs, in the order front, left, right.
 * The photos are only a preview. So when a download fails, the answer is an empty list and the build goes on.
 */
async function downloadNormalizedFaces(urls: Record<FaceAngle, string>, idToken: string | null): Promise<string[]> {
  try {
    const blobUrls = await Promise.all(FACE_ANGLES.map(angle => fetchAsBlobUrl(urls[angle], idToken)));
    lastNormalizedFaceUrls.forEach(url => URL.revokeObjectURL(url));
    lastNormalizedFaceUrls = blobUrls;
    return blobUrls;
  } catch (error) {
    console.warn('Could not load the normalized face photos', error);
    return [];
  }
}

/**
 * Loads the saved 3D head of the signed-in user. Returns null if the user has no head yet or the server is unreachable.
 * PRIVACY: there is no version of this for visitors who are not signed in, on purpose. A face must only show to its own user.
 */
export async function loadSavedAvatarHead(idToken: string): Promise<LoadedAvatarHead | null> {
  try {
    const response = await fetch('/api/avatar', { headers: authHeaders(idToken) });
    if (!response.ok) return null;
    const data = (await response.json()) as AvatarMetadataResponse;
    if (!data.avatar) return null;
    const blobUrl = await fetchAsBlobUrl(data.avatar.headUrl, idToken);
    return { blobUrl, neckSkinHex: data.avatar.neckSkinHex };
  } catch {
    return null;
  }
}

export async function studioAvailable(signal: AbortSignal): Promise<boolean> {
  const response = await fetch('/api/demo/avatar/studio', { signal });
  return response.ok && (await response.json()).available === true;
}

/**
 * Uploads phone photos or a complete studio set, polls progress, and downloads the finished .glb.
 * onProgress runs after every look at the job, about twice a second, also when nothing has changed.
 */
export async function buildAvatarHead(
  face: AvatarFiles['face'],
  idToken: string | null,
  onProgress: (progress: HeadBuildProgress) => void,
): Promise<LoadedAvatarHead | null> {
  if (!face.front && !face.left && !face.right && !face.studio?.length) return null;

  const form = new FormData();
  for (const file of face.studio ?? []) form.append('studio', file);
  if (face.front) form.append('front', face.front);
  if (face.left) form.append('left', face.left);
  if (face.right) form.append('right', face.right);

  const startUrl = idToken ? '/api/avatar/face' : '/api/demo/avatar/face';
  const startRes = await fetch(startUrl, {
    method: 'POST',
    headers: authHeaders(idToken),
    body: form,
  });
  if (!startRes.ok) {
    const errBody = await startRes.json().catch(() => ({}));
    throw new Error((errBody as { error?: string }).error ?? `Avatar build start failed (${startRes.status})`);
  }

  const started = (await startRes.json()) as JobPollResponse;
  let normalizedFaceUrls: string[] = [];
  // The photos are asked for only once, also when that download fails.
  let askedForNormalizedFaces = false;
  onProgress({ step: started.step ?? 0, normalizedFaceUrls });

  const pollUrl = idToken
    ? `/api/avatar/jobs/${encodeURIComponent(started.jobId)}`
    : `/api/demo/avatar/jobs/${encodeURIComponent(started.jobId)}`;

  for (;;) {
    await wait(400);
    const pollRes = await pollBuild(pollUrl, authHeaders(idToken));
    if (!pollRes.ok) throw new Error(`Lost connection to avatar build job (${pollRes.status})`);
    const job = (await pollRes.json()) as JobPollResponse;
    if (job.status === 'running' && job.normalizedFaceUrls && !askedForNormalizedFaces) {
      askedForNormalizedFaces = true;
      normalizedFaceUrls = await downloadNormalizedFaces(job.normalizedFaceUrls, idToken);
    }
    onProgress({ step: job.step ?? 0, normalizedFaceUrls });

    if (job.status === 'failed') {
      throw new Error(job.error ?? 'Avatar 3D head generation failed.');
    }
    if (job.status === 'ready' && job.avatar) {
      const blobUrl = await fetchAsBlobUrl(job.avatar.headUrl, idToken);
      return { blobUrl, neckSkinHex: job.avatar.neckSkinHex };
    }
  }
}
