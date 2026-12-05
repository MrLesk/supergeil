import { createHash, randomUUID } from 'node:crypto';
import { createReadStream, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Express, Request, Response } from 'express';
import type { ForSignedInUser } from './auth.ts';
import { readMultipartForm, sendBytes, UploadError } from './binaryHttp.ts';
import { AVATARS_DIR, HEAD_WORKER_URL } from './config.ts';
import type { UsersDb } from './usersDb.ts';

const FACE_ANGLES = ['front', 'left', 'right'] as const;
type FaceAngle = (typeof FACE_ANGLES)[number];

interface WorkerJobResponse {
  jobId: string;
  status: 'queued' | 'running' | 'ready' | 'failed';
  step: number;
  message: string;
  error: string | null;
  result: {
    headGlbPath: string;
    frontCutoutPath: string;
    neckSkinHex: string;
    timings: Record<string, number>;
  } | null;
}

export interface AvatarRouteOptions {
  avatarsDir?: string;
  workerUrl?: string;
}

function userFolderName(userId: string): string {
  return createHash('sha256').update(userId).digest('hex').slice(0, 24);
}

/**
 * Where the head worker saves the normalized photo of one face angle: in the owner's folder, under this name
 * (head_worker/service.py, normalize_three_angles). The worker writes all three photos during its first step.
 */
function normalizedFaceFile(workDir: string, angle: FaceAngle): string {
  return join(workDir, `selfie_${angle}_normalized.png`);
}

/**
 * What the website gets when a build has failed. The worker's own error text (job.error) stays on this computer,
 * because it can hold file paths with the name of the computer's user. The worker prints the full error in the
 * terminal of the server.
 */
const HEAD_BUILD_FAILED = 'The 3D head build failed. The terminal of the local server shows why.';

/** The worker counts its steps from 0. Step 0 normalizes the photos, so from step 1 on the three files exist. */
const FIRST_STEP_WITH_NORMALIZED_FACES = 1;

/** The addresses of the three normalized photos of one job, for the website. The routes are at the end of this file. */
function normalizedFaceUrls(ownerKey: string, jobId: string): Record<FaceAngle, string> {
  const jobUrl = `${ownerKey === 'demo' ? '/api/demo/avatar' : '/api/avatar'}/jobs/${encodeURIComponent(jobId)}`;
  return { front: `${jobUrl}/faces/front`, left: `${jobUrl}/faces/left`, right: `${jobUrl}/faces/right` };
}

const GLB_CONTENT_TYPE = 'model/gltf-binary';

/**
 * Sends one file from the disk, or status 404 when it does not exist.
 * "no-store" tells the browser to keep no copy, because the next build writes a new file under the same name.
 */
function streamFile(filePath: string, contentType: string, response: Response): void {
  if (!existsSync(filePath)) {
    response.status(404).json({ error: 'File not found.' });
    return;
  }
  const stat = statSync(filePath);
  response.status(200);
  response.setHeader('Content-Type', contentType);
  response.setHeader('Content-Length', String(stat.size));
  response.setHeader('Cache-Control', 'no-store');
  createReadStream(filePath).pipe(response);
}

/** The largest upload of face photos. Three phone photos have 2 to 6 MB each. */
const MAX_FACE_UPLOAD_BYTES = 40 * 1024 * 1024;

/** Saves the uploaded face photos in uploadDir and returns their paths. Throws an UploadError for a bad upload. */
async function parseUploadedFaceFiles(request: Request, uploadDir: string): Promise<Partial<Record<FaceAngle, string>>> {
  const form = await readMultipartForm(request, MAX_FACE_UPLOAD_BYTES);
  mkdirSync(uploadDir, { recursive: true });

  const saved: Partial<Record<FaceAngle, string>> = {};
  for (const angle of FACE_ANGLES) {
    const entry = form.get(angle);
    if (entry instanceof File && entry.size > 0) {
      const ext = entry.type === 'image/png' ? '.png' : '.jpg';
      const target = join(uploadDir, `raw_${angle}${ext}`);
      const buf = Buffer.from(await entry.arrayBuffer());
      writeFileSync(target, buf);
      saved[angle] = target;
    }
  }
  if (!saved.front && !saved.left && !saved.right) {
    throw new UploadError(400, 'Attach at least one face photo (front, left, or right).');
  }
  return saved;
}

export function registerAvatarRoutes(
  app: Express,
  users: UsersDb,
  forSignedInUser: ForSignedInUser,
  options: AvatarRouteOptions = {},
): void {
  const avatarsDir = options.avatarsDir ?? AVATARS_DIR;
  const workerUrl = options.workerUrl ?? HEAD_WORKER_URL;

  // Maps jobId -> owner key ('demo' or Auth0 userId) so users can only inspect their own jobs.
  const jobOwners = new Map<string, string>();

  // PRIVACY: a head is a person's face. It must only reach the person it belongs to.
  // The head of a signed-in user is saved for the account. A Demo Studio visitor has no account, so the server keeps
  // no head for them. It only remembers which file each finished demo job made (jobId -> head file). Only the browser
  // that started a job knows its jobId, so only that browser can download the head.
  // Do not add a route that gives one head to every visitor.
  const demoHeadFiles = new Map<string, string>();

  /**
   * The folder with the uploads and the build results of one job.
   * A signed-in user has one folder for all their jobs. Every demo job has its own folder: all demo visitors share
   * the owner key 'demo', so in one shared folder two visitors could get each other's photos and head.
   */
  const jobWorkDir = (ownerKey: string, jobId: string) =>
    (ownerKey === 'demo' ? join(avatarsDir, 'demo', jobId) : join(avatarsDir, userFolderName(ownerKey)));

  async function startJobForOwner(ownerKey: string, request: Request, response: Response): Promise<void> {
    const jobId = randomUUID();
    const workDir = jobWorkDir(ownerKey, jobId);
    const uploadDir = join(workDir, 'uploads');
    let faces: Partial<Record<FaceAngle, string>>;
    try {
      faces = await parseUploadedFaceFiles(request, uploadDir);
    } catch (error: unknown) {
      const status = typeof error === 'object' && error !== null && 'status' in error ? Number((error as { status: number }).status) : 400;
      response.status(status).json({ error: error instanceof Error ? error.message : 'Invalid upload.' });
      return;
    }

    jobOwners.set(jobId, ownerKey);

    let workerResponse: globalThis.Response;
    try {
      workerResponse = await fetch(`${workerUrl}/jobs/head`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jobId, userDir: workDir, faces }),
      });
    } catch {
      jobOwners.delete(jobId);
      response.status(503).json({ error: `The local 3D head worker does not answer at ${workerUrl}.` });
      return;
    }

    if (!workerResponse.ok) {
      jobOwners.delete(jobId);
      response.status(502).json({ error: 'The local 3D head worker rejected the job.' });
      return;
    }

    const payload = (await workerResponse.json()) as WorkerJobResponse;
    response.status(202).json({
      jobId: payload.jobId,
      status: payload.status,
      step: payload.step,
      message: payload.message,
    });
  }

  async function pollJobForOwner(ownerKey: string, jobId: string, response: Response): Promise<void> {
    if (jobOwners.get(jobId) !== ownerKey) {
      response.status(404).json({ error: 'Job not found.' });
      return;
    }

    let workerResponse: globalThis.Response;
    try {
      workerResponse = await fetch(`${workerUrl}/jobs/${encodeURIComponent(jobId)}`);
    } catch {
      response.status(503).json({ error: 'Could not reach the local 3D head worker.' });
      return;
    }

    if (!workerResponse.ok) {
      response.status(workerResponse.status).json({ error: 'Job not found on worker.' });
      return;
    }

    const job = (await workerResponse.json()) as WorkerJobResponse;
    if (job.status === 'ready' && job.result) {
      if (ownerKey === 'demo') {
        demoHeadFiles.set(jobId, job.result.headGlbPath);
        response.json({
          jobId: job.jobId,
          status: 'ready',
          step: 3,
          message: job.message,
          avatar: {
            headUrl: `/api/demo/avatar/jobs/${encodeURIComponent(jobId)}/head.glb`,
            neckSkinHex: job.result.neckSkinHex,
          },
          timings: job.result.timings,
        });
        return;
      }

      // The finished head file moves into the database, where everything of a signed-in user is kept (usersDb.ts).
      // The file in the work folder is only what the worker left behind. Nothing reads it after this line.
      const stored = users.saveAvatar(ownerKey, {
        headGlb: readFileSync(job.result.headGlbPath),
        neckSkinHex: job.result.neckSkinHex,
      });
      response.json({
        jobId: job.jobId,
        status: 'ready',
        step: 3,
        message: job.message,
        avatar: {
          headUrl: `/api/avatar/head.glb?v=${encodeURIComponent(stored.updatedAt)}`,
          neckSkinHex: stored.neckSkinHex,
        },
        timings: job.result.timings,
      });
      return;
    }

    response.json({
      jobId: job.jobId,
      status: job.status,
      step: job.step,
      message: job.message,
      error: job.status === 'failed' ? HEAD_BUILD_FAILED : null,
      // The website shows these photos while the later steps run. Null while the worker still normalizes them.
      normalizedFaceUrls: job.step >= FIRST_STEP_WITH_NORMALIZED_FACES ? normalizedFaceUrls(ownerKey, jobId) : null,
    });
  }

  /** Sends one normalized face photo of a job to the owner of that job. Anyone else gets status 404. */
  function sendNormalizedFace(ownerKey: string, request: Request, response: Response): void {
    const jobId = String(request.params.jobId ?? '');
    // The angle comes from the URL. Only the three known names are accepted, so it can never point to another file.
    const angle = FACE_ANGLES.find(known => known === request.params.angle);
    if (jobOwners.get(jobId) !== ownerKey || !angle) {
      response.status(404).json({ error: 'Photo not found.' });
      return;
    }
    // The check above found this jobId in our own list, so it is one of our ids and safe to use in a folder name.
    streamFile(normalizedFaceFile(jobWorkDir(ownerKey, jobId), angle), 'image/png', response);
  }

  // --- Authenticated per-user avatar endpoints ---
  app.get('/api/avatar', forSignedInUser((user, _request, response) => {
    const stored = users.getAvatar(user.userId);
    if (!stored) {
      response.json({ avatar: null });
      return;
    }
    response.json({
      avatar: {
        headUrl: `/api/avatar/head.glb?v=${encodeURIComponent(stored.updatedAt)}`,
        neckSkinHex: stored.neckSkinHex,
      },
    });
  }));

  app.get('/api/avatar/head.glb', forSignedInUser((user, _request, response) => {
    const headGlb = users.getAvatarHeadGlb(user.userId);
    if (!headGlb) {
      response.status(404).json({ error: 'No generated head saved for this account.' });
      return;
    }
    sendBytes(response, headGlb, GLB_CONTENT_TYPE);
  }));

  app.post('/api/avatar/face', forSignedInUser((user, request, response) => startJobForOwner(user.userId, request, response)));

  app.get('/api/avatar/jobs/:jobId', forSignedInUser((user, request, response) => {
    const jobId = String(request.params.jobId ?? '');
    return pollJobForOwner(user.userId, jobId, response);
  }));

  app.get('/api/avatar/jobs/:jobId/faces/:angle', forSignedInUser((user, request, response) => {
    sendNormalizedFace(user.userId, request, response);
  }));

  // --- Local Demo Studio endpoints (used only when visiting without signing in) ---
  // A visitor can build a head from their own photos and gets it for the current visit. The server has no saved and
  // no ready-made demo head: a visitor who has built nothing sees the plain mannequin head.
  app.post('/api/demo/avatar/face', (request, response) => startJobForOwner('demo', request, response));

  app.get('/api/demo/avatar/jobs/:jobId', (request, response) => {
    const jobId = String(request.params.jobId ?? '');
    return pollJobForOwner('demo', jobId, response);
  });

  app.get('/api/demo/avatar/jobs/:jobId/faces/:angle', (request, response) => {
    sendNormalizedFace('demo', request, response);
  });

  app.get('/api/demo/avatar/jobs/:jobId/head.glb', (request, response) => {
    const headFile = demoHeadFiles.get(String(request.params.jobId ?? ''));
    if (!headFile) {
      response.status(404).json({ error: 'Head model not found.' });
      return;
    }
    streamFile(headFile, GLB_CONTENT_TYPE, response);
  });
}
