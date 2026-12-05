// Live movement: finds the user's body in the webcam picture and reports the pose for the avatar.
//
// MediaPipe Pose Landmarker (a body tracking model from Google) does the finding. It runs inside the browser:
// the model file and the MediaPipe code are served by this website, and no picture leaves the computer.
// poseFromLandmarks.ts turns the body points into the avatar's angles.
//
// MediaPipe guide for the web: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js

import { PoseLandmarker } from '@mediapipe/tasks-vision';
// MediaPipe's engine is a WebAssembly program: a loader script and a binary file. "?url" makes Vite give us the
// address of each file, so they always match the installed version of the package.
import wasmLoaderPath from '@mediapipe/tasks-vision/vision_wasm_internal.js?url';
import wasmBinaryPath from '@mediapipe/tasks-vision/vision_wasm_internal.wasm?url';
// The "full" model. Google also offers "lite" (faster, less exact) and "heavy" (slower, more exact).
// To change it: put the new file in src/assets/pose/ and change this import.
import modelPath from '../assets/pose/pose_landmarker_full.task?url';
import type { LivePose } from '../types';
import { poseFromLandmarks } from './poseFromLandmarks';

// Loading MediaPipe and the model takes about a second and downloads over 20 MB from this website.
// So it happens once, on the first start, and every later start uses the same loaded model.
let loadingLandmarker: Promise<PoseLandmarker> | null = null;

function loadLandmarker(): Promise<PoseLandmarker> {
  loadingLandmarker ??= PoseLandmarker.createFromOptions(
    { wasmLoaderPath, wasmBinaryPath },
    { baseOptions: { modelAssetPath: modelPath, delegate: 'GPU' }, runningMode: 'VIDEO' },
  ).catch(error => {
    // Forget the failed attempt, so the next start tries again.
    loadingLandmarker = null;
    throw error;
  });
  return loadingLandmarker;
}

/**
 * Starts to track the person in a camera stream. Returns the function that stops the tracking.
 * Run one tracking at a time: all of them share one model, and it follows one person.
 *
 * `onPose` gets a pose for each new camera picture, or null when no person is in view.
 * `onError` is called once if the tracking cannot start, for example when the model file does not load.
 *
 * This does not stop the camera. Whoever opened the stream must stop it.
 */
export function startPoseTracking(stream: MediaStream, onPose: (pose: LivePose | null) => void, onError: () => void): () => void {
  let stopped = false;
  let landmarker: PoseLandmarker | null = null;
  let frameRequest = 0;
  let lastVideoTime = -1;

  // MediaPipe reads pictures from a <video> element. This one is never added to the page.
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;

  /** Runs once per screen refresh while the tracking is on. */
  const trackFrame = () => {
    if (stopped || !landmarker) return;
    frameRequest = requestAnimationFrame(trackFrame);
    // The screen refreshes more often than the camera delivers pictures. Only look at new pictures.
    if (video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;

    // This call blocks the page for a few milliseconds while the model runs.
    const result = landmarker.detectForVideo(video, performance.now());
    // The model looks for one person. Without a person the list is empty.
    const person = result.worldLandmarks[0];
    onPose(person ? poseFromLandmarks(person) : null);
  };

  const start = async () => {
    const loaded = await loadLandmarker();
    // The user may have stopped Live movement while the model was loading.
    if (stopped) return;
    landmarker = loaded;
    await video.play();
    frameRequest = requestAnimationFrame(trackFrame);
  };

  start().catch(error => {
    // Stopping while the video starts makes play() fail. That is not an error.
    if (stopped) return;
    console.error('Pose tracking could not start', error);
    onError();
  });

  return () => {
    stopped = true;
    cancelAnimationFrame(frameRequest);
    video.srcObject = null;
  };
}
