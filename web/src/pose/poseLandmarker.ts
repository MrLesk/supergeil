// Loads MediaPipe Pose Landmarker (a body tracking model from Google). It finds 33 body points in a picture.
// The model runs inside the browser: the model file and the MediaPipe code are served by this website,
// and no picture leaves the computer.
//
// Two features use it: Live movement (webcamPoseTracker.ts) and the guided body photo (bodyCapture/bodyTracker.ts).
//
// MediaPipe guide for the web: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js

import { FaceLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
// MediaPipe's engine is a WebAssembly program: a loader script and a binary file. "?url" makes Vite give us the
// address of each file, so they always match the installed version of the package.
import wasmLoaderPath from '@mediapipe/tasks-vision/vision_wasm_internal.js?url';
import wasmBinaryPath from '@mediapipe/tasks-vision/vision_wasm_internal.wasm?url';
import faceModelPath from '../assets/face/face_landmarker.task?url';
// The "full" model. Google also offers "lite" (faster, less exact) and "heavy" (slower, more exact).
// To change it: put the new file in src/assets/pose/ and change this import.
import modelPath from '../assets/pose/pose_landmarker_full.task?url';

// Loading MediaPipe and the model takes about a second and downloads over 20 MB from this website.
// So it happens once, on the first call, and every later call gets the same loaded model.
let loadingLandmarker: Promise<PoseLandmarker> | null = null;
let loadingFaceLandmarker: Promise<FaceLandmarker> | null = null;

/**
 * Gives the loaded model. Everyone gets the same one, and it follows one person.
 *
 * Live movement and the body photo guide may run at the same time. That works, because both look at the same
 * person in front of the same camera. Do not use this model for two different people at once.
 */
export function loadPoseLandmarker(): Promise<PoseLandmarker> {
  loadingLandmarker ??= PoseLandmarker.createFromOptions(
    { wasmLoaderPath, wasmBinaryPath },
    { baseOptions: { modelAssetPath: modelPath, delegate: 'GPU' }, runningMode: 'VIDEO' },
  ).catch(error => {
    // Forget the failed attempt, so the next call tries again.
    loadingLandmarker = null;
    throw error;
  });
  return loadingLandmarker;
}

/**
 * Dedicated FaceLandmarker instance for Live movement head tracking (separate from GuidedFaceCapture so timestamps
 * never collide if both are used in the same session). Gives exact 3D head pitch (nod), yaw (turn), and roll (tilt).
 */
export function loadHeadFaceLandmarker(): Promise<FaceLandmarker> {
  loadingFaceLandmarker ??= FaceLandmarker.createFromOptions(
    { wasmLoaderPath, wasmBinaryPath },
    {
      baseOptions: { modelAssetPath: faceModelPath, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.4,
      minFacePresenceConfidence: 0.4,
      minTrackingConfidence: 0.4,
      outputFacialTransformationMatrixes: true,
    },
  ).catch(error => {
    loadingFaceLandmarker = null;
    throw error;
  });
  return loadingFaceLandmarker;
}
