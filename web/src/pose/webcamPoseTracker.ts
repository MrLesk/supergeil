// Live movement: finds the user's body in the webcam picture and reports the pose for the avatar.
//
// MediaPipe Pose Landmarker (a body tracking model from Google) does the finding. poseLandmarker.ts loads it.
// poseFromLandmarks.ts turns the body points into the avatar's angles.

import { forEachCameraPicture } from '../cameraPictures';
import type { LivePose } from '../types';
import { poseFromLandmarks } from './poseFromLandmarks';
import { loadPoseLandmarker } from './poseLandmarker';

/**
 * Starts to track the person in a camera stream. Returns the function that stops the tracking.
 * Run one of these at a time: the model follows one person.
 *
 * `onPose` gets a pose for each new camera picture, or null when no person is in view.
 * `onError` is called once if the tracking cannot start, for example when the model file does not load.
 *
 * This does not stop the camera. Whoever opened the stream must stop it.
 */
export function startPoseTracking(stream: MediaStream, onPose: (pose: LivePose | null) => void, onError: () => void): () => void {
  let stopped = false;
  let stopPictures = () => {};

  // MediaPipe reads pictures from a <video> element. This one is never added to the page.
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;

  const start = async () => {
    const landmarker = await loadPoseLandmarker();
    // The user may have stopped Live movement while the model was loading.
    if (stopped) return;
    await video.play();
    if (stopped) return;

    stopPictures = forEachCameraPicture(video, () => {
      // This call blocks the page for a few milliseconds while the model runs.
      const result = landmarker.detectForVideo(video, performance.now());
      // The model looks for one person. Without a person the list is empty.
      const person = result.worldLandmarks[0];
      onPose(person ? poseFromLandmarks(person) : null);
    });
  };

  start().catch(error => {
    // Stopping while the video starts makes play() fail. That is not an error.
    if (stopped) return;
    console.error('Pose tracking could not start', error);
    onError();
  });

  return () => {
    stopped = true;
    stopPictures();
    video.srcObject = null;
  };
}
