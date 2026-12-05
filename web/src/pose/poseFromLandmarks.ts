// Turns the body points that MediaPipe finds in one webcam picture into the angles that move the avatar.
// This file is plain math: no camera, no MediaPipe calls, no React. webcamPoseTracker.ts feeds it.
//
// The avatar is the user's mirror image. The user's right arm moves the arm on the right side of the screen.
// That arm is the avatar's own left arm, so the user's right arm sets `armL`, and the user's left arm sets `armR`.

import type { Landmark } from '@mediapipe/tasks-vision';
import type { LivePose } from '../types';

// Where the points we use sit in MediaPipe's list of 33 body points. "Left" and "right" are the user's own sides.
// Full list: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#pose_landmarker_model
const POINT = {
  leftEar: 7,
  rightEar: 8,
  leftShoulder: 11,
  rightShoulder: 12,
  leftWrist: 15,
  rightWrist: 16,
  leftHip: 23,
  rightHip: 24,
} as const;

// MediaPipe says how sure it is that the camera sees a point, from 0 to 1. Below this value we do not trust the point.
const MIN_VISIBILITY = 0.5;

// The mannequin's legs do not turn. A larger twist of the upper body would look broken.
const MAX_TWIST = 0.6;

/** A position or a direction in the avatar's space: x to the right of the screen, y up, z toward the viewer. Metres. */
interface Vector {
  x: number;
  y: number;
  z: number;
}

const SCREEN_UP: Vector = { x: 0, y: 1, z: 0 };
const SCREEN_RIGHT: Vector = { x: 1, y: 0, z: 0 };

/**
 * MediaPipe measures from the camera: x to the right of the picture, y down, z away from the camera.
 * The avatar's space has y up and z toward the viewer, so y and z change sign.
 * x changes sign too, because a mirror swaps left and right: the user's right hand must be on the right side of the screen.
 */
function toMirrorSpace(point: Landmark): Vector {
  return { x: -point.x, y: -point.y, z: -point.z };
}

function midpoint(a: Vector, b: Vector): Vector {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 };
}

/** The direction that leads from one position to another. */
function direction(from: Vector, to: Vector): Vector {
  return { x: to.x - from.x, y: to.y - from.y, z: to.z - from.z };
}

/** The angle from one direction to another, as seen on the screen. Positive is counterclockwise. Depth (z) is ignored. */
function screenAngle(from: Vector, to: Vector): number {
  return Math.atan2(from.x * to.y - from.y * to.x, from.x * to.x + from.y * to.y);
}

/**
 * How far one arm is raised to the side. 0: it hangs along the body. PI / 2: it points sideways. PI: it points straight up.
 * The mannequin's arm has no elbow, so the arm is the line from the shoulder to the wrist.
 *
 * `outward` says which way is "away from the body": +1 for the arm on the right side of the screen, -1 for the left side.
 */
function armRaise(shoulder: Landmark, wrist: Landmark, torsoDown: Vector, outward: 1 | -1): number {
  // MediaPipe guesses the points it cannot see, and a guessed arm would wave around. An arm out of view stays down.
  if (shoulder.visibility < MIN_VISIBILITY || wrist.visibility < MIN_VISIBILITY) return 0;

  const arm = direction(toMirrorSpace(shoulder), toMirrorSpace(wrist));
  const angle = outward * screenAngle(torsoDown, arm);

  // A negative angle means the hand crossed to the other side of the shoulder. The mannequin's arm cannot follow there.
  // Hand above the shoulder: the arm went past "straight up", so it stays straight up.
  if (angle < -Math.PI / 2) return Math.PI;
  // Hand below the shoulder: the arm is in front of the body, so it hangs down.
  return Math.max(0, angle);
}

/**
 * The avatar pose for the body points of one person, or null when the camera does not see both shoulders.
 * Pass MediaPipe's "world" landmarks: they are in metres, so the result does not depend on the shape of the picture.
 */
export function poseFromLandmarks(landmarks: Landmark[]): LivePose | null {
  const userLeftShoulder = landmarks[POINT.leftShoulder];
  const userRightShoulder = landmarks[POINT.rightShoulder];
  if (userLeftShoulder.visibility < MIN_VISIBILITY || userRightShoulder.visibility < MIN_VISIBILITY) return null;

  // In the mirror, the user's left side is on the left side of the screen.
  const shoulderOnScreenLeft = toMirrorSpace(userLeftShoulder);
  const shoulderOnScreenRight = toMirrorSpace(userRightShoulder);
  const shoulderLine = direction(shoulderOnScreenLeft, shoulderOnScreenRight);
  // The ears are the two face points that are farthest apart. That makes the head tilt steadier than with the eyes.
  const earLine = direction(toMirrorSpace(landmarks[POINT.leftEar]), toMirrorSpace(landmarks[POINT.rightEar]));

  const hipCentre = midpoint(toMirrorSpace(landmarks[POINT.leftHip]), toMirrorSpace(landmarks[POINT.rightHip]));
  const shoulderCentre = midpoint(shoulderOnScreenLeft, shoulderOnScreenRight);
  const spine = direction(hipCentre, shoulderCentre);
  const torsoDown = direction(shoulderCentre, hipCentre);

  const lean = screenAngle(SCREEN_UP, spine);
  // Seen from above: how far the shoulder line has turned away from "straight across the screen".
  const twist = Math.atan2(-shoulderLine.z, shoulderLine.x);

  return {
    lean,
    twist: Math.max(-MAX_TWIST, Math.min(MAX_TWIST, twist)),
    armL: armRaise(userRightShoulder, landmarks[POINT.rightWrist], torsoDown, 1),
    armR: armRaise(userLeftShoulder, landmarks[POINT.leftWrist], torsoDown, -1),
    // The head sits on the upper body, which already leans. Only the extra tilt belongs to the head.
    head: screenAngle(SCREEN_RIGHT, earLine) - lean,
  };
}
