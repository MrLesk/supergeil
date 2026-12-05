// Turns the body points that MediaPipe finds in one webcam picture into the pose that moves the avatar.
// This file is plain math: no camera, no MediaPipe calls, no React. webcamPoseTracker.ts feeds it.
//
// The avatar is the user's mirror image. The user's right arm moves the arm on the right side of the screen.
// That arm is the avatar's own left arm, so the user's right arm sets `leftArm`. The same goes for the legs.

import type { Landmark } from '@mediapipe/tasks-vision';
import type { Direction, LimbPose, LivePose } from '../types';

// Where the points we use sit in MediaPipe's list of 33 body points. "Left" and "right" are the user's own sides.
// Full list: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#pose_landmarker_model
const POINT = {
  leftEar: 7,
  rightEar: 8,
  leftShoulder: 11,
  rightShoulder: 12,
  leftElbow: 13,
  rightElbow: 14,
  leftWrist: 15,
  rightWrist: 16,
  leftHip: 23,
  rightHip: 24,
  leftKnee: 25,
  rightKnee: 26,
  leftAnkle: 27,
  rightAnkle: 28,
} as const;

// MediaPipe says how sure it is that the camera sees a point, from 0 to 1. Below this value we do not trust the point.
const MIN_VISIBILITY = 0.5;

// The mannequin's hips do not turn. A larger twist of the upper body would look broken.
const MAX_TWIST = 0.6;

/** A position or a direction in the avatar's space: x to the right of the screen, y up, z toward the viewer. Metres. */
interface Vector {
  x: number;
  y: number;
  z: number;
}

const SCREEN_UP: Vector = { x: 0, y: 1, z: 0 };
const SCREEN_RIGHT: Vector = { x: 1, y: 0, z: 0 };

function isVisible(point: Landmark): boolean {
  return point.visibility >= MIN_VISIBILITY;
}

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

/** The line that leads from one position to another. */
function lineBetween(from: Vector, to: Vector): Vector {
  return { x: to.x - from.x, y: to.y - from.y, z: to.z - from.z };
}

/** The angle from one line to another, as seen on the screen. Positive is counterclockwise. Depth (z) is ignored. */
function screenAngle(from: Vector, to: Vector): number {
  return Math.atan2(from.x * to.y - from.y * to.x, from.x * to.x + from.y * to.y);
}

/** The direction in which the body part between two points is pointing. Null when both points are in the same place. */
function directionBetween(from: Landmark, to: Landmark): Direction | null {
  const line = lineBetween(toMirrorSpace(from), toMirrorSpace(to));
  const length = Math.hypot(line.x, line.y, line.z);
  if (length === 0) return null;
  return { x: line.x / length, y: line.y / length, z: line.z / length };
}

/**
 * Where the two parts of one arm or leg point. `top`, `middle` and `end` are the three joints of the limb:
 * shoulder, elbow and wrist, or hip, knee and ankle. Returns null when the camera does not see the upper part.
 */
function limbPose(top: Landmark, middle: Landmark, end: Landmark): LimbPose | null {
  // MediaPipe guesses the points it cannot see, and a guessed limb would wave around. So a limb out of view rests.
  if (!isVisible(top) || !isVisible(middle)) return null;
  const upper = directionBetween(top, middle);
  if (!upper) return null;
  // When only the lower part is out of view, the limb stays straight.
  const lower = isVisible(end) ? directionBetween(middle, end) : null;
  return { upper, lower: lower ?? upper };
}

/**
 * The avatar pose for the body points of one person, or null when the camera does not see both shoulders.
 * Pass MediaPipe's "world" landmarks: they are in metres, so the result does not depend on the shape of the picture.
 */
export function poseFromLandmarks(landmarks: Landmark[]): LivePose | null {
  /** The body point with this name. "Left" and "right" are the user's own sides. */
  const user = (name: keyof typeof POINT) => landmarks[POINT[name]];
  if (!isVisible(user('leftShoulder')) || !isVisible(user('rightShoulder'))) return null;

  // In the mirror, the user's left side is on the left side of the screen.
  const shoulderOnScreenLeft = toMirrorSpace(user('leftShoulder'));
  const shoulderOnScreenRight = toMirrorSpace(user('rightShoulder'));
  const shoulderLine = lineBetween(shoulderOnScreenLeft, shoulderOnScreenRight);
  // The ears are the two face points that are farthest apart. That makes the head tilt steadier than with the eyes.
  const earLine = lineBetween(toMirrorSpace(user('leftEar')), toMirrorSpace(user('rightEar')));

  const hipCentre = midpoint(toMirrorSpace(user('leftHip')), toMirrorSpace(user('rightHip')));
  const shoulderCentre = midpoint(shoulderOnScreenLeft, shoulderOnScreenRight);
  const spine = lineBetween(hipCentre, shoulderCentre);

  const lean = screenAngle(SCREEN_UP, spine);
  // Seen from above: how far the shoulder line has turned away from "straight across the screen".
  const twist = Math.atan2(-shoulderLine.z, shoulderLine.x);

  return {
    lean,
    twist: Math.max(-MAX_TWIST, Math.min(MAX_TWIST, twist)),
    // The head sits on the upper body, which already leans. Only the extra tilt belongs to the head.
    head: screenAngle(SCREEN_RIGHT, earLine) - lean,
    // The mirror swaps the sides: the user's right arm and leg are the avatar's left arm and leg.
    leftArm: limbPose(user('rightShoulder'), user('rightElbow'), user('rightWrist')),
    rightArm: limbPose(user('leftShoulder'), user('leftElbow'), user('leftWrist')),
    leftLeg: limbPose(user('rightHip'), user('rightKnee'), user('rightAnkle')),
    rightLeg: limbPose(user('leftHip'), user('leftKnee'), user('leftAnkle')),
  };
}
