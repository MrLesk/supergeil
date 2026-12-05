// Clothes that hang from the hips: a skirt, and a coat with the part of it that hangs below the hips.
//
// A stiff shape cannot follow two legs: a raised leg would come through it. So this cloth bends.
// After every change of the pose, each point of the cloth is turned around a joint of the figure:
//   - a point above the hips turns with the upper body,
//   - a point below the hips turns with the thigh on its side,
//   - a point near the hips turns part of the way with each of them,
//   - a point near the middle line between the legs goes to a place between the left side and the right side.
// The last two rules keep the cloth in one piece.
//
// A point that turns only part of the way can end up inside a thigh. So one more rule comes last: a point near a
// thigh keeps the distance from it that it has while the figure stands straight.
//
// Every bend starts from the rest positions of the points, so small errors never add up.

import {
  MathUtils, Matrix4, Mesh, Quaternion, Vector3,
  type BufferAttribute, type BufferGeometry, type InterleavedBufferAttribute, type Material, type Object3D,
} from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

/** A piece of clothing that bends with the upper body and the thighs. Make it with createHangingCloth. */
export interface HangingCloth {
  /** Shows the cloth. Its shape holds the points as they are bent now. */
  mesh: Mesh;
  /** Where the points of the cloth are while the figure stands straight. Never change them. */
  restPositions: BufferAttribute | InterleavedBufferAttribute;
}

/**
 * The parts of the figure that a hanging cloth follows.
 * `upperBody` and both thighs must hang directly on `body`. Then the `position` of each one is the joint that it
 * turns around, in the space of `body`.
 */
export interface ClothWearer {
  body: Object3D;
  /** Turns at the middle of the hips. */
  upperBody: Object3D;
  /** Turns at the left hip joint. The figure's left side is at +x. */
  leftThigh: Object3D;
  /** Turns at the right hip joint. */
  rightThigh: Object3D;
  /** From the hip joint to the knee, in metres. */
  thighLength: number;
}

// Near the hips, the cloth changes from following the upper body to following the thighs.
// Both heights are in metres and are measured from the hip joints.
/** Above this height, a point only follows the upper body. */
const UPPER_BODY_ONLY_ABOVE = 0.04;
/** Below this height, a point only follows the thighs. */
const THIGHS_ONLY_BELOW = -0.14;

/**
 * Left of the middle line, the cloth follows the left thigh. Right of it, the right thigh. In a strip around the
 * middle line it lies between both: there the cloth is stretched from one leg to the other.
 * This is half of the width of that strip, in metres.
 * Keep it narrow. A point that only goes half of the way with a raised thigh ends up inside that thigh.
 */
const MIDDLE_STRIP_HALF_WIDTH = 0.03;

/**
 * A thigh only pushes the cloth away within this distance from its middle line, in metres. Cloth that is farther
 * away does not notice the thigh. The middle line of a thigh goes from the hip joint to the knee.
 * The value must be larger than half of the thickest thigh with trousers on: about 0.14 for the heaviest body shape.
 */
const THIGH_REACH = 0.15;

/** A thigh hangs in this direction while the figure stands straight. */
const DOWN = new Vector3(0, -1, 0);

/**
 * Make a cloth from a 3D shape. The shape must fit a figure that stands straight.
 * This function uses up `shape`: do not use it afterwards.
 * Add `mesh` to the wearer's `body`, or to a group inside it that never turns. Then call bendHangingCloth.
 */
export function createHangingCloth(shape: BufferGeometry, material: Material): HangingCloth {
  // A shape from three.js can have a seam: a line where two edges meet, with every point stored twice.
  // mergeVertices joins such points into one. Without that, the light on the bent cloth would show a line there.
  // It only joins points when all their data is the same, so the data that differs at a seam goes first.
  // The cloth does not need it: every bend makes new normals, and the fabric has no picture that would use `uv`.
  shape.deleteAttribute('normal');
  shape.deleteAttribute('uv');
  const geometry = mergeVertices(shape);
  shape.dispose();
  geometry.computeVertexNormals();

  const mesh = new Mesh(geometry, material);
  // three.js does not draw a mesh when its shape is outside the picture. It tests the shape as it was at the start.
  // A bend moves the points away from there, so the test is turned off.
  mesh.frustumCulled = false;
  return { mesh, restPositions: geometry.getAttribute('position').clone() };
}

// These objects are used again for every point of every cloth. Making new ones for thousands of points on each
// screen refresh would be slow.
const restPoint = new Vector3();
const point = new Vector3();
const onLeftSide = new Vector3();
const onRightSide = new Vector3();
const pivot = new Vector3();
const turn = new Quaternion();
const thighDirection = new Vector3();
const nearest = new Vector3();
const clothToBody = new Matrix4();
const bodyToCloth = new Matrix4();

/**
 * Where one side of the figure carries a point of the cloth. `rest` is the point while the figure stands straight,
 * and `thigh` is the thigh of that side.
 * `upperBodyShare` is 0 when the point only follows the thigh, and 1 when it only follows the upper body.
 * The answer goes into `result`.
 */
function carryPoint(rest: Vector3, thigh: Object3D, upperBody: Object3D, upperBodyShare: number, result: Vector3) {
  // The point turns around a joint. Near the hips, the joint and the turn are a mix of the thigh's and the upper
  // body's. A point that turns keeps its distance from the joint, so the cloth does not sink into the body.
  pivot.lerpVectors(thigh.position, upperBody.position, upperBodyShare);
  turn.slerpQuaternions(thigh.quaternion, upperBody.quaternion, upperBodyShare);
  result.copy(rest).sub(pivot).applyQuaternion(turn).add(pivot);
}

/**
 * The point on the middle line of a thigh that is nearest to `place`. The line starts at `hipJoint`, goes in
 * `direction` and is `length` long. The answer goes into `result`.
 */
function nearestOnThigh(place: Vector3, hipJoint: Vector3, direction: Vector3, length: number, result: Vector3) {
  // How far along the line the nearest point is. `result` holds a helper value here, and the answer one line later.
  const along = MathUtils.clamp(result.subVectors(place, hipJoint).dot(direction), 0, length);
  result.copy(hipJoint).addScaledVector(direction, along);
}

/**
 * Move a point away from a thigh when the bend has brought it too near. `moved` is the point after the bend, and
 * `rest` is the same point while the figure stands straight.
 * The point must stay at least as far from the middle line of the thigh as it is at rest.
 * So a leg that is inside the cloth at rest stays inside it in every pose.
 */
function keepOutsideThigh(moved: Vector3, rest: Vector3, thigh: Object3D, thighLength: number) {
  nearestOnThigh(rest, thigh.position, DOWN, thighLength, nearest);
  const room = Math.min(rest.distanceTo(nearest), THIGH_REACH);

  thighDirection.copy(DOWN).applyQuaternion(thigh.quaternion);
  nearestOnThigh(moved, thigh.position, thighDirection, thighLength, nearest);
  const distance = moved.distanceTo(nearest);
  // A point exactly on the middle line has no direction to move away in. It stays where it is.
  if (distance < room && distance > 0) moved.sub(nearest).multiplyScalar(room / distance).add(nearest);
}

/** Bend the cloth to the pose that its wearer has now. Call it after every change of the pose or of the body shape. */
export function bendHangingCloth(cloth: HangingCloth, wearer: ClothWearer) {
  const { body, upperBody, leftThigh, rightThigh, thighLength } = wearer;
  const { mesh, restPositions } = cloth;
  const positions = mesh.geometry.getAttribute('position');

  // The joints are known in the space of `body`. So each point goes from the cloth's own space into that space,
  // turns there, and goes back.
  mesh.updateWorldMatrix(true, false);
  bodyToCloth.copy(mesh.matrixWorld).invert().multiply(body.matrixWorld);
  clothToBody.copy(bodyToCloth).invert();
  const hipHeight = upperBody.position.y;

  for (let index = 0; index < restPositions.count; index += 1) {
    restPoint.fromBufferAttribute(restPositions, index).applyMatrix4(clothToBody);

    // 0: the point follows only the thighs. 1: it follows only the upper body.
    const upperBodyShare = MathUtils.smoothstep(restPoint.y - hipHeight, THIGHS_ONLY_BELOW, UPPER_BODY_ONLY_ABOVE);
    // 0: the point belongs only to the right side of the figure. 1: only to the left side.
    const leftShare = MathUtils.smoothstep(restPoint.x, -MIDDLE_STRIP_HALF_WIDTH, MIDDLE_STRIP_HALF_WIDTH);

    carryPoint(restPoint, leftThigh, upperBody, upperBodyShare, onLeftSide);
    carryPoint(restPoint, rightThigh, upperBody, upperBodyShare, onRightSide);
    point.lerpVectors(onRightSide, onLeftSide, leftShare);
    keepOutsideThigh(point, restPoint, leftThigh, thighLength);
    keepOutsideThigh(point, restPoint, rightThigh, thighLength);

    point.applyMatrix4(bodyToCloth);
    positions.setXYZ(index, point.x, point.y, point.z);
  }
  positions.needsUpdate = true;
  mesh.geometry.computeVertexNormals();
}
