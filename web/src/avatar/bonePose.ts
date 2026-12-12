import { Euler, MathUtils, Quaternion, type Bone, type Object3D } from 'three';

export interface Armature {
  armatureRoot: Object3D;
  bones: Record<string, Bone>;
  restWorldQuats: Record<string, Quaternion>;
}

const TMP_PARENT_QUAT = new Quaternion();

/** Accumulate a node's orientation in armature space, independent of turntable rotation and non-uniform girth scale. */
function getArmatureQuaternion(node: Object3D, armatureRoot: Object3D, out: Quaternion): Quaternion {
  out.identity();
  let cur: Object3D | null = node;
  while (cur && cur !== armatureRoot) {
    out.premultiply(cur.quaternion);
    cur = cur.parent;
  }
  return out;
}

/**
 * Set a bone's local quaternion so its armature-space orientation equals `qDeltaArmature * restWorldQuats[boneKey]`.
 * Works reliably regardless of parent rotations or Blender bone roll.
 */
export function setBoneArmatureDelta(
  rig: Armature,
  boneKey: string,
  qDeltaArmature: Quaternion,
) {
  const bone = rig.bones[boneKey];
  const restWorldQ = rig.restWorldQuats[boneKey];
  if (!bone || !restWorldQ || !bone.parent) return;
  getArmatureQuaternion(bone.parent, rig.armatureRoot, TMP_PARENT_QUAT);
  bone.quaternion.copy(TMP_PARENT_QUAT).invert().multiply(qDeltaArmature).multiply(restWorldQ);
}

/** Start from the imported stance. Uneven feet make floor alignment roll the whole figure. */
export function applyStandingPose(rig: Armature) {
  const { degToRad } = MathUtils;
  const setDelta = (bone: string, x: number, y: number, z: number) => {
    const angles = new Euler(degToRad(x), degToRad(y), degToRad(z));
    setBoneArmatureDelta(rig, bone, new Quaternion().setFromEuler(angles));
  };

  // Give sleeves room at the elbows and relax both wrists toward the thighs.
  setDelta('UpperArmR', 2, 0, -3);
  setDelta('LowerArmR', -16, 8, 6);
  setDelta('HandR', -7, 26, 12);
  setDelta('UpperArmL', 2, 0, 3);
  setDelta('LowerArmL', -16, -8, -6);
  setDelta('HandL', -7, -26, -12);
}
