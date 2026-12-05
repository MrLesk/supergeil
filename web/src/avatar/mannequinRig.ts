// Full-body 3D mirror avatar drawn with three.js:
// - Loads sculpted, rigged Male & Female realistic 3D mannequins (/mannequins/{male,female}_realistic.glb)
//   with baked anatomical cavity shading, brushed-silver circular pedestal base, and a natural contrapposto stance.
// - Automatically tints the body to match the user's neck skin colour and welds their 4K PBR v9 3D head (.glb) seamlessly.
// - Loads 4K PBR 3D garments (.glb), handles multi-layer tucking (tops over bottoms, coats over tops, sleeveless tanks),
//   and binds clothes to the skeleton so both Contrapposto and Live webcam pose tracking deform clothes smoothly.

import {
  ACESFilmicToneMapping, Bone, Box3, BufferAttribute, BufferGeometry, CanvasTexture, Color, CylinderGeometry,
  DirectionalLight, DoubleSide, Euler, Float32BufferAttribute, Group, HemisphereLight, Matrix4, Mesh,
  MeshBasicMaterial, MeshPhysicalMaterial, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry,
  PMREMGenerator, Quaternion, RepeatWrapping, Scene, Skeleton, SkinnedMesh, SRGBColorSpace, Texture,
  Uint16BufferAttribute, Uint32BufferAttribute, Vector2, Vector3, WebGLRenderer,
} from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { LoadedAvatarHead } from '../services/avatar';
import type { BodyProfile, Gender } from '../services/bodyProfile';
import type { Category, Garment, LivePose } from '../types';
import { easePose, keepArmOutsideTorso, toRigPose, type LimbName, type TorsoTube } from './limbPose';
import { MANNEQUIN_NECK_META, type NeckSocketMeta } from './mannequinNeckMeta';
import { levelOnPedestal, measureSoles, type SoleLine } from './standingFeet';

const FIGURE_TOTAL_HEIGHT = 1.84;
const PEDESTAL_HEIGHT = 0.026;
const TARGET_HEAD_HEIGHT = 0.288;
const TARGET_CROWN_Y = 1.816;
const DEFAULT_SKIN_COLOR = '#E2D8CE';
const FALLBACK_FABRIC_COLOR = '#9C958B';
const FADE_MS = 400;

const TORSO_HALF_WIDTH = 0.185;
const TORSO_HALF_DEPTH = 0.126;
const ARM_CLEARANCE = 0.055;
const UPPER_ARM_LENGTH = 0.28;
const FOREARM_LENGTH = 0.27;

interface SpatialSkinDonor {
  bucketMinY: number;
  bucketStepY: number;
  buckets: number[][];
  positions: Float32Array;
  normals: Float32Array;
  skinIndices: Float32Array;
  skinWeights: Float32Array;
}

// Triangle occlusion bits on MannequinBody:
// bit 1 = torso core (covered by any top, sleeveless tank, or outerwear)
// bit 2 = arms & outer shoulders (covered by long/short-sleeve tops & outerwear, kept visible for sleeveless tanks!)
// bit 4 = legs (covered by full-length 3D trousers/jeans)
interface GenderMannequin {
  gender: Gender;
  rootGroup: Group;
  armatureRoot: Object3D;
  bodyMesh: SkinnedMesh;
  defaultHeadMesh: SkinnedMesh | null;
  skeleton: Skeleton;
  bones: Record<string, Bone>;
  restQuats: Record<string, Quaternion>;
  restWorldQuats: Record<string, Quaternion>;
  contrappostoQuats: Record<string, Quaternion>;
  standingSoles: SoleLine;
  restWorldDirs: Record<string, Vector3>;
  restMinFootY: number;
  upperArmLength: number;
  forearmLength: number;
  shoulderPos: Record<'leftArm' | 'rightArm', Vector3>;
  headRestPos: Vector3;
  headRestWorldInv: Matrix4;
  origBodyIndices: Uint32Array;
  triFlags: Uint8Array;
  currentBodyMask: number;
  skinDonor: SpatialSkinDonor;
  shellGeometries: Record<string, BufferGeometry>;
}

interface GarmentMeshRecord {
  mesh: SkinnedMesh;
  pristinePos: Float32Array;
}

interface WornGarment {
  id: string;
  garment: Garment;
  has3dGlb: boolean;
  materials: MeshStandardMaterial[];
  records: GarmentMeshRecord[];
  loadToken: number;
  tuckState: string;
}

interface Fade {
  materials: MeshStandardMaterial[];
  out: boolean;
  startedAt: number;
  onDone?: () => void;
}

export interface MannequinRig {
  setRotation(degrees: number): void;
  setZoom(zoom: number): void;
  setInsets(top: number, bottom: number): void;
  setPose(pose: LivePose | null): void;
  setGarments(garments: Garment[]): void;
  setHead(avatarHead: LoadedAvatarHead | null): void;
  setBodyProfile(profile: BodyProfile | null): void;
  /** Capture the dressed figure, including the current angle and pose, as a JPEG. */
  captureOutfit(signal: AbortSignal): Promise<Blob | null>;
  dispose(): void;
}

function createFloorShadowTexture(): CanvasTexture {
  const SIZE = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const context = canvas.getContext('2d')!;
  const gradient = context.createRadialGradient(SIZE / 2, SIZE / 2, 0, SIZE / 2, SIZE / 2, SIZE / 2);
  gradient.addColorStop(0, 'rgba(0,0,0,0.58)');
  gradient.addColorStop(0.50, 'rgba(0,0,0,0.24)');
  gradient.addColorStop(1, 'rgba(0,0,0,0)');
  context.fillStyle = gradient;
  context.fillRect(0, 0, SIZE, SIZE);
  return new CanvasTexture(canvas);
}

/** Brushed radial aluminum texture for the circular store-mannequin pedestal base. */
function createBrushedMetalTexture(): CanvasTexture {
  const SIZE = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(SIZE, SIZE);
  const half = SIZE / 2;
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const dx = x - half;
      const dy = y - half;
      const r = Math.hypot(dx, dy);
      const ang = Math.atan2(dy, dx);
      // Concentric lathe brush lines + subtle anisotropic sheen
      const ring = Math.sin(r * 1.9) * 5 + Math.cos(r * 4.3 + ang * 2) * 3;
      const footAO = r < half * 0.62 ? 0.90 + 0.10 * (r / (half * 0.62)) : 1.0;
      const v = Math.max(175, Math.min(242, Math.round((216 + ring) * footAO)));
      const idx = (y * SIZE + x) * 4;
      img.data[idx] = v;
      img.data[idx + 1] = Math.min(245, v + 2);
      img.data[idx + 2] = Math.min(250, v + 5);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new CanvasTexture(canvas);
  tex.colorSpace = SRGBColorSpace;
  return tex;
}

function createWovenNormalTexture(): CanvasTexture {
  const SIZE = 64;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(SIZE, SIZE);
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const warp = Math.sin(((x + (y % 4)) / 4) * Math.PI * 2);
      const weft = Math.cos(((y + (x % 4)) / 4) * Math.PI * 2);
      const idx = (y * SIZE + x) * 4;
      img.data[idx] = Math.round(128 + warp * 18);
      img.data[idx + 1] = Math.round(128 + weft * 18);
      img.data[idx + 2] = 248;
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new CanvasTexture(canvas);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.repeat.set(28, 28);
  return tex;
}

function normalizeVertexColorsToRgb(geom: BufferGeometry) {
  const col = geom.getAttribute('color');
  if (!col) return;
  if (col.itemSize === 3) return;
  const rgb = new Float32Array(col.count * 3);
  for (let i = 0; i < col.count; i += 1) {
    rgb[i * 3] = col.getX(i);
    rgb[i * 3 + 1] = col.getY(i);
    rgb[i * 3 + 2] = col.getZ(i);
  }
  geom.setAttribute('color', new Float32BufferAttribute(rgb, 3));
}

function ensureCylindricalUvs(geom: BufferGeometry) {
  if (geom.getAttribute('uv')) return;
  const pos = geom.getAttribute('position');
  const uvs = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i += 1) {
    uvs[i * 2] = Math.atan2(pos.getX(i), pos.getZ(i)) / (Math.PI * 2) + 0.5;
    uvs[i * 2 + 1] = pos.getY(i) * 0.8;
  }
  geom.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
}

function resolveGarmentGlbUrl(meshUrl: string, gender: Gender): string {
  if (meshUrl.includes('{gender}')) {
    return meshUrl.replace('{gender}', gender);
  }
  return meshUrl.includes('?') ? `${meshUrl}&gender=${gender}` : `${meshUrl}?gender=${gender}`;
}

function lookupNeckRadius(meta: NeckSocketMeta, yGl: number, angle: number): number {
  const hs = meta.profileHeights;
  const rs = meta.profileRadii;
  const nAng = rs[0].length;
  const u = ((angle + Math.PI) / (2 * Math.PI)) * nAng - 0.5;
  const uFloor = Math.floor(u);
  const i0 = ((uFloor % nAng) + nAng) % nAng;
  const i1 = (i0 + 1) % nAng;
  const fa = u - uFloor;

  const sampleRow = (row: number[]) => row[i0] * (1 - fa) + row[i1] * fa;
  if (yGl <= hs[0]) return sampleRow(rs[0]);
  if (yGl >= hs[hs.length - 1]) return sampleRow(rs[rs.length - 1]);
  for (let k = 0; k < hs.length - 1; k += 1) {
    if (yGl >= hs[k] && yGl <= hs[k + 1]) {
      const ty = (yGl - hs[k]) / Math.max(hs[k + 1] - hs[k], 1e-5);
      return sampleRow(rs[k]) * (1 - ty) + sampleRow(rs[k + 1]) * ty;
    }
  }
  return 0.052;
}

function sampleFaceSkinColorFromHead(templateRoot: Object3D): string | null {
  templateRoot.updateMatrixWorld(true);
  const box = new Box3().setFromObject(templateRoot);
  const minY = box.min.y;
  const spanY = Math.max(box.max.y - minY, 0.05);
  const maxZ = box.max.z;
  const unit = spanY / TARGET_HEAD_HEIGHT;

  let foundMesh: Mesh | null = null;
  templateRoot.traverse(node => {
    if (!foundMesh && (node as Mesh).isMesh && ((node as Mesh).material as MeshStandardMaterial | undefined)?.map?.image) {
      foundMesh = node as Mesh;
    }
  });
  if (!foundMesh) return null;

  const mesh = foundMesh as Mesh;
  const map = (mesh.material as MeshStandardMaterial).map!;
  const imgSrc = map.image as CanvasImageSource | undefined;
  if (!imgSrc) return null;

  const S = 256;
  const canvas = document.createElement('canvas');
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  try {
    ctx.drawImage(imgSrc, 0, 0, S, S);
  } catch {
    return null;
  }
  const data = ctx.getImageData(0, 0, S, S).data;
  const pos = mesh.geometry.getAttribute('position');
  const uv = mesh.geometry.getAttribute('uv');
  if (!pos || !uv) return null;

  const samples: Array<{ luma: number; r: number; g: number; b: number }> = [];
  const vTmp = new Vector3();
  for (let i = 0; i < pos.count; i += 1) {
    vTmp.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
    const yRel = (vTmp.y - minY) / spanY;
    const ax = Math.abs(vTmp.x) / unit;
    const zFront = (maxZ - vTmp.z) / unit;

    const inCheeks = yRel > 0.36 && yRel < 0.52 && ax > 0.022 && ax < 0.056 && zFront < 0.055;
    const inForehead = yRel > 0.64 && yRel < 0.76 && ax < 0.042 && zFront < 0.048;
    if (!inCheeks && !inForehead) continue;

    const u = Math.max(0, Math.min(1, uv.getX(i)));
    const v = Math.max(0, Math.min(1, uv.getY(i)));
    const px = Math.round(u * (S - 1));
    const py = map.flipY ? Math.round((1 - v) * (S - 1)) : Math.round(v * (S - 1));
    const idx = (py * S + px) * 4;
    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    if (luma > 45 && luma < 248) {
      samples.push({ luma, r, g, b });
    }
  }

  if (samples.length < 12) return null;
  samples.sort((a, b) => a.luma - b.luma);
  // Average the 54th..64th percentile of cheek/forehead skin so the body matches the lit face brightness
  // without bleaching out warm undertones or looking darker than the forehead and cheeks.
  const lo = Math.floor(samples.length * 0.54);
  const hi = Math.max(lo + 1, Math.floor(samples.length * 0.64));
  let sr = 0;
  let sg = 0;
  let sb = 0;
  for (let i = lo; i < hi; i += 1) {
    sr += samples[i].r;
    sg += samples[i].g;
    sb += samples[i].b;
  }
  const n = hi - lo;
  const r = Math.min(244, Math.round((sr / n) * 1.00));
  const g = Math.min(240, Math.round((sg / n) * 1.02));
  const b = Math.min(236, Math.round((sb / n) * 1.04));
  const hex = (v: number) => Math.max(0, v).toString(16).padStart(2, '0');
  return `#${hex(r)}${hex(g)}${hex(b)}`;
}

function applyHeadSkinSSS(mesh: Mesh, bodySkinUniform: { value: Color }, maxAnisotropy: number) {
  const oldMat = mesh.material as MeshStandardMaterial | undefined;
  if (!oldMat || !oldMat.map) return;

  oldMat.map.anisotropy = maxAnisotropy;
  if (oldMat.normalMap) oldMat.normalMap.anisotropy = maxAnisotropy;

  const phys = new MeshPhysicalMaterial({
    map: oldMat.map,
    normalMap: oldMat.normalMap ?? null,
    normalScale: new Vector2(0.72, 0.72),
    roughnessMap: oldMat.roughnessMap ?? null,
    aoMap: oldMat.aoMap ?? null,
    aoMapIntensity: 0.24,
    roughness: 1.0,
    metalness: 0.0,
    sheen: 0.06,
    sheenRoughness: 0.58,
    sheenColor: new Color(0xffdfd4),
    specularIntensity: 0.52,
    ior: 1.40,
  });

  phys.onBeforeCompile = shader => {
    shader.uniforms.uBodySkin = bodySkinUniform;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float aNeckRimDist;\nvarying float vNeckRimDist;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvNeckRimDist = aNeckRimDist;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float vNeckRimDist;\nuniform vec3 uBodySkin;')
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
         float neckBlend = 1.0 - smoothstep(0.001, 0.022, vNeckRimDist);
         diffuseColor.rgb = mix(diffuseColor.rgb, uBodySkin, neckBlend * 0.99);`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
         roughnessFactor = mix(roughnessFactor, 0.64, 1.0 - smoothstep(0.001, 0.022, vNeckRimDist));`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
         float neckNormalFade = 1.0 - smoothstep(0.000, 0.024, vNeckRimDist);
         normal = normalize(mix(normal, nonPerturbedNormal, neckNormalFade));`,
      )
      .replace(
        '#include <opaque_fragment>',
        `vec3 sssTint = vec3(1.0, 0.35, 0.22);
         float dirLuma = dot(reflectedLight.directDiffuse, vec3(0.2126, 0.7152, 0.0722));
         float wrap = clamp(1.0 - dirLuma * 1.4, 0.0, 1.0);
         float sssMask = smoothstep(0.001, 0.022, vNeckRimDist);
         outgoingLight += diffuseColor.rgb * sssTint * (0.024 * wrap * sssMask);
         #include <opaque_fragment>`,
      );
  };
  mesh.material = phys;
}

function stripBottomCapTriangles(geom: BufferGeometry, maxCapY: number) {
  const pos = geom.getAttribute('position');
  if (!pos) return;
  const idxAttr = geom.getIndex();
  const srcIdx = idxAttr
    ? (idxAttr.array as ArrayLike<number>)
    : Uint32Array.from({ length: pos.count }, (_, i) => i);
  const nTris = Math.floor(srcIdx.length / 3);
  const kept: number[] = [];

  for (let t = 0; t < nTris; t += 1) {
    const i0 = srcIdx[t * 3];
    const i1 = srcIdx[t * 3 + 1];
    const i2 = srcIdx[t * 3 + 2];
    const y0 = pos.getY(i0);
    const y1 = pos.getY(i1);
    const y2 = pos.getY(i2);
    if (Math.max(y0, y1, y2) < maxCapY) {
      const ax = pos.getX(i1) - pos.getX(i0);
      const ay = y1 - y0;
      const az = pos.getZ(i1) - pos.getZ(i0);
      const bx = pos.getX(i2) - pos.getX(i0);
      const by = y2 - y0;
      const bz = pos.getZ(i2) - pos.getZ(i0);
      const nx = ay * bz - az * by;
      const ny = az * bx - ax * bz;
      const nz = ax * by - ay * bx;
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-10 && ny / len < -0.65) {
        continue;
      }
    }
    kept.push(i0, i1, i2);
  }
  geom.setIndex(new Uint32BufferAttribute(kept, 1));
}

function buildWeldedHeadForGender(
  templateRoot: Object3D,
  gender: Gender,
  bodySkinUniform: { value: Color },
  maxAnisotropy: number,
  bodyGirth: number,
): Group {
  const meta = MANNEQUIN_NECK_META[gender];
  const group = new Group();

  templateRoot.updateMatrixWorld(true);
  const rawBox = new Box3().setFromObject(templateRoot);
  const rawH = Math.max(rawBox.max.y - rawBox.min.y, 0.05);
  const scale = TARGET_HEAD_HEIGHT / rawH;
  const weldBaseY = TARGET_CROWN_Y - TARGET_HEAD_HEIGHT;

  // Use 5th-to-95th percentile midpoint on the bottom neck slice so dense facial/beard triangles never bias neckCz!
  const boxMidX = (rawBox.min.x + rawBox.max.x) * 0.5;
  const yLo = rawBox.min.y + 0.002 * rawH;
  const yHi = rawBox.min.y + 0.030 * rawH;
  const sampleXs: number[] = [];
  const sampleZs: number[] = [];
  const vTmp = new Vector3();

  templateRoot.traverse(node => {
    if (!(node as Mesh).isMesh) return;
    const pos = (node as Mesh).geometry.getAttribute('position');
    if (!pos) return;
    for (let i = 0; i < pos.count; i += 1) {
      vTmp.fromBufferAttribute(pos, i).applyMatrix4(node.matrixWorld);
      if (vTmp.y >= yLo && vTmp.y <= yHi && Math.abs(vTmp.x - boxMidX) < 0.25 * rawH) {
        sampleXs.push(vTmp.x);
        sampleZs.push(vTmp.z);
      }
    }
  });

  let neckCx = boxMidX;
  let neckCz = (rawBox.min.z + rawBox.max.z) * 0.5;
  if (sampleXs.length > 16) {
    sampleXs.sort((a, b) => a - b);
    sampleZs.sort((a, b) => a - b);
    const i05 = Math.floor(sampleXs.length * 0.05);
    const i95 = Math.min(sampleXs.length - 1, Math.floor(sampleXs.length * 0.95));
    neckCx = (sampleXs[i05] + sampleXs[i95]) * 0.5;
    neckCz = (sampleZs[i05] + sampleZs[i95]) * 0.5;
  }

  const targetCx = meta.neckCenterX;
  const targetCz = meta.neckCenterZ;
  const yJoin = meta.neckWeldY;

  const clonedMeshes: Mesh[] = [];
  templateRoot.traverse(node => {
    if (!(node as Mesh).isMesh) return;
    const srcMesh = node as Mesh;
    const geom = srcMesh.geometry.clone();
    geom.applyMatrix4(srcMesh.matrixWorld);
    const pos = geom.getAttribute('position');
    for (let i = 0; i < pos.count; i += 1) {
      const xw = (pos.getX(i) - neckCx) * scale + targetCx;
      const yw = (pos.getY(i) - rawBox.min.y) * scale + weldBaseY;
      // Nudge head +5mm forward above yJoin so the chin overhangs the throat naturally while yJoin stays flush!
      const fwdT = Math.max(0, Math.min(1, (yw - yJoin) / 0.018));
      const fwdShift = 0.005 * fwdT * fwdT * (3 - 2 * fwdT);
      const zw = (pos.getZ(i) - neckCz) * scale + targetCz + fwdShift;
      pos.setXYZ(i, xw, yw, zw);
    }
    // Remove downward-facing marching-cubes bottom cap faces before computing vertex normals so no dark crease forms!
    stripBottomCapTriangles(geom, weldBaseY + 0.0035);
    const clone = new Mesh(geom, srcMesh.material);
    clonedMeshes.push(clone);
    group.add(clone);
  });

  const blendBand = 0.020;
  const hMin = meta.profileHeights[0];
  const hMax = meta.profileHeights[meta.profileHeights.length - 1];
  for (const mesh of clonedMeshes) {
    const geom = mesh.geometry;
    const pos = geom.getAttribute('position');
    const rimDist = new Float32Array(pos.count);

    for (let i = 0; i < pos.count; i += 1) {
      let xw = pos.getX(i);
      let yw = pos.getY(i);
      let zw = pos.getZ(i);
      const dx = xw - targetCx;
      const dz = zw - targetCz;
      const r = Math.hypot(dx, dz);
      const ang = Math.atan2(dz, dx);

      // Keep wide hanging hair strands outside the neck cylinder untouched in both geometry and color!
      const rEdge = lookupNeckRadius(meta, Math.min(hMax, yJoin + 0.002), ang);
      const rHairStart = rEdge + (gender === 'female' ? 0.004 : 0.008);
      const tr = Math.max(0, Math.min(1, (r - rHairStart) / 0.012));
      const sr = tr * tr * (3 - 2 * tr);

      const dyJoin = yw - yJoin;
      if (dyJoin < blendBand && sr < 0.999) {
        if (dyJoin < 0) {
          // Grazing tangent overlap below yJoin: glide smoothly along exact post-decimation body neck surface!
          const tSub = Math.max(0, Math.min(1, -dyJoin / Math.max(yJoin - weldBaseY, 0.004)));
          const yComp = yJoin - 0.006 * tSub;
          yw = yComp * (1 - sr) + yw * sr;
          const tuck = 1.001 - 0.013 * tSub;
          const rBody = lookupNeckRadius(meta, Math.min(Math.max(yw, hMin), hMax), ang) * tuck * bodyGirth;
          const tx = targetCx * bodyGirth + rBody * Math.cos(ang);
          const tz = targetCz * bodyGirth + rBody * Math.sin(ang);
          xw = tx + (xw - tx) * sr;
          zw = tz + (zw - tz) * sr;
        } else {
          // Above yJoin: smoothly transition from exact body neck cross-section to the user's scanned neck & jaw!
          const ty = Math.max(0, Math.min(1, dyJoin / blendBand));
          const sy = ty * ty * (3 - 2 * ty);
          const keepOrig = 1 - (1 - sy) * (1 - sr);
          let rBody = lookupNeckRadius(meta, Math.min(Math.max(yw, hMin), hMax), ang) * 1.001 * bodyGirth;
          if (dyJoin > 0.008 && rBody > r) rBody = r;
          const tx = targetCx * bodyGirth + rBody * Math.cos(ang);
          const tz = targetCz * bodyGirth + rBody * Math.sin(ang);
          xw = tx + (xw - tx) * keepOrig;
          zw = tz + (zw - tz) * keepOrig;
        }
        pos.setXYZ(i, xw, yw, zw);
      }

      rimDist[i] = Math.max(0, yw - yJoin) + sr * 0.06;
    }

    pos.needsUpdate = true;
    geom.setAttribute('aNeckRimDist', new BufferAttribute(rimDist, 1));
    geom.computeVertexNormals();
    // Smooth vertex normals right along the yJoin collar band toward pure outward cylinder normals so no lighting ridge appears!
    const nrm = geom.getAttribute('normal');
    if (nrm) {
      for (let i = 0; i < pos.count; i += 1) {
        const yw = pos.getY(i);
        const ady = Math.abs(yw - yJoin);
        if (ady < 0.008) {
          const dx = pos.getX(i) - targetCx * bodyGirth;
          const dz = pos.getZ(i) - targetCz * bodyGirth;
          const r = Math.hypot(dx, dz);
          if (r > 1e-4 && r < 0.076 * bodyGirth) {
            const tn = 1 - ady / 0.008;
            const wn = tn * tn * (3 - 2 * tn) * 0.85;
            const cyNx = dx / r;
            const cyNz = dz / r;
            const nx = nrm.getX(i) * (1 - wn) + cyNx * wn;
            const ny = nrm.getY(i) * (1 - wn) + 0.04 * wn;
            const nz = nrm.getZ(i) * (1 - wn) + cyNz * wn;
            const nLen = Math.hypot(nx, ny, nz) || 1;
            nrm.setXYZ(i, nx / nLen, ny / nLen, nz / nLen);
          }
        }
      }
      nrm.needsUpdate = true;
    }
    applyHeadSkinSSS(mesh, bodySkinUniform, maxAnisotropy);
  }

  return group;
}

function buildSpatialSkinDonor(bodyMesh: SkinnedMesh): SpatialSkinDonor {
  const geom = bodyMesh.geometry;
  if (!geom.getAttribute('normal')) geom.computeVertexNormals();
  const pos = geom.getAttribute('position');
  const nrm = geom.getAttribute('normal');
  const si = geom.getAttribute('skinIndex');
  const sw = geom.getAttribute('skinWeight');
  const count = pos.count;

  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const skinIndices = new Float32Array(count * 4);
  const skinWeights = new Float32Array(count * 4);

  const bucketMinY = 0;
  const bucketStepY = 0.05;
  const numBuckets = 40;
  const buckets: number[][] = Array.from({ length: numBuckets }, () => []);

  for (let i = 0; i < count; i += 1) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;
    normals[i * 3] = nrm.getX(i);
    normals[i * 3 + 1] = nrm.getY(i);
    normals[i * 3 + 2] = nrm.getZ(i);
    skinIndices[i * 4] = si.getX(i);
    skinIndices[i * 4 + 1] = si.getY(i);
    skinIndices[i * 4 + 2] = si.getZ(i);
    skinIndices[i * 4 + 3] = si.getW(i);
    skinWeights[i * 4] = sw.getX(i);
    skinWeights[i * 4 + 1] = sw.getY(i);
    skinWeights[i * 4 + 2] = sw.getZ(i);
    skinWeights[i * 4 + 3] = sw.getW(i);

    const bi = Math.max(0, Math.min(numBuckets - 1, Math.floor((y - bucketMinY) / bucketStepY)));
    buckets[bi].push(i);
  }

  return { bucketMinY, bucketStepY, buckets, positions, normals, skinIndices, skinWeights };
}

function bindGarmentGeometryToSkeleton(
  srcGeom: BufferGeometry,
  worldMat: Matrix4,
  donor: SpatialSkinDonor,
  skeleton: Skeleton,
  material: MeshStandardMaterial,
  _category: Category,
): GarmentMeshRecord {
  const geom = srcGeom.clone();
  geom.applyMatrix4(worldMat);
  const uv0 = geom.getAttribute('uv');
  if (uv0 && !geom.getAttribute('uv1')) {
    geom.setAttribute('uv1', uv0);
  }
  const pos = geom.getAttribute('position');
  const vCount = pos.count;
  const pristinePos = new Float32Array(vCount * 3);
  const outIdx = new Uint16Array(vCount * 4);
  const outWgt = new Float32Array(vCount * 4);

  const { bucketMinY, bucketStepY, buckets, positions, skinIndices, skinWeights } = donor;
  const maxB = buckets.length - 1;

  for (let i = 0; i < vCount; i += 1) {
    const gx = pos.getX(i);
    const gy = pos.getY(i);
    const gz = pos.getZ(i);
    pristinePos[i * 3] = gx;
    pristinePos[i * 3 + 1] = gy;
    pristinePos[i * 3 + 2] = gz;

    const bCenter = Math.max(0, Math.min(maxB, Math.floor((gy - bucketMinY) / bucketStepY)));
    const kTop = 12;
    const nearV = new Int32Array(kTop).fill(-1);
    const nearD2 = new Float64Array(kTop).fill(Infinity);

    for (let db = -2; db <= 2; db += 1) {
      const bi = bCenter + db;
      if (bi < 0 || bi > maxB) continue;
      const list = buckets[bi];
      for (let k = 0; k < list.length; k += 1) {
        const vi = list[k];
        const dx = gx - positions[vi * 3];
        const dy = gy - positions[vi * 3 + 1];
        const dz = gz - positions[vi * 3 + 2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < nearD2[kTop - 1]) {
          let posIns = kTop - 1;
          while (posIns > 0 && d2 < nearD2[posIns - 1]) {
            nearD2[posIns] = nearD2[posIns - 1];
            nearV[posIns] = nearV[posIns - 1];
            posIns -= 1;
          }
          nearD2[posIns] = d2;
          nearV[posIns] = vi;
        }
      }
    }

    const boneAccum = new Map<number, number>();
    for (let m = 0; m < kTop; m += 1) {
      const vi = nearV[m];
      if (vi < 0) continue;
      const wSpatial = 1 / (nearD2[m] + 0.0025);
      for (let c = 0; c < 4; c += 1) {
        const bw = skinWeights[vi * 4 + c];
        if (bw > 0.001) {
          const bi = skinIndices[vi * 4 + c];
          boneAccum.set(bi, (boneAccum.get(bi) ?? 0) + bw * wSpatial);
        }
      }
    }

    const sortedBones = Array.from(boneAccum.entries()).sort((a, b) => b[1] - a[1]).slice(0, 4);
    let wSum = 0;
    for (const [, w] of sortedBones) wSum += w;
    wSum = wSum || 1;
    for (let c = 0; c < 4; c += 1) {
      if (c < sortedBones.length) {
        outIdx[i * 4 + c] = sortedBones[c][0];
        outWgt[i * 4 + c] = sortedBones[c][1] / wSum;
      } else {
        outIdx[i * 4 + c] = 0;
        outWgt[i * 4 + c] = 0;
      }
    }
  }

  pos.needsUpdate = true;
  geom.computeVertexNormals();
  geom.setAttribute('skinIndex', new Uint16BufferAttribute(outIdx, 4));
  geom.setAttribute('skinWeight', new Float32BufferAttribute(outWgt, 4));

  const skinned = new SkinnedMesh(geom, material);
  skinned.frustumCulled = false;
  skinned.bind(skeleton, new Matrix4());
  return { mesh: skinned, pristinePos };
}

const IDENTITY_QUAT = new Quaternion();
const TMP_PARENT_QUAT = new Quaternion();

/** Three.js GLTFLoader strips dots from Blender bone names (e.g. `UpperArm.L` -> `UpperArmL`). Normalize all keys. */
function normalizeBoneKey(name: string): string {
  return name.replace(/\./g, '');
}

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
function setBoneArmatureDelta(
  rig: Pick<GenderMannequin, 'armatureRoot' | 'bones' | 'restWorldQuats'>,
  boneKey: string,
  qDeltaArmature: Quaternion,
) {
  const bone = rig.bones[boneKey];
  const restWorldQ = rig.restWorldQuats[boneKey];
  if (!bone || !restWorldQ || !bone.parent) return;
  getArmatureQuaternion(bone.parent, rig.armatureRoot, TMP_PARENT_QUAT);
  bone.quaternion.copy(TMP_PARENT_QUAT).invert().multiply(qDeltaArmature).multiply(restWorldQ);
}

/**
 * Compute natural contrapposto store-mannequin bone rotations (subtle weight shift onto right leg,
 * relaxed left knee with level feet, counter-balanced pelvis/spine S-curve, and relaxed asymmetric arms).
 */
function buildContrappostoQuats(
  gender: Gender,
  armatureRoot: Object3D,
  bones: Record<string, Bone>,
  restQuats: Record<string, Quaternion>,
  restWorldQuats: Record<string, Quaternion>,
): Record<string, Quaternion> {
  const rig = { armatureRoot, bones, restWorldQuats };
  for (const [k, q] of Object.entries(restQuats)) bones[k]?.quaternion.copy(q);

  const deg = (d: number) => (d * Math.PI) / 180;
  const setDelta = (boneKey: string, rx: number, ry: number, rz: number) => {
    const qDelta = new Quaternion().setFromEuler(new Euler(deg(rx), deg(ry), deg(rz), 'XYZ'));
    setBoneArmatureDelta(rig, boneKey, qDelta);
  };

  const fem = gender === 'female';
  // Subtle contrapposto pelvis shift & spinal counter-poise (keeps shoulders & welded 3D head level!)
  setDelta('Hips', 0, fem ? 4.5 : 3.2, fem ? -2.8 : -2.0);
  setDelta('Spine', 0, fem ? 2.2 : 1.6, fem ? -1.3 : -0.9);
  setBoneArmatureDelta(rig, 'Chest', IDENTITY_QUAT);

  // Supporting right leg + relaxed contrapposto left knee, gently adducted inward so feet stand centered on the silver pedestal!
  setDelta('UpperLegR', 1.0, 0, fem ? 2.2 : 2.6);
  setDelta('LowerLegR', 1.5, 0, fem ? 2.2 : 2.6);
  setBoneArmatureDelta(rig, 'FootR', IDENTITY_QUAT);

  setDelta('UpperLegL', fem ? -10.5 : -8.5, fem ? 3.0 : 3.5, fem ? -2.0 : -2.4);
  setDelta('LowerLegL', fem ? 5.5 : 4.5, fem ? 3.0 : 3.5, fem ? -2.0 : -2.4);
  setBoneArmatureDelta(rig, 'FootL', IDENTITY_QUAT);

  // Natural asymmetric arm & elbow drape (brings arms slightly closer to silhouette like boutique mannequins)
  setDelta('UpperArmR', -2.0, 0, fem ? 3.0 : 2.2);
  setDelta('LowerArmR', -8.5, 0, fem ? 4.0 : 3.2);
  setDelta('UpperArmL', -3.5, 0, fem ? -2.2 : -1.6);
  setDelta('LowerArmL', -12.0, 0, fem ? -3.2 : -2.6);

  const out: Record<string, Quaternion> = {};
  for (const [k, b] of Object.entries(bones)) out[k] = b.quaternion.clone();
  for (const [k, q] of Object.entries(restQuats)) bones[k]?.quaternion.copy(q);
  return out;
}

function parseGenderMannequinGlb(gender: Gender, gltfScene: Group, skinMat: MeshPhysicalMaterial): GenderMannequin {
  gltfScene.updateMatrixWorld(true);
  const bones: Record<string, Bone> = {};
  const restQuats: Record<string, Quaternion> = {};
  const restWorldQuats: Record<string, Quaternion> = {};
  const restWorldPos: Record<string, Vector3> = {};
  const restWorldDirs: Record<string, Vector3> = {};

  let bodyMesh: SkinnedMesh | null = null;
  let defaultHeadMesh: SkinnedMesh | null = null;
  const shellGeometries: Record<string, BufferGeometry> = {};

  gltfScene.traverse(node => {
    if ((node as Bone).isBone) {
      const b = node as Bone;
      const key = normalizeBoneKey(b.name);
      bones[key] = b;
      restQuats[key] = b.quaternion.clone();
      restWorldQuats[key] = b.getWorldQuaternion(new Quaternion());
      restWorldPos[key] = b.getWorldPosition(new Vector3());
    }
    if ((node as SkinnedMesh).isSkinnedMesh) {
      const sm = node as SkinnedMesh;
      sm.frustumCulled = false;
      if (sm.name.startsWith('MannequinBody')) {
        normalizeVertexColorsToRgb(sm.geometry);
        bodyMesh = sm;
        sm.material = skinMat;
      } else if (sm.name.startsWith('DefaultHead')) {
        normalizeVertexColorsToRgb(sm.geometry);
        defaultHeadMesh = sm;
        sm.material = skinMat;
      } else if (sm.name.startsWith('Garment_')) {
        ensureCylindricalUvs(sm.geometry);
        shellGeometries[sm.name] = sm.geometry;
        sm.visible = false;
      }
    }
  });

  if (!bodyMesh) throw new Error(`MannequinBody missing in ${gender}_realistic.glb`);
  const bm = bodyMesh as SkinnedMesh;

  const childMap: Array<[string, string]> = [
    ['UpperArmL', 'LowerArmL'],
    ['LowerArmL', 'HandL'],
    ['UpperArmR', 'LowerArmR'],
    ['LowerArmR', 'HandR'],
    ['UpperLegL', 'LowerLegL'],
    ['LowerLegL', 'FootL'],
    ['UpperLegR', 'LowerLegR'],
    ['LowerLegR', 'FootR'],
  ];
  for (const [bName, cName] of childMap) {
    const pHead = restWorldPos[bName];
    const pChild = restWorldPos[cName];
    if (pHead && pChild) {
      restWorldDirs[bName] = pChild.clone().sub(pHead).normalize();
    }
  }

  const upperArmLength = restWorldPos.UpperArmL && restWorldPos.LowerArmL
    ? restWorldPos.UpperArmL.distanceTo(restWorldPos.LowerArmL)
    : UPPER_ARM_LENGTH;
  const forearmLength = restWorldPos.LowerArmL && restWorldPos.HandL
    ? restWorldPos.LowerArmL.distanceTo(restWorldPos.HandL)
    : FOREARM_LENGTH;
  const shoulderPos: Record<'leftArm' | 'rightArm', Vector3> = {
    // Keep z = 0 so keepArmOutsideTorso routes arms that cross the midline in front of the torso.
    leftArm: new Vector3(restWorldPos.UpperArmL?.x ?? 0.175, restWorldPos.UpperArmL?.y ?? 1.46, 0),
    rightArm: new Vector3(restWorldPos.UpperArmR?.x ?? -0.175, restWorldPos.UpperArmR?.y ?? 1.46, 0),
  };
  const restMinFootY = restWorldPos.FootL && restWorldPos.FootR
    ? Math.min(restWorldPos.FootL.y, restWorldPos.FootR.y)
    : 0.105;

  const headRestWorldInv = new Matrix4();
  const headRestPos = new Vector3();
  if (bones.Head) {
    bones.Head.updateWorldMatrix(true, false);
    headRestWorldInv.copy(bones.Head.matrixWorld).invert();
    headRestPos.setFromMatrixPosition(bones.Head.matrixWorld);
  }

  const contrappostoQuats = buildContrappostoQuats(gender, gltfScene, bones, restQuats, restWorldQuats);
  for (const [name, rotation] of Object.entries(contrappostoQuats)) bones[name].quaternion.copy(rotation);
  gltfScene.updateMatrixWorld(true);
  const standingSoles = measureSoles([bm]);

  const geom = bm.geometry;
  const pos = geom.getAttribute('position');
  const idxAttr = geom.getIndex();
  const origBodyIndices = idxAttr
    ? Uint32Array.from(idxAttr.array as ArrayLike<number>)
    : Uint32Array.from({ length: pos.count }, (_, i) => i);
  const nTris = Math.floor(origBodyIndices.length / 3);
  const triFlags = new Uint8Array(nTris);

  for (let t = 0; t < nTris; t += 1) {
    const i0 = origBodyIndices[t * 3];
    const i1 = origBodyIndices[t * 3 + 1];
    const i2 = origBodyIndices[t * 3 + 2];
    const cx = (pos.getX(i0) + pos.getX(i1) + pos.getX(i2)) / 3;
    const cy = (pos.getY(i0) + pos.getY(i1) + pos.getY(i2)) / 3;
    const cz = (pos.getZ(i0) + pos.getZ(i1) + pos.getZ(i2)) / 3;

    const inNeckClavicle = cy >= 1.440 && (cx / 0.076) ** 2 + ((cz - 0.020) / 0.062) ** 2 < 1.0;
    const inHipsOrLegs = cy <= 0.895 && Math.abs(cx) < 0.195;
    const inHands = cy <= 0.880 && Math.abs(cx) >= 0.195;

    let flags = 0;
    if (!(inNeckClavicle || inHipsOrLegs || inHands)) {
      if (Math.abs(cx) < 0.145 && cy < 1.445) {
        flags |= 1; // Central chest/abdomen (covered even by sleeveless tank tops)
      } else {
        flags |= 2; // Outer deltoids & arms (covered by sleeved tops/outerwear, kept visible for sleeveless tanks!)
      }
    }
    if (cy > 0.115 && cy <= 0.945 && Math.abs(cx) < 0.205) {
      flags |= 4; // Legs under full-length 3D trousers/jeans
    }
    triFlags[t] = flags;
  }

  const rootGroup = new Group();
  rootGroup.add(gltfScene);

  return {
    gender,
    rootGroup,
    armatureRoot: gltfScene,
    bodyMesh: bm,
    defaultHeadMesh,
    skeleton: bm.skeleton,
    bones,
    restQuats,
    restWorldQuats,
    contrappostoQuats,
    standingSoles,
    restWorldDirs,
    restMinFootY,
    upperArmLength,
    forearmLength,
    shoulderPos,
    headRestPos,
    headRestWorldInv,
    origBodyIndices,
    triFlags,
    currentBodyMask: -1,
    skinDonor: buildSpatialSkinDonor(bm),
    shellGeometries,
  };
}

function updateBodyTriangleVisibility(gm: GenderMannequin, mask: number) {
  if (gm.currentBodyMask === mask) return;
  gm.currentBodyMask = mask;
  const { origBodyIndices, triFlags, bodyMesh } = gm;
  if (mask === 0) {
    bodyMesh.geometry.setIndex(new Uint32BufferAttribute(origBodyIndices, 1));
    return;
  }
  const nTris = triFlags.length;
  let keepCount = 0;
  for (let t = 0; t < nTris; t += 1) {
    if ((triFlags[t] & mask) === 0) keepCount += 1;
  }
  const filtered = new Uint32Array(keepCount * 3);
  let ptr = 0;
  for (let t = 0; t < nTris; t += 1) {
    if ((triFlags[t] & mask) === 0) {
      filtered[ptr] = origBodyIndices[t * 3];
      filtered[ptr + 1] = origBodyIndices[t * 3 + 1];
      filtered[ptr + 2] = origBodyIndices[t * 3 + 2];
      ptr += 3;
    }
  }
  bodyMesh.geometry.setIndex(new Uint32BufferAttribute(filtered, 1));
}

/**
 * Dynamically drape outer garment layers ON TOP OF inner garment layers (e.g. sweater hem over trouser waistband,
 * coat/blazer over sweater/shirt) without ever shrinking clothes inward into the intact mannequin body!
 */
function applyLayerDrapeToGarment(entry: WornGarment, mode: 'none' | 'over_bottoms' | 'over_top') {
  if (entry.tuckState === mode || !entry.records.length) return;
  entry.tuckState = mode;
  for (const rec of entry.records) {
    const pos = rec.mesh.geometry.getAttribute('position');
    const src = rec.pristinePos;
    const n = pos.count;
    if (mode === 'none') {
      for (let i = 0; i < n; i += 1) {
        pos.setXYZ(i, src[i * 3], src[i * 3 + 1], src[i * 3 + 2]);
      }
    } else if (mode === 'over_bottoms') {
      // Gently flare central lower hem of top (|x| < 0.22m, y < 1.02m) outward by +14% so it sits cleanly on top of trouser waistbands!
      for (let i = 0; i < n; i += 1) {
        const x = src[i * 3];
        const y = src[i * 3 + 1];
        const z = src[i * 3 + 2];
        const ty = Math.max(0, Math.min(1, (1.03 - y) / 0.14));
        const tx = Math.max(0, Math.min(1, (0.23 - Math.abs(x)) / 0.05));
        const flare = 1 + 0.14 * ty * tx;
        pos.setXYZ(i, x * flare, y, z * flare);
      }
    } else if (mode === 'over_top') {
      // Gently expand coat/blazer torso, sloped sleeves, & lower skirt/hem so it layers cleanly over inner tops & trousers!
      for (let i = 0; i < n; i += 1) {
        const x = src[i * 3];
        const y = src[i * 3 + 1];
        const z = src[i * 3 + 2];
        if (Math.abs(x) > 0.180 && y > 0.84) {
          const tArm = Math.max(0, Math.min(1, (1.42 - y) / 0.52));
          const armCx = Math.sign(x) * (0.195 + tArm * 0.108);
          const armCz = 0.012 - tArm * 0.032;
          pos.setXYZ(i, armCx + (x - armCx) * 1.28, y, armCz + (z - armCz) * 1.28);
        } else {
          const lowerFlare = 1 + 0.08 * Math.max(0, Math.min(1, (0.98 - y) / 0.20));
          pos.setXYZ(i, x * 1.11 * lowerFlare, y, z * 1.15 * lowerFlare);
        }
      }
    }
    pos.needsUpdate = true;
  }
}

export function createMannequinRig(host: HTMLElement): MannequinRig {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true });
  renderer.setClearColor(0x000000, 0);
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.98;
  renderer.outputColorSpace = SRGBColorSpace;
  const maxAnisotropy = renderer.capabilities.getMaxAnisotropy();

  const canvas = renderer.domElement;
  canvas.style.cssText = 'display:block;width:100%;height:100%';
  host.appendChild(canvas);

  const scene = new Scene();
  const pmrem = new PMREMGenerator(renderer);
  const envTexture: Texture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  pmrem.dispose();
  scene.environment = envTexture;
  scene.environmentIntensity = 0.38;

  const camera = new PerspectiveCamera(24, 1, 1, 30);

  scene.add(new HemisphereLight(0xf8f6ff, 0x3b332d, 0.92));
  const addLight = (color: number, intensity: number, x: number, y: number, z: number) => {
    const light = new DirectionalLight(color, intensity);
    light.position.set(x, y, z);
    scene.add(light);
  };
  addLight(0xfff8f1, 1.65, 1.55, 3.0, 3.1);
  addLight(0xeef4ff, 0.82, -2.1, 2.2, 2.2);
  addLight(0xffffff, 0.65, -1.6, 2.5, -2.6);

  const bodySkinUniform = { value: new Color(DEFAULT_SKIN_COLOR) };
  const skinMat = new MeshPhysicalMaterial({
    color: new Color(DEFAULT_SKIN_COLOR),
    vertexColors: true,
    roughness: 0.64,
    metalness: 0,
    sheen: 0.06,
    sheenRoughness: 0.58,
    sheenColor: new Color(0xffdfd4),
    specularIntensity: 0.45,
    envMapIntensity: 0.78,
    ior: 1.40,
    side: DoubleSide,
  });

  const wovenNormalTex = createWovenNormalTexture();
  const brushedMetalTex = createBrushedMetalTexture();
  const floorShadowTex = createFloorShadowTexture();

  const floorShadow = new Mesh(
    new PlaneGeometry(1.35, 0.95),
    new MeshBasicMaterial({ map: floorShadowTex, transparent: true, depthWrite: false }),
  );
  floorShadow.rotation.x = -Math.PI / 2;
  floorShadow.position.y = -PEDESTAL_HEIGHT + 0.001;
  scene.add(floorShadow);

  const root = new Group();
  scene.add(root);

  // Sleek brushed-silver circular retail mannequin pedestal disk under the feet
  const pedestalMat = new MeshStandardMaterial({
    map: brushedMetalTex,
    color: new Color(0xe8ecf2),
    metalness: 0.68,
    roughness: 0.30,
  });
  const pedestalMesh = new Mesh(new CylinderGeometry(0.408, 0.420, PEDESTAL_HEIGHT, 72), pedestalMat);
  pedestalMesh.position.y = -PEDESTAL_HEIGHT * 0.5;
  root.add(pedestalMesh);

  const girthGroup = new Group();
  root.add(girthGroup);

  const headCounterScaleGroup = new Group();
  girthGroup.add(headCounterScaleGroup);

  const headPoseGroup = new Group();
  headPoseGroup.matrixAutoUpdate = false;
  headCounterScaleGroup.add(headPoseGroup);

  const garmentGroup = new Group();
  girthGroup.add(garmentGroup);

  const gltfLoader = new GLTFLoader();
  const genderRigs: Partial<Record<Gender, GenderMannequin>> = {};
  let activeGender: Gender = 'male';
  let bodyGirth = 1.0;

  let templateHeadRoot: Object3D | null = null;
  let mountedHeadGroup: Group | null = null;
  let headLoadToken = 0;
  let garmentLoadCounter = 0;

  let rotation = 0;
  let rotationTarget = 0;
  let zoom = 1;
  let insetTop = 64;
  let insetBottom = 196;
  let hasLivePose = false;
  let liveBlend = 0; // 0 = contrapposto stance, 1 = live webcam pose
  let poseTarget = toRigPose(null);
  const pose = toRigPose(null);

  let fades: Fade[] = [];
  let wantedGarments: Garment[] = [];
  const worn: Partial<Record<Category, WornGarment>> = {};

  let disposed = false;
  let needsRender = true;
  let frameRequest = 0;
  let zoomTimer = 0;

  function disposeMountedHead() {
    if (!mountedHeadGroup) return;
    mountedHeadGroup.traverse(node => {
      if ((node as Mesh).isMesh) {
        const m = node as Mesh;
        m.geometry.dispose();
        (m.material as MeshPhysicalMaterial | undefined)?.dispose();
      }
    });
    mountedHeadGroup.removeFromParent();
    mountedHeadGroup = null;
  }

  function disposeTemplateHead() {
    if (!templateHeadRoot) return;
    templateHeadRoot.traverse(node => {
      if ((node as Mesh).isMesh) {
        const m = node as Mesh;
        m.geometry.dispose();
        const mat = m.material as MeshStandardMaterial | undefined;
        if (mat) {
          mat.map?.dispose();
          mat.normalMap?.dispose();
          mat.roughnessMap?.dispose();
          mat.aoMap?.dispose();
          mat.dispose();
        }
      }
    });
    templateHeadRoot = null;
  }

  function refreshOcclusionAndLayering() {
    for (const g of ['male', 'female'] as Gender[]) {
      const gm = genderRigs[g];
      if (!gm) continue;
      gm.rootGroup.visible = g === activeGender;
      if (gm.defaultHeadMesh) {
        gm.defaultHeadMesh.visible = g === activeGender && !templateHeadRoot;
      }
    }

    const activeRig = genderRigs[activeGender];
    if (activeRig) {
      // Keep the realistic mannequin 100% intact underneath so clothes sit physically ON TOP OF the body with zero missing holes!
      updateBodyTriangleVisibility(activeRig, 0);
    }

    if (worn.tops?.has3dGlb) {
      applyLayerDrapeToGarment(worn.tops, worn.bottoms ? 'over_bottoms' : 'none');
    }
    if (worn.outerwear?.has3dGlb) {
      applyLayerDrapeToGarment(worn.outerwear, worn.tops || worn.bottoms ? 'over_top' : 'none');
    }
  }

  function remountHeadForActiveGender() {
    disposeMountedHead();
    if (templateHeadRoot && genderRigs[activeGender]) {
      mountedHeadGroup = buildWeldedHeadForGender(templateHeadRoot, activeGender, bodySkinUniform, maxAnisotropy, bodyGirth);
      headPoseGroup.add(mountedHeadGroup);
    }
    refreshOcclusionAndLayering();
    needsRender = true;
  }

  function chooseShellName(garment: Garment): string {
    if (garment.category === 'bottoms') {
      return garment.cut === 'short' || garment.cut === 'skirt' ? 'Garment_Bottom_Short' : 'Garment_Bottom_Trouser';
    }
    if (garment.category === 'outerwear') return 'Garment_Outerwear';
    return garment.sleeve === 'short' || garment.sleeve === 'none' ? 'Garment_Top_Short' : 'Garment_Top_Long';
  }

  function disposeWornEntry(entry: WornGarment) {
    entry.loadToken = -1;
    for (const rec of entry.records) {
      rec.mesh.geometry.dispose();
      rec.mesh.removeFromParent();
    }
    for (const mat of entry.materials) {
      mat.map?.dispose();
      if (mat.normalMap && mat.normalMap !== wovenNormalTex) mat.normalMap.dispose();
      mat.roughnessMap?.dispose();
      mat.aoMap?.dispose();
      mat.dispose();
    }
  }

  function wearGarmentOnActiveRig(garment: Garment): WornGarment {
    const activeRig = genderRigs[activeGender];
    garmentLoadCounter += 1;
    const token = garmentLoadCounter;
    const entry: WornGarment = {
      id: garment.id,
      garment,
      has3dGlb: Boolean(garment.meshUrl),
      materials: [],
      records: [],
      loadToken: token,
      tuckState: 'none',
    };

    if (!activeRig) return entry;

    if (garment.meshUrl) {
      const resolvedUrl = resolveGarmentGlbUrl(garment.meshUrl, activeGender);
      gltfLoader.load(
        resolvedUrl,
        gltf => {
          if (disposed || entry.loadToken !== token || genderRigs[activeGender] !== activeRig) return;
          gltf.scene.updateMatrixWorld(true);
          const createdMaterials: MeshStandardMaterial[] = [];

          gltf.scene.traverse(node => {
            if (!(node as Mesh).isMesh) return;
            const srcMesh = node as Mesh;
            const srcMat = srcMesh.material as MeshStandardMaterial;
            if (srcMat.map) {
              srcMat.map.colorSpace = SRGBColorSpace;
              srcMat.map.anisotropy = maxAnisotropy;
            }
            if (srcMat.normalMap) srcMat.normalMap.anisotropy = maxAnisotropy;

            const layerIndex = garment.category === 'outerwear' ? 3 : garment.category === 'tops' ? 2 : 1;
            const pbrMat = new MeshPhysicalMaterial({
              map: srcMat.map ?? null,
              color: srcMat.map ? new Color(0xffffff) : new Color(garment.color ?? FALLBACK_FABRIC_COLOR),
              normalMap: srcMat.normalMap ?? null,
              normalScale: new Vector2(0.85, 0.85),
              roughnessMap: srcMat.roughnessMap ?? null,
              aoMap: srcMat.aoMap ?? null,
              aoMapIntensity: 0.45,
              roughness: 0.92,
              metalness: 0.0,
              sheen: 0.12,
              sheenRoughness: 0.78,
              sheenColor: new Color(0xffffff),
              side: DoubleSide,
              polygonOffset: true,
              polygonOffsetFactor: -layerIndex,
              polygonOffsetUnits: -layerIndex * 2,
              transparent: true,
              opacity: 0,
            });

            const rec = bindGarmentGeometryToSkeleton(
              srcMesh.geometry,
              srcMesh.matrixWorld,
              activeRig.skinDonor,
              activeRig.skeleton,
              pbrMat,
              garment.category,
            );
            rec.mesh.renderOrder = garment.category === 'outerwear' ? 3 : garment.category === 'tops' ? 2 : 1;
            garmentGroup.add(rec.mesh);
            entry.records.push(rec);
            createdMaterials.push(pbrMat);

            srcMesh.geometry.dispose();
            srcMat.dispose();
          });

          entry.materials.push(...createdMaterials);
          refreshOcclusionAndLayering();
          fades.push({ materials: createdMaterials, out: false, startedAt: performance.now() });
          needsRender = true;
        },
        undefined,
        error => {
          console.warn(`Could not load 3D garment GLB (${resolvedUrl}), falling back to tailored shell`, error);
          if (disposed || entry.loadToken !== token) return;
          entry.has3dGlb = false;
          mountTailoredShell(entry, activeRig);
          refreshOcclusionAndLayering();
        },
      );
      return entry;
    }

    mountTailoredShell(entry, activeRig);
    return entry;
  }

  function mountTailoredShell(entry: WornGarment, activeRig: GenderMannequin) {
    const shellName = chooseShellName(entry.garment);
    const baseGeom = activeRig.shellGeometries[shellName];
    if (!baseGeom) return;

    const mat = new MeshPhysicalMaterial({
      color: new Color(entry.garment.color ?? FALLBACK_FABRIC_COLOR),
      normalMap: wovenNormalTex,
      normalScale: new Vector2(0.28, 0.28),
      roughness: 0.86,
      metalness: 0.0,
      sheen: 0.18,
      sheenRoughness: 0.72,
      sheenColor: new Color(0xf5f2ee),
      side: DoubleSide,
      transparent: true,
      opacity: 0,
    });

    const clonedGeom = baseGeom.clone();
    clonedGeom.computeVertexNormals();
    const pos = clonedGeom.getAttribute('position');
    const nrm = clonedGeom.getAttribute('normal');
    const pristinePos = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i += 1) {
      const px = pos.getX(i) + nrm.getX(i) * 0.015;
      const py = pos.getY(i) + nrm.getY(i) * 0.015;
      const pz = pos.getZ(i) + nrm.getZ(i) * 0.015;
      pos.setXYZ(i, px, py, pz);
      pristinePos[i * 3] = px;
      pristinePos[i * 3 + 1] = py;
      pristinePos[i * 3 + 2] = pz;
    }
    pos.needsUpdate = true;

    const skinned = new SkinnedMesh(clonedGeom, mat);
    skinned.frustumCulled = false;
    skinned.bind(activeRig.skeleton, new Matrix4());
    garmentGroup.add(skinned);

    entry.records.push({ mesh: skinned, pristinePos });
    entry.materials.push(mat);
    fades.push({ materials: [mat], out: false, startedAt: performance.now() });
    needsRender = true;
  }

  function rebuildAllGarmentsImmediately() {
    fades = [];
    for (const cat of Object.keys(worn) as Category[]) {
      disposeWornEntry(worn[cat]!);
      delete worn[cat];
    }
    for (const g of wantedGarments) {
      worn[g.category] = wearGarmentOnActiveRig(g);
    }
    refreshOcclusionAndLayering();
    needsRender = true;
  }

  for (const g of ['male', 'female'] as Gender[]) {
    gltfLoader.load(
      `/mannequins/${g}_realistic.glb`,
      gltf => {
        if (disposed) return;
        const gm = parseGenderMannequinGlb(g, gltf.scene, skinMat);
        gm.rootGroup.visible = g === activeGender;
        girthGroup.add(gm.rootGroup);
        genderRigs[g] = gm;
        if (g === activeGender) {
          remountHeadForActiveGender();
          rebuildAllGarmentsImmediately();
          applyPose();
        }
        needsRender = true;
      },
      undefined,
      err => console.error(`Failed to load ${g} realistic mannequin`, err),
    );
  }

  function setHead(avatarHead: LoadedAvatarHead | null) {
    headLoadToken += 1;
    const token = headLoadToken;

    if (!avatarHead) {
      disposeMountedHead();
      disposeTemplateHead();
      skinMat.color.set(DEFAULT_SKIN_COLOR);
      bodySkinUniform.value.set(DEFAULT_SKIN_COLOR);
      refreshOcclusionAndLayering();
      needsRender = true;
      return;
    }

    // Automatically tint the realistic mannequin body to match the user's sampled neck skin tone!
    skinMat.color.set(avatarHead.neckSkinHex);
    bodySkinUniform.value.set(avatarHead.neckSkinHex);
    needsRender = true;

    gltfLoader.load(
      avatarHead.blobUrl,
      gltf => {
        if (disposed || token !== headLoadToken) return;
        disposeTemplateHead();
        templateHeadRoot = gltf.scene;
        // Sample true illuminated cheek & forehead skin directly from the 4K head texture so beard/jaw shadow never darkens the body!
        const faceSkinHex = sampleFaceSkinColorFromHead(templateHeadRoot) ?? avatarHead.neckSkinHex;
        skinMat.color.set(faceSkinHex);
        bodySkinUniform.value.set(faceSkinHex);
        remountHeadForActiveGender();
        applyPose();
      },
      undefined,
      error => {
        console.error('Could not load 3D head GLB', error);
      },
    );
  }

  function setBodyProfile(profile: BodyProfile | null) {
    const nextGender: Gender = profile?.gender ?? 'male';
    let nextGirth = 1.0;
    if (profile) {
      const heightM = profile.heightCm / 100;
      const bmi = profile.weightKg / (heightM * heightM);
      nextGirth = Math.max(0.86, Math.min(1.26, 1 + (bmi - 22) * 0.019));
    }

    const genderChanged = nextGender !== activeGender;
    const girthChanged = Math.abs(nextGirth - bodyGirth) > 0.004;
    activeGender = nextGender;
    bodyGirth = nextGirth;

    girthGroup.scale.set(bodyGirth, 1, bodyGirth);
    headCounterScaleGroup.scale.set(1 / bodyGirth, 1, 1 / bodyGirth);

    if (genderChanged) {
      remountHeadForActiveGender();
      rebuildAllGarmentsImmediately();
    } else if (girthChanged) {
      remountHeadForActiveGender();
    } else {
      refreshOcclusionAndLayering();
    }
    applyPose();
    needsRender = true;
  }

  function setGarments(garments: Garment[]) {
    wantedGarments = garments;
    const wanted: Partial<Record<Category, Garment>> = {};
    for (const garment of garments) wanted[garment.category] = garment;

    for (const category of Object.keys(worn) as Category[]) {
      const current = worn[category]!;
      const next = wanted[category];
      if (next && next.id === current.id && next.color === current.garment.color && next.meshUrl === current.garment.meshUrl) continue;

      if (current.materials.length === 0) {
        disposeWornEntry(current);
      } else {
        fades = fades.filter(fade => fade.materials !== current.materials);
        for (const mat of current.materials) {
          mat.transparent = true;
          mat.needsUpdate = true;
        }
        fades.push({
          materials: current.materials,
          out: true,
          startedAt: performance.now(),
          onDone: () => disposeWornEntry(current),
        });
      }
      delete worn[category];
    }

    for (const category of Object.keys(wanted) as Category[]) {
      if (worn[category]) continue;
      worn[category] = wearGarmentOnActiveRig(wanted[category]!);
    }

    refreshOcclusionAndLayering();
    needsRender = true;
  }

  function frameFigure() {
    const width = host.clientWidth;
    const height = host.clientHeight;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min((window.devicePixelRatio || 1) * zoom, 3));
    renderer.setSize(width, height, false);

    const freeHeightPx = Math.max(120, height - insetTop - insetBottom);
    const figureHeightPx = Math.min(freeHeightPx * 0.93, width * 2.55);
    const metresPerPx = FIGURE_TOTAL_HEIGHT / figureHeightPx;
    const viewHeightMetres = height * metresPerPx;
    const distance = viewHeightMetres / (2 * Math.tan((camera.fov * Math.PI) / 360));
    const cameraHeight = viewHeightMetres / 2 - (insetBottom + freeHeightPx * 0.035) * metresPerPx - PEDESTAL_HEIGHT;
    camera.position.set(0, cameraHeight, distance);
    camera.lookAt(0, cameraHeight, 0);
    camera.near = Math.max(0.4, distance - 3);
    camera.far = distance + 6;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    needsRender = true;
  }

  const resizeObserver = new ResizeObserver(frameFigure);
  resizeObserver.observe(host);
  frameFigure();

  const qUpperHalf = new Quaternion();
  const qUpperFull = new Quaternion();
  const qUpperFullInv = new Quaternion();
  const qNeckLocal = new Quaternion();
  const qHeadLocal = new Quaternion();
  const qNeckFigure = new Quaternion();
  const qHeadFigure = new Quaternion();
  const qDeltaUpper = new Quaternion();
  const qDeltaJoint = new Quaternion();
  const qDeltaLower = new Quaternion();
  const qLiveTmp = new Quaternion();
  const eTmp = new Euler();
  const vCurLowerDir = new Vector3();
  const vFootL = new Vector3();
  const vFootR = new Vector3();
  const vHeadNow = new Vector3();
  const armatureInv = new Matrix4();

  function aimLimbChainInArmatureSpace(
    gm: GenderMannequin,
    upperKey: string,
    lowerKey: string,
    targetUpper: Vector3,
    targetLower: Vector3,
  ) {
    const restUpperDir = gm.restWorldDirs[upperKey];
    const restLowerDir = gm.restWorldDirs[lowerKey];
    if (!restUpperDir || !restLowerDir) return;

    // 1. Swing the upper limb from its rest direction to targetUpper.
    qDeltaUpper.setFromUnitVectors(restUpperDir, targetUpper);
    setBoneArmatureDelta(gm, upperKey, qDeltaUpper);

    // 2. Carry the lower limb with the upper limb, then bend cleanly at the elbow or knee to targetLower.
    // Chaining prevents axial skin twist when arms lift overhead or knees bend deeply.
    vCurLowerDir.copy(restLowerDir).applyQuaternion(qDeltaUpper).normalize();
    qDeltaJoint.setFromUnitVectors(vCurLowerDir, targetLower);
    qDeltaLower.copy(qDeltaJoint).multiply(qDeltaUpper);
    setBoneArmatureDelta(gm, lowerKey, qDeltaLower);
  }

  function applyPose() {
    const gm = genderRigs[activeGender];
    if (!gm) return;

    if (liveBlend <= 0.001) {
      // Pure natural contrapposto store-mannequin stance
      for (const [bName, cQuat] of Object.entries(gm.contrappostoQuats)) {
        gm.bones[bName]?.quaternion.copy(cQuat);
      }
    } else {
      // Compute live webcam target bone quaternions, then slerp smoothly from contrapposto by liveBlend!
      for (const [bName, rQuat] of Object.entries(gm.restQuats)) {
        gm.bones[bName]?.quaternion.copy(rQuat);
      }

      // Torso lean (around Z) and twist (around Y), split smoothly across Spine and Chest in armature space.
      eTmp.set(0, pose.twist * 0.5, pose.lean * 0.5, 'XYZ');
      qUpperHalf.setFromEuler(eTmp);
      setBoneArmatureDelta(gm, 'Spine', qUpperHalf);

      eTmp.set(0, pose.twist, pose.lean, 'XYZ');
      qUpperFull.setFromEuler(eTmp);
      setBoneArmatureDelta(gm, 'Chest', qUpperFull);

      // Head turns around Y, nods around X (sign flipped so positive nod lifts the face up), then tilts around Z.
      // Share 35% into Neck so the sculpted neck bends smoothly and stays aligned with the welded 4K head rim.
      eTmp.set(-pose.headNod * 0.35, pose.headTurn * 0.35, pose.headTilt * 0.35, 'YXZ');
      qNeckLocal.setFromEuler(eTmp);
      qNeckFigure.copy(qUpperFull).multiply(qNeckLocal);
      setBoneArmatureDelta(gm, 'Neck', qNeckFigure);

      eTmp.set(-pose.headNod, pose.headTurn, pose.headTilt, 'YXZ');
      qHeadLocal.setFromEuler(eTmp);
      qHeadFigure.copy(qUpperFull).multiply(qHeadLocal);
      setBoneArmatureDelta(gm, 'Head', qHeadFigure);

      // Arms, elbows, and hands: keep elbows and hands outside the tilted/twisted torso tube.
      const torsoTube: TorsoTube = {
        halfWidth: (gm.gender === 'female' ? 0.158 : TORSO_HALF_WIDTH) * bodyGirth + ARM_CLEARANCE,
        halfDepth: TORSO_HALF_DEPTH * bodyGirth + ARM_CLEARANCE,
      };
      qUpperFullInv.copy(qUpperFull).invert();
      const armMap: Array<['leftArm' | 'rightArm', string, string]> = [
        ['leftArm', 'UpperArmL', 'LowerArmL'],
        ['rightArm', 'UpperArmR', 'LowerArmR'],
      ];
      for (const [limbKey, uKey, lKey] of armMap) {
        const dirs = {
          upper: pose.limbs[limbKey].upper.clone().applyQuaternion(qUpperFullInv).normalize(),
          lower: pose.limbs[limbKey].lower.clone().applyQuaternion(qUpperFullInv).normalize(),
        };
        keepArmOutsideTorso(dirs, gm.shoulderPos[limbKey], gm.upperArmLength, gm.forearmLength, torsoTube);
        dirs.upper.applyQuaternion(qUpperFull).normalize();
        dirs.lower.applyQuaternion(qUpperFull).normalize();
        aimLimbChainInArmatureSpace(gm, uKey, lKey, dirs.upper, dirs.lower);
      }

      // Legs, knees, and level feet.
      const legMap: Array<[LimbName, string, string, string]> = [
        ['leftLeg', 'UpperLegL', 'LowerLegL', 'FootL'],
        ['rightLeg', 'UpperLegR', 'LowerLegR', 'FootR'],
      ];
      for (const [limbKey, uKey, lKey, fKey] of legMap) {
        aimLimbChainInArmatureSpace(gm, uKey, lKey, pose.limbs[limbKey].upper, pose.limbs[limbKey].lower);
        setBoneArmatureDelta(gm, fKey, IDENTITY_QUAT);
      }

      if (liveBlend < 0.999) {
        for (const [bName, cQuat] of Object.entries(gm.contrappostoQuats)) {
          const bone = gm.bones[bName];
          if (!bone) continue;
          qLiveTmp.copy(bone.quaternion);
          bone.quaternion.copy(cQuat).slerp(qLiveTmp, liveBlend);
        }
      }
    }

    gm.armatureRoot.updateMatrixWorld(true);
    armatureInv.copy(gm.armatureRoot.matrixWorld).invert();

    // Both soles support the display stance. During tracking, follow the lower foot so the other can lift.
    levelOnPedestal(girthGroup, gm.standingSoles, 1 - liveBlend);
    const footL = gm.bones.FootL;
    const footR = gm.bones.FootR;
    if (liveBlend > 0 && footL && footR) {
      vFootL.setFromMatrixPosition(footL.matrixWorld).applyMatrix4(armatureInv);
      vFootR.setFromMatrixPosition(footR.matrixWorld).applyMatrix4(armatureInv);
      const posedMinFootY = Math.min(vFootL.y, vFootR.y);
      girthGroup.position.y += liveBlend * Math.max(-0.55, Math.min(0.06, gm.restMinFootY - posedMinFootY));
    }

    if (gm.bones.Head) {
      headPoseGroup.matrix.copy(armatureInv).multiply(gm.bones.Head.matrixWorld).multiply(gm.headRestWorldInv);
      if (Math.abs(bodyGirth - 1) > 1e-4) {
        // Keep posed spine horizontal shift synced with girthGroup's (x, z) scaling so contrapposto never offsets the neck!
        vHeadNow.setFromMatrixPosition(gm.bones.Head.matrixWorld).applyMatrix4(armatureInv);
        headPoseGroup.matrix.elements[12] += (vHeadNow.x - gm.headRestPos.x) * (bodyGirth - 1);
        headPoseGroup.matrix.elements[14] += (vHeadNow.z - gm.headRestPos.z) * (bodyGirth - 1);
      }
      headPoseGroup.matrixWorldNeedsUpdate = true;
    } else {
      headPoseGroup.matrix.identity();
      headPoseGroup.matrixWorldNeedsUpdate = true;
    }

    girthGroup.updateMatrixWorld(true);
  }

  function tick(now: number) {
    let changed = needsRender;
    needsRender = false;

    const rotationLeft = rotationTarget - rotation;
    if (Math.abs(rotationLeft) > 0.0004) {
      rotation += rotationLeft * 0.22;
      changed = true;
    }
    root.rotation.y = rotation;

    const targetBlend = hasLivePose ? 1 : 0;
    const blendDiff = targetBlend - liveBlend;
    let poseMoved = easePose(pose, poseTarget);
    if (Math.abs(blendDiff) > 0.001) {
      liveBlend += blendDiff * 0.14;
      poseMoved = true;
    } else if (liveBlend !== targetBlend) {
      liveBlend = targetBlend;
      poseMoved = true;
    }

    if (poseMoved) {
      applyPose();
      changed = true;
    }

    if (fades.length) {
      changed = true;
      fades = fades.filter(fade => {
        const progress = Math.max(0, Math.min(1, (now - fade.startedAt) / FADE_MS));
        const op = fade.out ? 1 - progress : progress;
        for (const mat of fade.materials) mat.opacity = op;
        if (progress < 1) return true;
        if (fade.out) {
          fade.onDone?.();
        } else {
          for (const mat of fade.materials) {
            mat.transparent = false;
            mat.needsUpdate = true;
          }
        }
        return false;
      });
    }

    if (changed) renderer.render(scene, camera);
    frameRequest = requestAnimationFrame(tick);
  }
  frameRequest = requestAnimationFrame(tick);

  async function captureOutfit(signal: AbortSignal) {
    // Let any in-flight 3D garment GLBs finish loading and fading in, and let previous ones leave the scene.
    const waitDeadline = performance.now() + 3000;
    while (
      !signal.aborted &&
      performance.now() < waitDeadline &&
      (fades.length > 0 || Object.values(worn).some(w => w && w.has3dGlb && w.records.length === 0 && w.loadToken > 0))
    ) {
      await new Promise<number>(resolve => requestAnimationFrame(resolve));
    }
    const width = host.clientWidth;
    const height = host.clientHeight;
    if (signal.aborted || !width || !height || renderer.getContext().isContextLost()) return null;

    // Crop around the same full figure the camera frames. Skip the empty side space and keep the whole
    // outfit in view even if the mirror's CSS zoom or pan has moved parts of it off-screen.
    const top = Math.max(0, insetTop - 16);
    const cropHeight = Math.min(height - top, Math.max(120, height - insetTop - insetBottom) + 32);
    if (cropHeight <= 0) return null;
    const cropWidth = Math.min(width, cropHeight);
    const left = (width - cropWidth) / 2;
    const resolution = Math.min(canvas.width / width, 768 / Math.max(cropWidth, cropHeight));
    const image = document.createElement('canvas');
    image.width = Math.max(1, Math.round(cropWidth * resolution));
    image.height = Math.max(1, Math.round(cropHeight * resolution));
    const context = image.getContext('2d');
    if (!context) return null;

    const scaleX = canvas.width / width;
    const scaleY = canvas.height / height;
    context.fillStyle = getComputedStyle(host).getPropertyValue('--paper').trim() || '#D8D9E2';
    context.fillRect(0, 0, image.width, image.height);
    // The WebGL buffer can be cleared after display. Copy it immediately after rendering the scene.
    renderer.render(scene, camera);
    context.drawImage(canvas, left * scaleX, top * scaleY, cropWidth * scaleX, cropHeight * scaleY, 0, 0, image.width, image.height);
    return new Promise<Blob | null>(resolve => image.toBlob(resolve, 'image/jpeg', 0.9));
  }

  return {
    setRotation(degrees) {
      rotationTarget = (degrees * Math.PI) / 180;
    },
    setZoom(nextZoom) {
      zoom = nextZoom;
      clearTimeout(zoomTimer);
      zoomTimer = window.setTimeout(frameFigure, 180);
    },
    setInsets(top, bottom) {
      insetTop = top;
      insetBottom = bottom;
      frameFigure();
    },
    setPose(nextPose) {
      hasLivePose = nextPose !== null;
      poseTarget = toRigPose(nextPose);
      needsRender = true;
    },
    setGarments,
    setHead,
    setBodyProfile,
    captureOutfit,
    dispose() {
      disposed = true;
      headLoadToken += 1;
      disposeMountedHead();
      disposeTemplateHead();
      for (const cat of Object.keys(worn) as Category[]) {
        disposeWornEntry(worn[cat]!);
      }
      for (const gm of Object.values(genderRigs)) {
        gm?.rootGroup.traverse(node => {
          if ((node as Mesh).isMesh) (node as Mesh).geometry.dispose();
        });
      }
      pedestalMesh.geometry.dispose();
      pedestalMat.dispose();
      brushedMetalTex.dispose();
      skinMat.dispose();
      wovenNormalTex.dispose();
      floorShadowTex.dispose();
      envTexture.dispose();
      cancelAnimationFrame(frameRequest);
      clearTimeout(zoomTimer);
      resizeObserver.disconnect();
      renderer.dispose();
      canvas.remove();
    },
  };
}
