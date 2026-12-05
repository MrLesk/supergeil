// Placeholder avatar: a clay mannequin drawn with three.js. It exists so that rotate, zoom, try-on and live pose
// work before the real avatar pipeline does. This file has no React in it; MannequinAvatar.tsx connects it to the app.
//
// How the shapes are made: a "lathe" spins a 2D outline around the vertical axis, like clay on a potter's wheel.
// Each outline below is a list of [radius, height] points in metres. Clothes are slightly wider shells spun from
// the same outlines, in the fabric colour.
//
// Arms and legs can bend. Each one is cut at its middle joint (elbow or knee) into an upper and a lower part, and
// a ball sits at the joint. See `Limb` below. The math that turns the joints is in limbPose.ts.
//
// A skirt and a coat hang from the hips. They bend with the upper body and the thighs: see hangingCloth.ts.

import {
  BufferGeometry, CanvasTexture, Color, CylinderGeometry, DirectionalLight, DoubleSide, Group, HemisphereLight, LatheGeometry,
  Mesh, MeshBasicMaterial, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry, Scene, SphereGeometry, SplineCurve,
  SRGBColorSpace, Vector2, WebGLRenderer,
} from 'three';
import type { Category, Garment, LivePose } from '../types';
import { bendHangingCloth, createHangingCloth, type ClothWearer, type HangingCloth } from './hangingCloth';
import { levelOnPedestal, measureSoles } from './standingFeet';
import {
  easePose, footReach, keepArmOutsideTorso, keepFootLevel, pointLimb, seenFrom, toRigPose,
  type LimbJoints, type LimbName, type TorsoTube,
} from './limbPose';

type Outline = [radius: number, height: number][];

const OUTLINES: Record<'torso' | 'coat' | 'skirt' | 'arm' | 'leg', Outline> = {
  torso: [[0.02, 0.84], [0.15, 0.88], [0.175, 0.95], [0.135, 1.08], [0.165, 1.22], [0.185, 1.36], [0.13, 1.44], [0.06, 1.48], [0.05, 1.5]],
  coat: [[0.2, 0.6], [0.205, 0.8], [0.2, 0.95], [0.17, 1.08], [0.195, 1.22], [0.215, 1.36], [0.16, 1.44], [0.085, 1.485]],
  skirt: [[0.21, 0.5], [0.19, 0.8], [0.152, 1.0], [0.145, 1.03]],
  arm: [[0.004, -0.6], [0.028, -0.585], [0.03, -0.54], [0.04, -0.4], [0.038, -0.29], [0.048, -0.14], [0.052, -0.04], [0.045, 0.02], [0.004, 0.045]],
  leg: [[0.004, 0.03], [0.034, 0.05], [0.036, 0.1], [0.058, 0.33], [0.05, 0.47], [0.08, 0.72], [0.092, 0.86], [0.07, 0.93], [0.004, 0.96]],
};

const BODY_HEIGHT_METRES = 1.8;
const PEDESTAL_HEIGHT = 0.026;
const HIP_HEIGHT = 0.92;
const LEG_OFFSET = 0.088;

// Where the joints of the arms and legs are, in metres. The elbow and the knee sit at the narrow point of their outline.
// The leg outline is measured from the floor. The arm outline is measured from the shoulder, so its heights are negative.
const KNEE_HEIGHT = 0.47;
const ANKLE_HEIGHT = 0.05;
const THIGH_LENGTH = HIP_HEIGHT - KNEE_HEIGHT;
const SHIN_LENGTH = KNEE_HEIGHT - ANKLE_HEIGHT;
const SHOULDER_HEIGHT = 1.385;
/** How far each shoulder is from the middle line of the body. */
const SHOULDER_OFFSET = 0.205;
const ELBOW_HEIGHT = -0.29;
/** The middle of the hand. */
const HAND_HEIGHT = -0.64;
const UPPER_ARM_LENGTH = -ELBOW_HEIGHT;
const FOREARM_LENGTH = ELBOW_HEIGHT - HAND_HEIGHT;

// The arms stay out of an oval tube that stands for the torso: see keepArmOutsideTorso in limbPose.ts.
// These are half of the width and half of the depth of the torso at its widest point.
const TORSO_HALF_WIDTH = 0.185;
const TORSO_HALF_DEPTH = 0.111;
// The tube is larger than the torso by this much, to leave room for the thickness of the arm and its sleeve.
// With this value, an arm that hangs down just clears the hips.
const ARM_CLEARANCE = 0.05;
const TORSO_TUBE: TorsoTube = { halfWidth: TORSO_HALF_WIDTH + ARM_CLEARANCE, halfDepth: TORSO_HALF_DEPTH + ARM_CLEARANCE };
const SKIN_COLOR = '#B9ADA0';
const FALLBACK_FABRIC_COLOR = '#9C958B';
const FADE_MS = 520;

/** An arm or a leg. It is cut at its middle joint (elbow or knee) into two parts, and each part has its own group. */
interface Limb extends LimbJoints {
  name: LimbName;
  /** Turns at the top joint: the shoulder or the hip. Holds the upper arm or the thigh. */
  upper: Group;
  /** Hangs on `upper` and turns at the middle joint. Holds the forearm and the hand, or the shin. */
  lower: Group;
  outline: Outline;
  /** Height of the top joint in the outline. */
  topHeight: number;
  /** Height of the middle joint in the outline. */
  jointHeight: number;
}

interface Leg extends Limb {
  /** Hangs on `lower` at the ankle. It stays level with the floor while the shin turns. */
  foot: Group;
}

// The light values were tuned in the design prototype on an older three.js. Newer versions use physical light
// units, which are darker by a factor of pi. This factor keeps the prototype's look.
const LIGHT_SCALE = Math.PI;

/** A garment on the mannequin: its fabric material and the meshes that use it. */
interface WornGarment {
  id: string;
  color: string | undefined;
  material: MeshStandardMaterial;
  meshes: Mesh[];
}

/** A garment that is fading in, or fading out before it is removed. */
interface Fade {
  material: MeshStandardMaterial;
  out: boolean;
  startedAt: number;
  onDone?: () => void;
}

export interface MannequinRig {
  /** Turn the mannequin. Degrees, any value. */
  setRotation(degrees: number): void;
  /** Tell the rig how far the mirror is zoomed in, so it can render more pixels. */
  setZoom(zoom: number): void;
  /** Space in CSS px that the top bar and the dock cover. The mannequin stands between them. */
  setInsets(top: number, bottom: number): void;
  /** Pose to follow, or null to return to the rest pose. */
  setPose(pose: LivePose | null): void;
  /** The garments to wear. The rig fades the differences in and out. */
  setGarments(garments: Garment[]): void;
  /** Capture the dressed figure, including the current angle and pose, as a JPEG. */
  captureOutfit(signal: AbortSignal): Promise<Blob | null>;
  /** Stop drawing and free the WebGL resources. Call it when the host element goes away. */
  dispose(): void;
}

/** The smooth curve through the points of an outline, as a list of many points. */
function smoothOutline(outline: Outline): Vector2[] {
  return new SplineCurve(outline.map(([radius, height]) => new Vector2(radius, height))).getPoints(64);
}

/** How wide an outline is at one height. */
function radiusAt(outline: Outline, height: number): number {
  const nearest = smoothOutline(outline).reduce((best, point) => (Math.abs(point.y - height) < Math.abs(best.y - height) ? point : best));
  return nearest.x;
}

// A point that lies exactly on a cut must stay in the shape, in spite of rounding errors. This margin (metres) makes sure.
const CUT_MARGIN = 1e-6;

/** Spin an outline into a 3D shape. `from` and `to` cut it by height. `grow` makes it wider, for clothes. */
function lathe(outline: Outline, options: { from?: number; to?: number; grow?: number } = {}): LatheGeometry {
  const { from = -Infinity, to = Infinity, grow = 0 } = options;
  const points = smoothOutline(outline)
    .filter(point => point.y >= from - CUT_MARGIN && point.y <= to + CUT_MARGIN)
    .map(point => new Vector2(Math.max(0.003, point.x + grow), point.y));
  return new LatheGeometry(points, 44);
}

/** Fine circular brush marks on the silver pedestal. */
function createBrushedMetalTexture(): CanvasTexture {
  const size = 256;
  const half = size / 2;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d')!;
  const image = context.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const radius = Math.hypot(x - half, y - half);
      const angle = Math.atan2(y - half, x - half);
      const grain = Math.sin(radius * 1.9) * 5 + Math.cos(radius * 4.3 + angle * 2) * 3;
      const shade = 0.9 + 0.1 * Math.min(1, radius / (half * 0.62));
      const silver = Math.round((216 + grain) * shade);
      const offset = (y * size + x) * 4;
      image.data[offset] = silver;
      image.data[offset + 1] = silver + 2;
      image.data[offset + 2] = silver + 5;
      image.data[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  return texture;
}

/** A soft dark ellipse under the feet, painted on a small canvas. */
function createFloorShadowTexture(): CanvasTexture {
  const SIZE = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const context = canvas.getContext('2d')!;
  const gradient = context.createRadialGradient(SIZE / 2, SIZE / 2, 0, SIZE / 2, SIZE / 2, SIZE / 2);
  gradient.addColorStop(0, 'rgba(0,0,0,0.55)');
  gradient.addColorStop(0.45, 'rgba(0,0,0,0.22)');
  gradient.addColorStop(1, 'rgba(0,0,0,0)');
  context.fillStyle = gradient;
  context.fillRect(0, 0, SIZE, SIZE);
  return new CanvasTexture(canvas);
}

/** Create the mannequin inside `host` and start drawing. Throws when the browser has no WebGL. */
export function createMannequinRig(host: HTMLElement): MannequinRig {
  const renderer = new WebGLRenderer({ antialias: true, alpha: true });
  renderer.setClearColor(0x000000, 0);
  const canvas = renderer.domElement;
  canvas.style.cssText = 'display:block;width:100%;height:100%';
  host.appendChild(canvas);

  const scene = new Scene();
  const camera = new PerspectiveCamera(24, 1, 1, 30);

  scene.add(new HemisphereLight(0xfff3e4, 0x2a241f, 0.55 * LIGHT_SCALE));
  const addLight = (color: number, intensity: number, x: number, y: number, z: number) => {
    const light = new DirectionalLight(color, intensity * LIGHT_SCALE);
    light.position.set(x, y, z);
    scene.add(light);
  };
  addLight(0xffecd8, 0.85, 1.6, 3.2, 3);
  addLight(0xfff6ea, 0.5, -2.2, 2.4, -2.6);
  addLight(0xffe8d0, 0.18, -2.6, 1.2, 2);

  const addMesh = (geometry: BufferGeometry, material: MeshStandardMaterial | MeshBasicMaterial, parent: Object3D, place?: (mesh: Mesh) => void) => {
    const mesh = new Mesh(geometry, material);
    place?.(mesh);
    parent.add(mesh);
    return mesh;
  };

  // --- Body ---
  // `root` turns the whole figure. `body` comes down when the knees bend. `upperBody` bends at the hips.
  // `torso` moves back down by the hip height, so everything inside it can use heights measured from the floor.
  const skin = new MeshStandardMaterial({ color: new Color(SKIN_COLOR), roughness: 0.72, metalness: 0, side: DoubleSide });
  const root = new Group();
  scene.add(root);
  const brushedMetalTex = createBrushedMetalTexture();
  const pedestalMat = new MeshStandardMaterial({
    map: brushedMetalTex, color: 0xe8ecf2, metalness: 0.4, roughness: 0.3,
  });
  const pedestalMesh = new Mesh(new CylinderGeometry(0.408, 0.420, PEDESTAL_HEIGHT, 72), pedestalMat);
  pedestalMesh.position.y = -PEDESTAL_HEIGHT * 0.5;
  root.add(pedestalMesh);
  const figure = new Group();
  root.add(figure);
  const body = new Group();
  figure.add(body);
  const upperBody = new Group();
  upperBody.position.y = HIP_HEIGHT;
  body.add(upperBody);
  const torso = new Group();
  torso.position.y = -HIP_HEIGHT;
  upperBody.add(torso);

  addMesh(lathe(OUTLINES.torso), skin, torso, mesh => { mesh.scale.z = 0.6; });
  // Neck
  addMesh(new CylinderGeometry(0.045, 0.052, 0.12, 24), skin, torso, mesh => { mesh.position.y = 1.53; });
  const head = new Group();
  head.position.y = 1.58;
  // The head turns around the upright neck first, then it nods, then it tilts. In three.js that is the order Y, X, Z.
  head.rotation.order = 'YXZ';
  torso.add(head);
  addMesh(new SphereGeometry(0.105, 40, 28), skin, head, mesh => { mesh.position.y = 0.1; mesh.scale.set(0.9, 1.16, 1); });

  /**
   * Add one layer to a limb: its skin, a sleeve or a trouser leg. The layer covers the limb from the height `from`
   * (in the limb's outline) up to its top end. `grow` makes the layer wider, for clothes. Returns the new meshes.
   */
  function coverLimb(limb: Limb, material: MeshStandardMaterial, from = -Infinity, grow = 0): Mesh[] {
    const { outline, topHeight, jointHeight } = limb;
    // The outline is cut at the middle joint, and each piece goes into the group that turns it.
    // Inside a group, its joint is at height zero. So each piece moves down by the outline height of that joint.
    const meshes = [addMesh(lathe(outline, { from: Math.max(from, jointHeight), grow }), material, limb.upper, mesh => { mesh.position.y = -topHeight; })];
    if (from < jointHeight) {
      meshes.push(
        addMesh(lathe(outline, { from, to: jointHeight, grow }), material, limb.lower, mesh => { mesh.position.y = -jointHeight; }),
        // A ball at the joint closes the gap that opens between the two pieces when the joint bends.
        addMesh(new SphereGeometry(radiusAt(outline, jointHeight) + grow, 24, 16), material, limb.lower),
      );
    }
    return meshes;
  }

  /**
   * Build an arm or a leg with its skin. It hangs on `mount`, which must never be stretched (see LimbJoints in limbPose.ts).
   * `side` is +1 for the figure's left side and -1 for its right side. `sideOffset` and `y` say where the top joint sits in `mount`.
   */
  const createLimb = (
    name: LimbName, side: 1 | -1, mount: Object3D, outline: Outline, topHeight: number, jointHeight: number, sideOffset: number, y: number,
  ): Limb => {
    const upper = new Group();
    upper.position.set(side * sideOffset, y, 0);
    mount.add(upper);
    const lower = new Group();
    lower.position.y = jointHeight - topHeight;
    upper.add(lower);
    const limb: Limb = { name, upper, lower, outline, topHeight, jointHeight };
    coverLimb(limb, skin);
    return limb;
  };
  const createArm = (name: LimbName, side: 1 | -1): Limb => {
    // The arms hang on `upperBody`, so they lean and turn with it. Heights in `upperBody` are measured from the hips.
    const arm = createLimb(name, side, upperBody, OUTLINES.arm, 0, ELBOW_HEIGHT, SHOULDER_OFFSET, SHOULDER_HEIGHT - HIP_HEIGHT);
    // Hand
    addMesh(new SphereGeometry(0.04, 20, 16), skin, arm.lower, mesh => { mesh.position.y = HAND_HEIGHT - ELBOW_HEIGHT; mesh.scale.set(0.55, 1.5, 0.9); });
    return arm;
  };
  const createLeg = (name: LimbName, side: 1 | -1): Leg => {
    const leg = createLimb(name, side, body, OUTLINES.leg, HIP_HEIGHT, KNEE_HEIGHT, LEG_OFFSET, HIP_HEIGHT);
    const foot = new Group();
    foot.position.y = ANKLE_HEIGHT - KNEE_HEIGHT;
    leg.lower.add(foot);
    addMesh(new SphereGeometry(0.05, 20, 16), skin, foot, mesh => { mesh.position.set(0, 0.03 - ANKLE_HEIGHT, 0.055); mesh.scale.set(0.85, 0.55, 2.1); });
    return { ...leg, foot };
  };
  const arms = [createArm('leftArm', 1), createArm('rightArm', -1)];
  const leftLeg = createLeg('leftLeg', 1);
  const rightLeg = createLeg('rightLeg', -1);
  const legs = [leftLeg, rightLeg];
  levelOnPedestal(figure, measureSoles([leftLeg.foot, rightLeg.foot]));

  // A skirt and a coat hang from the hips and bend with the figure: see hangingCloth.ts.
  // They hang directly on `body`, which never turns.
  const clothWearer: ClothWearer = { body, upperBody, leftThigh: leftLeg.upper, rightThigh: rightLeg.upper, thighLength: THIGH_LENGTH };

  addMesh(
    new PlaneGeometry(1.5, 0.95),
    new MeshBasicMaterial({ map: createFloorShadowTexture(), transparent: true, depthWrite: false }),
    scene,
    mesh => { mesh.rotation.x = -Math.PI / 2; mesh.position.y = -PEDESTAL_HEIGHT + 0.001; },
  );

  // --- Clothes ---
  /** Build the shell meshes for one garment. They start invisible and fade in. */
  function wear(garment: Garment): WornGarment {
    const material = new MeshStandardMaterial({
      color: new Color(garment.color ?? FALLBACK_FABRIC_COLOR), roughness: 0.94, metalness: 0, side: DoubleSide, transparent: true, opacity: 0,
    });
    const meshes: Mesh[] = [];
    const put = (geometry: BufferGeometry, parent: Object3D, place?: (mesh: Mesh) => void) => meshes.push(addMesh(geometry, material, parent, place));
    /** Add a shape that hangs from the hips and bends with the figure. `depth` makes it flatter from front to back. */
    const hang = (shape: BufferGeometry, hanger: Object3D, depth: number) => {
      const cloth = createHangingCloth(shape, material);
      cloth.mesh.scale.z = depth;
      hanger.add(cloth.mesh);
      // The figure can be in any pose when it puts on a garment.
      bendHangingCloth(cloth, clothWearer);
      meshes.push(cloth.mesh);
      hangingCloths.push(cloth);
    };

    if (garment.category === 'bottoms') {
      // Waistband, then a skirt or two trouser legs.
      put(lathe(OUTLINES.torso, { from: 0.84, to: 1.02, grow: 0.011 }), torso, mesh => { mesh.scale.z = 0.6; });
      if (garment.cut === 'skirt') {
        hang(lathe(OUTLINES.skirt), body, 0.74);
      } else {
        const legFrom = garment.cut === 'short' ? 0.52 : 0.09;
        for (const leg of legs) meshes.push(...coverLimb(leg, material, legFrom, 0.014));
      }
    } else if (garment.category === 'outerwear') {
      hang(lathe(OUTLINES.coat, { from: garment.length === 'short' ? 0.86 : 0.6 }), body, 0.66);
      for (const arm of arms) meshes.push(...coverLimb(arm, material, -0.57, 0.026));
    } else {
      put(lathe(OUTLINES.torso, { from: 0.93, to: 1.47, grow: 0.016 }), torso, mesh => { mesh.scale.z = 0.6; });
      if (garment.sleeve !== 'none') {
        const sleeveFrom = garment.sleeve === 'short' ? -0.2 : -0.56;
        for (const arm of arms) meshes.push(...coverLimb(arm, material, sleeveFrom, 0.013));
      }
    }
    return { id: garment.id, color: garment.color, material, meshes };
  }

  // --- State that changes while the rig runs ---
  let rotation = 0;
  let rotationTarget = 0;
  let zoom = 1;
  let insetTop = 64;
  let insetBottom = 196;
  // `pose` is where the figure is now. It moves toward `poseTarget` a little on every screen refresh.
  let poseTarget = toRigPose(null);
  const pose = toRigPose(null);
  let fades: Fade[] = [];
  /** Every skirt and coat on the figure, also one that is still fading out. applyPose bends them. */
  let hangingCloths: HangingCloth[] = [];
  const worn: Partial<Record<Category, WornGarment>> = {};
  // Drawing a frame costs battery, so the loop only draws when something changed.
  let needsRender = true;
  let frameRequest = 0;
  let zoomTimer = 0;

  function setGarments(garments: Garment[]) {
    const wanted: Partial<Record<Category, Garment>> = {};
    for (const garment of garments) wanted[garment.category] = garment;

    // Fade out and then remove what is no longer worn, or has changed.
    for (const category of Object.keys(worn) as Category[]) {
      const current = worn[category]!;
      const next = wanted[category];
      if (next && next.id === current.id && next.color === current.color) continue;
      fades = fades.filter(fade => fade.material !== current.material);
      current.material.transparent = true;
      current.material.needsUpdate = true;
      fades.push({
        material: current.material, out: true, startedAt: performance.now(),
        onDone: () => {
          for (const mesh of current.meshes) { mesh.removeFromParent(); mesh.geometry.dispose(); }
          hangingCloths = hangingCloths.filter(cloth => !current.meshes.includes(cloth.mesh));
          current.material.dispose();
        },
      });
      delete worn[category];
    }

    // Fade in what is new.
    for (const category of Object.keys(wanted) as Category[]) {
      if (worn[category]) continue;
      const added = wear(wanted[category]!);
      worn[category] = added;
      fades.push({ material: added.material, out: false, startedAt: performance.now() });
    }
    needsRender = true;
  }

  /** Place the camera so the figure stands between the top bar and the dock. */
  function frameFigure() {
    const width = host.clientWidth;
    const height = host.clientHeight;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min((window.devicePixelRatio || 1) * zoom, 3));
    renderer.setSize(width, height, false);

    const freeHeightPx = Math.max(120, height - insetTop - insetBottom);
    const figureHeightPx = Math.min(freeHeightPx * 0.94, width * 2.6);
    const metresPerPx = BODY_HEIGHT_METRES / figureHeightPx;
    const viewHeightMetres = height * metresPerPx;
    const distance = viewHeightMetres / (2 * Math.tan((camera.fov * Math.PI) / 360));
    const cameraHeight = viewHeightMetres / 2 - (insetBottom + freeHeightPx * 0.03) * metresPerPx - PEDESTAL_HEIGHT;
    camera.position.set(0, cameraHeight, distance);
    camera.lookAt(0, cameraHeight, 0);
    camera.near = Math.max(0.5, distance - 3);
    camera.far = distance + 6;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    needsRender = true;
  }
  const resizeObserver = new ResizeObserver(frameFigure);
  resizeObserver.observe(host);
  frameFigure();

  /** Move the joints of the figure to where `pose` is now. */
  function applyPose() {
    upperBody.rotation.z = pose.lean;
    upperBody.rotation.y = pose.twist;
    // In three.js a positive turn around x moves the face down. A positive nod moves it up, so the sign changes.
    head.rotation.set(-pose.headNod, pose.headTurn, pose.headTilt);

    // The directions of a pose are relative to the standing figure.
    // Each limb needs them in the space of the group that it hangs on.
    for (const arm of arms) {
      const directions = seenFrom(upperBody, pose.limbs[arm.name], figure);
      keepArmOutsideTorso(directions, arm.upper.position, UPPER_ARM_LENGTH, FOREARM_LENGTH, TORSO_TUBE);
      pointLimb(arm, directions);
    }
    for (const leg of legs) {
      pointLimb(leg, seenFrom(body, pose.limbs[leg.name], figure));
      keepFootLevel(leg.foot, leg);
    }
    // A bent or spread leg does not reach as far down. The body comes down, so that the lower foot stays on the floor.
    const reach = footReach(pose.limbs.leftLeg, pose.limbs.rightLeg, THIGH_LENGTH, SHIN_LENGTH);
    body.position.y = reach - (THIGH_LENGTH + SHIN_LENGTH);
    // The skirt and the coat follow the new places of the upper body and the thighs.
    for (const cloth of hangingCloths) bendHangingCloth(cloth, clothWearer);
  }
  applyPose();

  /** Runs once per screen refresh: ease rotation, pose and fades toward their targets, then draw if needed. */
  function tick(now: number) {
    let changed = needsRender;
    needsRender = false;

    const rotationLeft = rotationTarget - rotation;
    if (Math.abs(rotationLeft) > 0.0004) { rotation += rotationLeft * 0.22; changed = true; }
    root.rotation.y = rotation;

    if (easePose(pose, poseTarget)) { applyPose(); changed = true; }

    if (fades.length) {
      changed = true;
      fades = fades.filter(fade => {
        const progress = Math.max(0, Math.min(1, (now - fade.startedAt) / FADE_MS));
        fade.material.opacity = fade.out ? 1 - progress : progress;
        if (progress < 1) return true;
        if (fade.out) fade.onDone?.();
        // A garment that is fully visible is drawn as solid, which sorts correctly against the body.
        else { fade.material.transparent = false; fade.material.needsUpdate = true; }
        return false;
      });
    }

    if (changed) renderer.render(scene, camera);
    frameRequest = requestAnimationFrame(tick);
  }
  frameRequest = requestAnimationFrame(tick);

  async function captureOutfit(signal: AbortSignal) {
    // Let the new clothes become opaque and the previous ones leave the scene.
    while (fades.length && !signal.aborted) {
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
    setRotation(degrees) { rotationTarget = (degrees * Math.PI) / 180; },
    setZoom(nextZoom) {
      zoom = nextZoom;
      // Zoom changes many times per second during a pinch. Wait until it settles before resizing the canvas.
      clearTimeout(zoomTimer);
      zoomTimer = window.setTimeout(frameFigure, 180);
    },
    setInsets(top, bottom) { insetTop = top; insetBottom = bottom; frameFigure(); },
    setPose(nextPose) { poseTarget = toRigPose(nextPose); },
    setGarments,
    captureOutfit,
    dispose() {
      cancelAnimationFrame(frameRequest);
      clearTimeout(zoomTimer);
      resizeObserver.disconnect();
      pedestalMesh.geometry.dispose();
      pedestalMat.dispose();
      brushedMetalTex.dispose();
      renderer.dispose();
      canvas.remove();
    },
  };
}
