// Placeholder avatar: a clay mannequin drawn with three.js. It exists so that rotate, zoom, try-on and live pose
// work before the real avatar pipeline does. This file has no React in it; MannequinAvatar.tsx connects it to the app.
//
// How the shapes are made: a "lathe" spins a 2D outline around the vertical axis, like clay on a potter's wheel.
// Each outline below is a list of [radius, height] points in metres. Clothes are slightly wider shells spun from
// the same outlines, in the fabric colour.

import {
  BufferGeometry, CanvasTexture, Color, CylinderGeometry, DirectionalLight, DoubleSide, Group, HemisphereLight, LatheGeometry,
  Mesh, MeshBasicMaterial, MeshStandardMaterial, Object3D, PerspectiveCamera, PlaneGeometry, Scene, SphereGeometry, SplineCurve,
  Vector2, WebGLRenderer,
} from 'three';
import type { Category, Garment, LivePose } from '../types';

type Outline = [radius: number, height: number][];

const OUTLINES: Record<'torso' | 'coat' | 'skirt' | 'arm' | 'leg', Outline> = {
  torso: [[0.02, 0.84], [0.15, 0.88], [0.175, 0.95], [0.135, 1.08], [0.165, 1.22], [0.185, 1.36], [0.13, 1.44], [0.06, 1.48], [0.05, 1.5]],
  coat: [[0.2, 0.6], [0.205, 0.8], [0.2, 0.95], [0.17, 1.08], [0.195, 1.22], [0.215, 1.36], [0.16, 1.44], [0.085, 1.485]],
  skirt: [[0.21, 0.5], [0.19, 0.8], [0.152, 1.0], [0.145, 1.03]],
  arm: [[0.004, -0.6], [0.028, -0.585], [0.03, -0.54], [0.04, -0.4], [0.038, -0.29], [0.048, -0.14], [0.052, -0.04], [0.045, 0.02], [0.004, 0.045]],
  leg: [[0.004, 0.03], [0.034, 0.05], [0.036, 0.1], [0.058, 0.33], [0.05, 0.47], [0.08, 0.72], [0.092, 0.86], [0.07, 0.93], [0.004, 0.96]],
};

const BODY_HEIGHT_METRES = 1.8;
const HIP_HEIGHT = 0.92;
const LEG_OFFSET = 0.088;
const SKIN_COLOR = '#B9ADA0';
const FALLBACK_FABRIC_COLOR = '#9C958B';
const FADE_MS = 520;
const REST_POSE: LivePose = { lean: 0, twist: 0, armL: 0, armR: 0, head: 0 };
// The arms never hang closer to the body than this angle (radians). Closer, they would cut into the hips and the clothes.
const ARM_REST_ANGLE = 0.1;
const POSE_KEYS = Object.keys(REST_POSE) as (keyof LivePose)[];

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
  /** Stop drawing and free the WebGL resources. Call it when the host element goes away. */
  dispose(): void;
}

/** Spin an outline into a 3D shape. `from` and `to` cut it by height. `grow` makes it wider, for clothes. */
function lathe(outline: Outline, options: { from?: number; to?: number; grow?: number } = {}): LatheGeometry {
  const { from = -Infinity, to = Infinity, grow = 0 } = options;
  const smooth = new SplineCurve(outline.map(([radius, height]) => new Vector2(radius, height))).getPoints(64);
  const points = smooth
    .filter(point => point.y >= from && point.y <= to)
    .map(point => new Vector2(Math.max(0.003, point.x + grow), point.y));
  return new LatheGeometry(points, 44);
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
  // `root` turns the whole figure. `upperBody` bends at the hips. `torso` moves back down by the hip height,
  // so everything inside it can use heights measured from the floor.
  const skin = new MeshStandardMaterial({ color: new Color(SKIN_COLOR), roughness: 0.72, metalness: 0, side: DoubleSide });
  const root = new Group();
  scene.add(root);
  const upperBody = new Group();
  upperBody.position.y = HIP_HEIGHT;
  root.add(upperBody);
  const torso = new Group();
  torso.position.y = -HIP_HEIGHT;
  upperBody.add(torso);

  addMesh(lathe(OUTLINES.torso), skin, torso, mesh => { mesh.scale.z = 0.6; });
  // Neck
  addMesh(new CylinderGeometry(0.045, 0.052, 0.12, 24), skin, torso, mesh => { mesh.position.y = 1.53; });
  const head = new Group();
  head.position.y = 1.58;
  torso.add(head);
  addMesh(new SphereGeometry(0.105, 40, 28), skin, head, mesh => { mesh.position.y = 0.1; mesh.scale.set(0.9, 1.16, 1); });

  const createArm = (side: 1 | -1) => {
    const arm = new Group();
    arm.position.set(side * 0.205, 1.385, 0);
    torso.add(arm);
    addMesh(lathe(OUTLINES.arm), skin, arm);
    // Hand
    addMesh(new SphereGeometry(0.04, 20, 16), skin, arm, mesh => { mesh.position.y = -0.64; mesh.scale.set(0.55, 1.5, 0.9); });
    return arm;
  };
  const leftArm = createArm(1);
  const rightArm = createArm(-1);

  for (const side of [-1, 1]) {
    addMesh(lathe(OUTLINES.leg), skin, root, mesh => { mesh.position.x = side * LEG_OFFSET; });
    // Foot
    addMesh(new SphereGeometry(0.05, 20, 16), skin, root, mesh => { mesh.position.set(side * LEG_OFFSET, 0.03, 0.055); mesh.scale.set(0.85, 0.55, 2.1); });
  }

  addMesh(
    new PlaneGeometry(1.5, 0.95),
    new MeshBasicMaterial({ map: createFloorShadowTexture(), transparent: true, depthWrite: false }),
    scene,
    mesh => { mesh.rotation.x = -Math.PI / 2; mesh.position.y = 0.001; },
  );

  // --- Clothes ---
  /** Build the shell meshes for one garment. They start invisible and fade in. */
  function wear(garment: Garment): WornGarment {
    const material = new MeshStandardMaterial({
      color: new Color(garment.color ?? FALLBACK_FABRIC_COLOR), roughness: 0.94, metalness: 0, side: DoubleSide, transparent: true, opacity: 0,
    });
    const meshes: Mesh[] = [];
    const put = (geometry: BufferGeometry, parent: Object3D, place?: (mesh: Mesh) => void) => meshes.push(addMesh(geometry, material, parent, place));

    if (garment.category === 'bottoms') {
      // Waistband, then a skirt or two trouser legs.
      put(lathe(OUTLINES.torso, { from: 0.84, to: 1.02, grow: 0.011 }), torso, mesh => { mesh.scale.z = 0.6; });
      if (garment.cut === 'skirt') {
        put(lathe(OUTLINES.skirt), root, mesh => { mesh.scale.z = 0.74; });
      } else {
        const legFrom = garment.cut === 'short' ? 0.52 : 0.09;
        for (const side of [-1, 1]) put(lathe(OUTLINES.leg, { from: legFrom, grow: 0.014 }), root, mesh => { mesh.position.x = side * LEG_OFFSET; });
      }
    } else if (garment.category === 'outerwear') {
      put(lathe(OUTLINES.coat, { from: garment.length === 'short' ? 0.86 : 0.6 }), torso, mesh => { mesh.scale.z = 0.66; });
      for (const arm of [leftArm, rightArm]) put(lathe(OUTLINES.arm, { from: -0.57, grow: 0.026 }), arm);
    } else {
      put(lathe(OUTLINES.torso, { from: 0.93, to: 1.47, grow: 0.016 }), torso, mesh => { mesh.scale.z = 0.6; });
      if (garment.sleeve !== 'none') {
        const sleeveFrom = garment.sleeve === 'short' ? -0.2 : -0.56;
        for (const arm of [leftArm, rightArm]) put(lathe(OUTLINES.arm, { from: sleeveFrom, grow: 0.013 }), arm);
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
  let poseTarget: LivePose | null = null;
  const pose: LivePose = { ...REST_POSE };
  let fades: Fade[] = [];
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
    const cameraHeight = viewHeightMetres / 2 - (insetBottom + freeHeightPx * 0.03) * metresPerPx;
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

  /** Runs once per screen refresh: ease rotation, pose and fades toward their targets, then draw if needed. */
  function tick(now: number) {
    let changed = needsRender;
    needsRender = false;

    const rotationLeft = rotationTarget - rotation;
    if (Math.abs(rotationLeft) > 0.0004) { rotation += rotationLeft * 0.22; changed = true; }
    root.rotation.y = rotation;

    const target = poseTarget ?? REST_POSE;
    for (const key of POSE_KEYS) {
      const left = target[key] - pose[key];
      if (Math.abs(left) > 0.0004) { pose[key] += left * 0.16; changed = true; }
    }
    upperBody.rotation.z = pose.lean;
    upperBody.rotation.y = pose.twist;
    head.rotation.z = pose.head;
    leftArm.rotation.z = Math.max(ARM_REST_ANGLE, pose.armL);
    rightArm.rotation.z = -Math.max(ARM_REST_ANGLE, pose.armR);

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

  return {
    setRotation(degrees) { rotationTarget = (degrees * Math.PI) / 180; },
    setZoom(nextZoom) {
      zoom = nextZoom;
      // Zoom changes many times per second during a pinch. Wait until it settles before resizing the canvas.
      clearTimeout(zoomTimer);
      zoomTimer = window.setTimeout(frameFigure, 180);
    },
    setInsets(top, bottom) { insetTop = top; insetBottom = bottom; frameFigure(); },
    setPose(nextPose) { poseTarget = nextPose; },
    setGarments,
    dispose() {
      cancelAnimationFrame(frameRequest);
      clearTimeout(zoomTimer);
      resizeObserver.disconnect();
      renderer.dispose();
      canvas.remove();
    },
  };
}
