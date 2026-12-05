// Shows one Gaussian splat file and lets you rotate it with the mouse.
//
// The file must use the "viewer coordinates" that our Python scripts write:
// metres, head centre at (0, 0, 0), y points up, the face looks along +z.
//
// Options go after the # in the address, for example:
//   index.html#file=/outputs/head.ply&yaw=30&pitch=5
//
//   file      path of the .ply file, as served by the local web server
//   yaw       angle of the camera around the head, in degrees (0 = front)
//   pitch     angle of the camera above the head, in degrees
//   distance  distance of the camera from the head centre, in metres
//   fov       view angle of the camera in degrees; a small value zooms in
//   bg        background colour as six hex digits, for example 808080
//   info      0 hides the text box in the corner
//
// When you change the options in the address bar, the page updates without a reload.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const DEFAULT_OPTIONS = {
  file: "/outputs/head.ply",
  yaw: "0",
  pitch: "0",
  distance: "1.1",
  // A narrow view angle looks like a portrait lens and avoids a "fish-eye" face.
  fov: "20",
  bg: "1b1b1d",
  info: "1",
};

const info = document.getElementById("info");

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(20, window.innerWidth / window.innerHeight, 0.01, 100);

// Spark needs the WebGL renderer. It does not work with the WebGPU renderer of three.js.
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

// SparkRenderer draws all splats of the scene. It must be part of the scene.
scene.add(new SparkRenderer({ renderer }));

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

let head = null;
let shownFile = null;

applyOptions();
window.addEventListener("hashchange", applyOptions);
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

function readOptions() {
  const fromAddress = Object.fromEntries(new URLSearchParams(window.location.hash.slice(1)));
  return { ...DEFAULT_OPTIONS, ...fromAddress };
}

function applyOptions() {
  const options = readOptions();
  scene.background = new THREE.Color(`#${options.bg}`);
  info.style.display = options.info === "0" ? "none" : "block";

  camera.fov = Number(options.fov);
  camera.updateProjectionMatrix();
  camera.position.copy(
    cameraPositionFromAngles(Number(options.yaw), Number(options.pitch), Number(options.distance)),
  );
  controls.target.set(0, 0, 0);
  controls.update();

  if (options.file !== shownFile) {
    showFile(options.file);
  }
}

function showFile(file) {
  if (head) {
    scene.remove(head);
    head.dispose();
  }
  shownFile = file;
  // Other tools (for example a screenshot script) can wait for this marker.
  document.body.dataset.ready = "false";
  info.textContent = `Loading ${file}…`;

  const loadStart = performance.now();
  const newHead = new SplatMesh({ url: file });
  head = newHead;
  scene.add(newHead);
  newHead.initialized
    .then(() => {
      const seconds = ((performance.now() - loadStart) / 1000).toFixed(1);
      const count = newHead.packedSplats.numSplats.toLocaleString("en");
      info.textContent = `${file} · ${count} Gaussians · loaded in ${seconds} s · drag to rotate`;
      document.body.dataset.ready = "true";
    })
    .catch((error) => {
      info.textContent = `Could not load ${file}: ${error.message}`;
    });
}

// yaw 0 and pitch 0 put the camera in front of the face, on the +z axis.
function cameraPositionFromAngles(yawDegrees, pitchDegrees, radius) {
  const yaw = THREE.MathUtils.degToRad(yawDegrees);
  const pitch = THREE.MathUtils.degToRad(pitchDegrees);
  return new THREE.Vector3(
    radius * Math.cos(pitch) * Math.sin(yaw),
    radius * Math.sin(pitch),
    radius * Math.cos(pitch) * Math.cos(yaw),
  );
}
