// Draws the head from several fixed angles next to each other, as one picture.
// Use it to compare two results quickly, or to check a head from all sides at once.
//
// Options go after the # in the address, for example:
//   contact_sheet.html#file=/outputs/head.ply&yaws=-90,-45,0,45,90&pitch=0
//
//   file      path of the .ply file, as served by the local web server
//   yaws      camera angles around the head in degrees, separated by commas (0 = front)
//   pitch     camera angle above the head, in degrees (the same for every picture)
//   distance  distance of the camera from the head centre, in metres
//   fov       view angle of the camera in degrees; a small value zooms in
//   bg        background colour as six hex digits
//   tile      width of one picture in pixels (the height is 1.25 times the width)
//
// The file must use the same "viewer coordinates" as viewer.js.

import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const DEFAULT_OPTIONS = {
  file: "/outputs/head.ply",
  yaws: "-90,-60,-30,0,30,60,90",
  pitch: "0",
  distance: "1.1",
  // A narrow view angle looks like a portrait lens and avoids a "fish-eye" face.
  fov: "20",
  bg: "1b1b1d",
  tile: "320",
};
const TILE_HEIGHT_PER_WIDTH = 1.25;
// Spark sorts the Gaussians from back to front in the background after the camera moves.
// We wait until the sorting is finished, but never longer than this.
const MAX_SORT_WAIT_MS = 4000;

const options = {
  ...DEFAULT_OPTIONS,
  ...Object.fromEntries(new URLSearchParams(window.location.hash.slice(1))),
};
const yaws = options.yaws.split(",").map(Number);
const tileWidth = Number(options.tile);
const tileHeight = Math.round(tileWidth * TILE_HEIGHT_PER_WIDTH);

const info = document.getElementById("info");
const sheet = document.getElementById("sheet");
sheet.width = tileWidth * yaws.length;
sheet.height = tileHeight;
const sheetContext = sheet.getContext("2d");

const scene = new THREE.Scene();
scene.background = new THREE.Color(`#${options.bg}`);
const camera = new THREE.PerspectiveCamera(Number(options.fov), tileWidth / tileHeight, 0.01, 100);

// preserveDrawingBuffer keeps the finished picture so we can copy it into the sheet.
const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true });
renderer.setSize(tileWidth, tileHeight);
const spark = new SparkRenderer({ renderer });
scene.add(spark);

const head = new SplatMesh({ url: options.file });
scene.add(head);

drawSheet().catch((error) => {
  info.textContent = `Could not draw ${options.file}: ${error.message}`;
});

async function drawSheet() {
  await head.initialized;
  for (const [index, yaw] of yaws.entries()) {
    placeCamera(yaw, Number(options.pitch), Number(options.distance));
    await renderWhenSorted();
    sheetContext.drawImage(renderer.domElement, index * tileWidth, 0, tileWidth, tileHeight);
  }
  info.textContent = `${options.file} · yaw ${options.yaws} · pitch ${options.pitch}`;
  // Other tools (for example a screenshot script) can wait for this marker.
  document.body.dataset.ready = "true";
}

// yaw 0 and pitch 0 put the camera in front of the face, on the +z axis.
function placeCamera(yawDegrees, pitchDegrees, radius) {
  const yaw = THREE.MathUtils.degToRad(yawDegrees);
  const pitch = THREE.MathUtils.degToRad(pitchDegrees);
  camera.position.set(
    radius * Math.cos(pitch) * Math.sin(yaw),
    radius * Math.sin(pitch),
    radius * Math.cos(pitch) * Math.cos(yaw),
  );
  camera.lookAt(0, 0, 0);
}

async function renderWhenSorted() {
  const waitStart = performance.now();
  // The first render tells Spark where the camera is now. That starts a new sort.
  renderer.render(scene, camera);
  await sleep(100);
  while ((spark.sorting || spark.sortDirty) && performance.now() - waitStart < MAX_SORT_WAIT_MS) {
    renderer.render(scene, camera);
    await sleep(50);
  }
  renderer.render(scene, camera);
}

function sleep(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}
