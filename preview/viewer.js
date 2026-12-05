import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const form = document.querySelector('#photos');
const slots = [...form.querySelectorAll('input[type="file"]')];
const generate = document.querySelector('#generate');
const faceOnly = document.querySelector('#face-only');
const normalize = document.querySelector('#normalize');
const normalizerStatus = document.querySelector('#normalizer-status');
const review = document.querySelector('#normalization-review');
const useNormalized = document.querySelector('#use-normalized');
const comparisons = document.querySelector('#photo-comparisons');
const status = document.querySelector('#status');
const empty = document.querySelector('#empty');
const stage = document.querySelector('#stage');
const resultTitle = document.querySelector('#result-title');
const download = document.querySelector('#download');
const modelStatus = document.querySelector('#model-status');
const modelLink = document.querySelector('#model-link');
const reset = document.querySelector('#reset');
const normalizedPhotos = new Map();
const localHeaders = { 'X-Supergeil-Local': 'preview' };

let ready = {};
let busy = false;
let modelUrl;
let viewer;

function updateButtons() {
  const missingFront = !slots[0].files.length;
  generate.disabled = busy || missingFront || !(ready.mediapipe && ready.flame && ready.mapping);
  faceOnly.disabled = busy || missingFront || !ready.mediapipe;
  normalize.disabled = busy || missingFront || !(ready.mediapipe && ready.normalization)
    || !slots.some((slot) => slot.files.length && !normalizedPhotos.has(slot));
  for (const slot of slots) slot.disabled = busy;
  useNormalized.disabled = busy;
}

async function checkModels() {
  try {
    const response = await fetch('/api/status', { cache: 'no-store' });
    if (!response.ok) throw new Error('Model status unavailable');
    ready = await response.json();
    modelLink.hidden = ready.flame;
    if (!ready.mediapipe || !ready.mapping) {
      modelStatus.textContent = 'Local model files are missing. See setup in the README.';
    } else if (ready.flame) {
      modelStatus.textContent = 'MediaPipe and FLAME 2023 Open are available.';
    } else {
      modelStatus.textContent = 'Download FLAME2023Open.zip to Downloads to enable the full head. The front-face preview is available now.';
    }
  } catch {
    ready = {};
    modelStatus.textContent = 'Could not reach the local preview server.';
  }
  normalizerStatus.hidden = ready.normalization;
  normalizerStatus.textContent = 'Local image editor setup is in the README.';
  updateButtons();
}

function renderComparisons() {
  review.hidden = normalizedPhotos.size === 0;
  comparisons.replaceChildren();
  for (const slot of slots) {
    const result = normalizedPhotos.get(slot);
    if (!result) continue;
    const card = document.createElement('section');
    card.className = 'photo-comparison';
    const heading = document.createElement('h3');
    heading.textContent = slot.closest('.photo').querySelector('strong').textContent;
    const pair = document.createElement('div');
    for (const [label, url] of [['Original', result.original], ['Normalized', result.url]]) {
      const figure = document.createElement('figure');
      const image = new Image();
      image.src = url;
      image.alt = `${label} ${heading.textContent.toLowerCase()} portrait`;
      const caption = document.createElement('figcaption');
      caption.textContent = label;
      figure.append(image, caption);
      pair.append(figure);
    }
    card.append(heading, pair);
    comparisons.append(card);
  }
}

for (const input of slots) {
  input.addEventListener('change', () => {
    const previous = normalizedPhotos.get(input);
    if (previous) {
      URL.revokeObjectURL(previous.url);
      normalizedPhotos.delete(input);
      renderComparisons();
    }
    const label = input.closest('.photo');
    const thumb = label.querySelector('.thumbnail');
    const filename = label.querySelector('small');
    const file = input.files[0];
    thumb.textContent = '+';
    filename.textContent = file?.name ?? (input.required ? 'Required' : 'Optional');
    if (file) {
      const image = new Image();
      const previewUrl = URL.createObjectURL(file);
      image.alt = '';
      image.onload = () => URL.revokeObjectURL(previewUrl);
      image.onerror = () => {
        URL.revokeObjectURL(previewUrl);
        if (image.parentNode === thumb) thumb.textContent = '✓';
      };
      image.src = previewUrl;
      thumb.replaceChildren(image);
    }
    updateButtons();
  });
}

async function normalizeSelected() {
  const pending = slots.filter((slot) => slot.files.length && !normalizedPhotos.has(slot));
  if (busy || !pending.length) return;
  busy = true;
  updateButtons();
  status.dataset.error = 'false';
  const errors = [];
  for (const [index, slot] of pending.entries()) {
    const label = slot.closest('.photo').querySelector('strong').textContent;
    status.textContent = `Normalizing ${label.toLowerCase()} lighting (${index + 1} of ${pending.length})…`;
    const body = new FormData();
    body.append('photo', slot.files[0]);
    try {
      const response = await fetch('/api/normalize', { method: 'POST', headers: localHeaders, body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || 'The editor could not finish this photo.');
      const bytes = Uint8Array.from(atob(payload.normalized), (byte) => byte.charCodeAt(0));
      const blob = new Blob([bytes], { type: 'image/png' });
      normalizedPhotos.set(slot, {
        blob,
        url: URL.createObjectURL(blob),
        original: `data:image/jpeg;base64,${payload.original}`,
      });
      renderComparisons();
    } catch (error) {
      errors.push(`${label}: ${error.message}`);
    }
  }
  busy = false;
  if (errors.length) {
    status.dataset.error = 'true';
    status.textContent = errors.join(' ');
  } else {
    status.textContent = 'Lighting normalized. Compare the photos before generating the head.';
  }
  updateButtons();
}

function createViewer() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute('aria-label', 'Interactive 3D model. Arrow keys pan the view.');
  stage.prepend(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.001, 50);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.listenToKeyEvents(renderer.domElement);
  const key = new THREE.DirectionalLight('#fff2e4', 1.65);
  key.position.set(1, 2, 4);
  const fill = new THREE.DirectionalLight('#d8e6ff', 0.75);
  fill.position.set(-2, 0.5, 2);
  scene.add(new THREE.HemisphereLight('#fff7ee', '#9298b2', 1.35), key, fill);

  const resize = new ResizeObserver(() => {
    camera.aspect = stage.clientWidth / stage.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stage.clientWidth, stage.clientHeight, false);
  });
  resize.observe(stage);
  renderer.setAnimationLoop(() => {
    orbit.update();
    renderer.render(scene, camera);
  });
  reset.addEventListener('click', () => orbit.reset());

  let current;
  return {
    show(model) {
      if (current) {
        scene.remove(current);
        current.traverse((node) => {
          if (!node.isMesh) return;
          node.geometry.dispose();
          for (const material of [node.material].flat()) {
            material.map?.dispose();
            material.dispose();
          }
        });
      }
      current = model;
      scene.add(model);
      const bounds = new THREE.Box3().setFromObject(model);
      const center = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      const distance = Math.max(size.y, size.x) * 2.45;
      orbit.target.copy(center);
      orbit.minDistance = distance * 0.35;
      orbit.maxDistance = distance * 3.5;
      camera.position.set(center.x, center.y, center.z + distance);
      orbit.update();
      orbit.saveState();
    },
  };
}

async function build(mode) {
  const selected = (mode === 'flame' ? slots : [slots[0]]).filter((slot) => slot.files.length);
  if (busy || !selected.length) return;
  busy = true;
  updateButtons();
  status.dataset.error = 'false';
  status.textContent = mode === 'flame' ? 'Fitting the head and baking the texture…' : 'Reading the front photo…';
  const body = new FormData();
  body.set('mode', mode);
  let usesNormalized = false;
  for (const [index, slot] of selected.entries()) {
    body.append('photo', slot.files[0]);
    const texture = normalizedPhotos.get(slot);
    if (texture && useNormalized.checked) {
      body.append(`texture-${index}`, texture.blob, `${slot.id}-normalized.png`);
      usesNormalized = true;
    }
  }
  try {
    const response = await fetch('/api/head', { method: 'POST', headers: localHeaders, body });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.error || 'The preview server could not process these photos. Check its terminal output.');
    }
    const blob = await response.blob();
    const previousUrl = modelUrl;
    modelUrl = URL.createObjectURL(blob);
    download.href = modelUrl;
    download.download = mode === 'flame' ? 'supergeil-head.glb' : 'supergeil-face-surface.glb';
    download.hidden = false;
    if (previousUrl) URL.revokeObjectURL(previousUrl);
    resultTitle.textContent = mode === 'flame' ? 'FLAME head' : 'MediaPipe face surface';
    try {
      viewer ??= createViewer();
      const { scene } = await new GLTFLoader().parseAsync(await blob.arrayBuffer(), '');
      viewer.show(scene);
      empty.hidden = true;
      reset.disabled = false;
      status.textContent = usesNormalized ? 'Preview ready with normalized lighting.'
        : mode === 'flame' ? 'Head ready.' : 'Front-face surface ready.';
    } catch (error) {
      console.error(error);
      status.textContent = 'GLB ready. The browser could not display it here.';
    }
  } catch (error) {
    status.dataset.error = 'true';
    status.textContent = error.message;
  } finally {
    busy = false;
    updateButtons();
  }
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  build('flame');
});
faceOnly.addEventListener('click', () => build('face'));
normalize.addEventListener('click', normalizeSelected);
window.addEventListener('focus', checkModels);
setInterval(() => { if ((!ready.flame || !ready.normalization) && !busy) checkModels(); }, 5000);
checkModels();
