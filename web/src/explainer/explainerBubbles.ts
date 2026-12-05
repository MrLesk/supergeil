// The texts of the explainer bubbles.
//
// An explainer bubble is a small black speech bubble with an arrow. It tells the audience of the demo what the app
// is doing right now, and with which model or tool. Bubbles come and go by themselves: see useExplainer.ts.
//
// This file is the only place for these texts. Every text must say what the code really does today.
// When a step changes (another model, another technique), change its text here in the same commit.
// The comment above each group says where its facts come from.

/**
 * Where a bubble appears. The CSS does the placing: see "Explainer bubbles" in styles/product.css.
 * - build: above the status lines that show in the middle of the mirror while an avatar is built.
 * - avatar: beside the avatar's head.
 * - wardrobe: above the wardrobe dock.
 */
export type BubblePlace = 'build' | 'avatar' | 'wardrobe';

export interface ExplainerBubbleText {
  /** A few words in bold: what is happening, or what is ready. */
  title: string;
  /** One to three short sentences: which model or tool does the work, and how. */
  text: string;
  place: BubblePlace;
  /**
   * step: the work is still running. The bubble stays until the next bubble replaces it.
   * result: the work is done. The bubble leaves by itself after a while.
   */
  kind: 'step' | 'result';
}

export const EXPLAINER_BUBBLES = {
  // --- Head build. The steps, models and tools are in head_worker/service.py (execute_head_job). ---
  headNormalize: {
    title: 'Normalizing your photos',
    text: 'The GPT image API redraws each photo as a studio headshot: flat light, no background. It is told to keep your face exactly as it is.',
    place: 'build',
    kind: 'step',
  },
  // Studio.tsx shows the normalized photos in this bubble, between the title and the text.
  headShape: {
    title: 'Your photos are normalized',
    text: 'This is how they look. Hunyuan3D-2mini Turbo now turns the front one into a 3D mesh, on this Mac. The GPT image API draws the views that are missing: both sides and the back.',
    place: 'build',
    kind: 'step',
  },
  headUnwrap: {
    title: 'Unwrapping the mesh',
    text: 'Blender cleans the mesh and unfolds its surface into a flat map (a UV map). The texture is painted on this map.',
    place: 'build',
    kind: 'step',
  },
  headPaint: {
    title: 'Painting the texture',
    text: 'All six pictures are projected onto the mesh and blended into one 4K texture: colour, fine relief and shine (PBR maps).',
    place: 'build',
    kind: 'step',
  },
  // The viewer is in avatar/mannequinRig.ts (setHead).
  headReady: {
    title: 'Head ready',
    text: 'The head is a GLB model, drawn with three.js. The mannequin takes its skin colour from the neck.',
    place: 'avatar',
    kind: 'result',
  },

  // --- Body. The sizing is in avatar/mannequinRig.ts (setBodyProfile). No code reads the body photo yet. ---
  bodySized: {
    title: 'Body sized',
    text: 'The mannequin gets wider or slimmer from your height, weight and gender. The body photo is not used yet.',
    place: 'avatar',
    kind: 'result',
  },

  // --- Clothes. Only the naming is real: server/src/garmentLabels.ts. addClothes in studio/Studio.tsx starts it, ---
  // --- and only for signed-in users. The rest is simulated while USE_MOCK_API in services/api.ts is true ---
  // --- (batchUploadClothes). Write new texts when the real clothes pipeline exists. ---
  clothesNaming: {
    title: 'Naming your clothes',
    text: 'An OpenAI vision model looks at each photo. It writes the name, a short description, the category and the tags. Voice control finds a garment by these words.',
    place: 'wardrobe',
    kind: 'step',
  },
  // For the demo studio: nobody is signed in there, so no photo goes to a model.
  clothesSimulated: {
    title: 'Preparing your clothes',
    text: 'Simulated in the demo studio. No model reads the photo: the tile only waits a few seconds. After sign-in, an OpenAI vision model names each photo.',
    place: 'wardrobe',
    kind: 'step',
  },
  // The mannequin's clothes are simple shapes: avatar/mannequinRig.ts. Their colour comes from sampleColor in services/api.ts.
  clothesReady: {
    title: 'Clothes ready',
    text: 'Tap a garment to put it on. The mannequin then wears a simple shape in the average colour of the photo. Fitting the real garment in 3D is not built yet.',
    place: 'wardrobe',
    kind: 'result',
  },
} satisfies Record<string, ExplainerBubbleText>;

export type BubbleId = keyof typeof EXPLAINER_BUBBLES;

/**
 * The bubbles of the head build, in the order of the step numbers that the head worker reports
 * (head_worker/service.py). The status lines on the mirror use the same numbers: BUILD_STATUS_LINES in
 * components/mirror/MirrorViewport.tsx. A new step in the worker needs a new entry here and there.
 */
const HEAD_BUILD_STEP_BUBBLES: BubbleId[] = ['headNormalize', 'headShape', 'headUnwrap', 'headPaint'];

/** The bubble that explains the given step of the head build. Null for a step number this file does not know. */
export function bubbleForHeadBuildStep(step: number): BubbleId | null {
  return HEAD_BUILD_STEP_BUBBLES[step] ?? null;
}
