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
    text: 'The head is a GLB model with a 4K texture, drawn with three.js. The mannequin takes its skin colour from the face.',
    place: 'avatar',
    kind: 'result',
  },

  // --- Body. The sizing is in avatar/mannequinRig.ts (setBodyProfile). No code reads the body photo yet. ---
  bodySized: {
    title: 'Body sized',
    text: 'Your gender picks the male or the female mannequin. Your height and weight make it wider or slimmer. The body photo is not used yet.',
    place: 'avatar',
    kind: 'result',
  },

  // --- Clothes. The naming is in server/src/garmentLabels.ts, only for signed-in users. The 3D garment is built ---
  // --- by head_worker/garment_pipeline.py, which server/src/garment3dRoutes.ts starts for every upload. A photo ---
  // --- that is not a clean cutout yet goes to the GPT image API first (normalize_clothing_cutout_if_needed). ---
  // --- The steps of an upload, and when each bubble comes, are in addClothes (studio/Studio.tsx). ---
  // Step 1, shown when the upload starts.
  clothesNormalizing: {
    title: 'Normalizing the photos',
    text: 'The GPT image API redraws each photo as a clean cutout: only the garment, with no background. A photo that is a clean cutout already skips this.',
    place: 'wardrobe',
    kind: 'step',
  },
  // Step 2, shown when the first cutout is there. Studio.tsx shows that cutout in the bubble, between the title and
  // the text. For a signed-in user: the 3D build and the naming start together, and both read the cutout.
  clothesShapingAndNaming: {
    title: 'Photo normalized',
    text: 'This is the clean cutout. Two things now run at the same time: Hunyuan3D-2mini Turbo shapes it into a 3D mesh on this Mac, and an OpenAI vision model names and tags it for voice control.',
    place: 'wardrobe',
    kind: 'step',
  },
  // Step 2 for the demo studio: nobody is signed in there, so no garment is named. The 3D garment is built in the same way.
  clothesShapingOnly: {
    title: 'Photo normalized',
    text: 'This is the clean cutout. Hunyuan3D-2mini Turbo now shapes it into a 3D mesh, on this Mac. Sign in so an OpenAI vision model names and tags it at the same time.',
    place: 'wardrobe',
    kind: 'step',
  },
  // The 3D garments are rigged to the mannequin skeleton in avatar/mannequinRig.ts.
  clothesReady: {
    title: '3D clothes ready',
    text: 'Tap a garment to put it on. Each piece is a 4K PBR 3D mesh fitted over the mannequin and rigged to follow its pose.',
    place: 'wardrobe',
    kind: 'result',
  },
  // Shown in place of "3D clothes ready" when a build of the upload failed, for example because the local server
  // or its worker does not run. Such a garment is a simple shape (batchUploadClothes in services/api.ts).
  clothesBuildFailed: {
    title: '3D build failed',
    text: 'The local server could not build a 3D garment from a photo. That garment is a simple shape in the colour of the photo. Check that the server and its worker run, then upload the photo again.',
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
