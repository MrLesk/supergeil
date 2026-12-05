// Shared data shapes of the fitting mirror.

/** The studio paper behind the avatar. The CSS switches colours through the `data-mood` attribute. */
export type Mood = 'street' | 'club' | 'gala';

/** The avatar wears at most one garment per category. Outerwear goes over tops. */
export type Category = 'tops' | 'outerwear' | 'bottoms';

export type Filter = 'all' | Category;

/** Where the wardrobe dock sits. See useStageLayout in studio/layout.ts. */
export type Layout = 'portrait' | 'landscape' | 'side';

export interface Garment {
  id: string;
  /** Shown as tooltip and read by screen readers. Never drawn on the tile. */
  name: string;
  /**
   * The garment in plain words: colour and type, for example "blue jeans". Voice control finds the garment the user
   * asks for by this text (src/voice/outfitQuestions.ts). Without it, voice control only has the name.
   */
  description?: string;
  category: Category;
  /** 'processing' while an uploaded photo is still in the queue. */
  status: 'ready' | 'processing';
  /** Cutout image. Without it the tile shows a chip in the fabric colour. */
  src?: string;
  /** Fabric colour (any CSS colour). */
  color?: string;
  /** Fitted 3D mesh from the backend. Not used until the real avatar viewer exists. */
  meshUrl?: string;
  // Shape hints for the placeholder mannequin only (avatar/mannequinRig.ts).
  sleeve?: 'long' | 'short' | 'none';
  length?: 'long' | 'short';
  cut?: 'trouser' | 'short' | 'skirt';
}

/** The id of the worn garment per category, or null when nothing is worn there. */
export type Outfit = Record<Category, string | null>;

/**
 * One frame of body tracking while Live movement is on. All values are angles in radians. Zero is the rest pose.
 * src/pose/ measures them from the webcam, and the avatar applies them.
 *
 * The avatar is the user's mirror image and faces the viewer. So the avatar's left arm is on the right side of
 * the screen, and it follows the user's right arm.
 */
export interface LivePose {
  /** The upper body tilts sideways. Positive: toward the left side of the screen. */
  lean: number;
  /** The upper body turns. Positive: toward the right side of the screen. */
  twist: number;
  /** The avatar's left arm (right side of the screen) rises to the side. 0: it hangs down. PI: it points straight up. */
  armL: number;
  /** The avatar's right arm (left side of the screen) rises to the side. 0: it hangs down. PI: it points straight up. */
  armR: number;
  /** The head tilts sideways, on top of the lean. Positive: toward the left side of the screen. */
  head: number;
}

/** A picked or captured photo: the file to upload and a local URL to preview it. */
export interface Photo {
  file: File;
  url: string;
}

export type FaceAngle = 'front' | 'left' | 'right';

/** The face photos picked so far. A missing angle is simply not in the object. */
export type FacePhotos = Partial<Record<FaceAngle, Photo>>;

/** The files sent to the backend to build an avatar. Every photo is optional. */
export interface AvatarFiles {
  face: Partial<Record<FaceAngle, File>>;
  body?: File;
}
