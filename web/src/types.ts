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
 * One frame of body tracking while Live movement is on. All values are angles in radians.
 * This is the shape of the mock stream. The real pose backend may change it.
 */
export interface LivePose {
  lean: number;
  twist: number;
  armL: number;
  armR: number;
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
