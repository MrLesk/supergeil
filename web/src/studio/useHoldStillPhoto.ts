import { useEffect, useRef, useState } from 'react';
import type { Photo } from '../types';

/** After a photo, the check mark stays this long. Then the guide hands the photo over. */
const CHECK_MARK_MS = 900;

/**
 * The part that the two webcam guides share: GuidedFaceCapture.tsx and GuidedBodyCapture.tsx.
 * It waits until the user holds still in the right pose, and it runs the short pause with the check mark
 * after a photo.
 *
 * `Reading` is the guide's measurement of one camera picture: a FaceReading or a BodyReading.
 * `holdMs`: the pose must be right and the user still for this long, in milliseconds.
 * `isStill`: answers true when the user barely moved between two measurements.
 *
 * A guide does this for every camera picture:
 * 1. Nothing, while isPaused() answers true.
 * 2. It calls hasHeldStill(). When the answer is true, it takes the photo and passes it to showPhotoTaken().
 */
export function useHoldStillPhoto<Reading>(holdMs: number, isStill: (before: Reading, now: Reading) => boolean) {
  // What the screen shows.
  /** True while the check mark of a new photo is on screen. */
  const [photoTaken, setPhotoTaken] = useState(false);
  /** Goes up by one each time the user starts to hold still. As a React `key`, it restarts the hold animation. */
  const [holdCount, setHoldCount] = useState(0);

  // What is remembered between camera pictures. These are refs, because the next camera picture
  // must see a change at once, before React has drawn the screen again.
  /** The measurement when the user started to hold still, and when that was. Null while the pose is not right. */
  const holdStart = useRef<{ reading: Reading; time: number } | null>(null);
  const pausedForPhoto = useRef(false);
  const pauseTimer = useRef(0);

  // When the guide closes, a photo that is still waiting behind its check mark is dropped.
  useEffect(() => () => {
    window.clearTimeout(pauseTimer.current);
    pausedForPhoto.current = false;
    setPhotoTaken(false);
  }, []);

  /** True from the moment a photo is taken until it is handed over. The guide must ignore camera pictures meanwhile. */
  const isPaused = () => pausedForPhoto.current;

  /**
   * Call this for every camera picture. Pass the measurement when the pose is right, and null when it is not.
   * The answer is true when the pose has been right and still for long enough: take the photo now.
   */
  const hasHeldStill = (readingInRightPose: Reading | null): boolean => {
    if (!readingInRightPose) {
      holdStart.current = null;
      return false;
    }
    const now = performance.now();
    // The first picture in the right pose, or the user moved: the waiting time starts again.
    if (!holdStart.current || !isStill(holdStart.current.reading, readingInRightPose)) {
      holdStart.current = { reading: readingInRightPose, time: now };
      setHoldCount(count => count + 1);
    }
    return now - holdStart.current.time >= holdMs;
  };

  /**
   * Call this right after taking a photo. It shows the check mark for a moment and then gives the photo to
   * `onPhoto`. `photoReady` is the answer of photoFromVideo(). Nothing is given when the photo could not be made.
   */
  const showPhotoTaken = (photoReady: Promise<Photo | null>, onPhoto: (photo: Photo) => void) => {
    pausedForPhoto.current = true;
    holdStart.current = null;
    setPhotoTaken(true);
    pauseTimer.current = window.setTimeout(async () => {
      const photo = await photoReady;
      pausedForPhoto.current = false;
      setPhotoTaken(false);
      if (photo) onPhoto(photo);
    }, CHECK_MARK_MS);
  };

  return { photoTaken, holdCount, isPaused, hasHeldStill, showPhotoTaken };
}
