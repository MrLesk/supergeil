import { useEffect, useState } from 'react';

// The server does not say how far a build is. It only says when the build starts and when the garment is ready
// (batchUploadClothes in services/api.ts). So the ring shows an estimate, made from the time the build has run.
//
// Measured on 2026-12-05 on the Mac that runs the builds: about 16 seconds for a photo that is a clean cutout
// already, and about 47 seconds for a photo with a background, which OpenAI must redraw first. A signed-in user
// waits about 5 seconds more, for the name and the tags.
// These times differ too much for a ring with a fixed end time. So the ring is half full after HALF_FULL_SECONDS,
// and then it fills slower and slower. It never gets full by itself: GarmentTile.tsx takes the ring away when the
// garment is ready.
const HALF_FULL_SECONDS = 8;

/** How much of the ring is filled, from 0 to 1, for a build that has run this many seconds. */
function estimatedProgress(secondsRunning: number): number {
  return secondsRunning / (secondsRunning + HALF_FULL_SECONDS);
}

interface BuildProgressRingProps {
  /** When the build started, as Date.now() gave it (Garment.buildStartedAt). Undefined while the garment waits for its turn. */
  startedAt: number | undefined;
}

/**
 * The ring in the middle of a garment tile while the 3D garment is built. It is empty while the garment waits behind
 * other builds, and it fills while its own build runs. The filled part is an estimate: see the top of this file.
 */
export function BuildProgressRing({ startedAt }: BuildProgressRingProps) {
  // The current time. It moves on once a second, and only while a build runs.
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (startedAt === undefined) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [startedAt]);

  const waiting = startedAt === undefined;
  // Until the timer has run for the first time, `now` can be a moment before startedAt. The ring is empty then.
  const progress = waiting ? 0 : estimatedProgress(Math.max(0, now - startedAt) / 1000);

  return (
    <svg
      className="kit-build-ring" viewBox="0 0 32 32" role="progressbar"
      aria-label={waiting ? 'Waiting to be built' : 'Building the 3D garment'}
      // Without aria-valuenow a screen reader says that the progress is not known. That is right while the garment waits.
      aria-valuemin={0} aria-valuemax={100} aria-valuenow={waiting ? undefined : Math.round(progress * 100)}
    >
      <circle className="kit-build-ring__track" cx="16" cy="16" r="13" />
      {/* pathLength="1" says that the line of the circle is 1 long. So an offset of "1 - progress" hides the part that is not done yet. */}
      <circle className="kit-build-ring__fill" cx="16" cy="16" r="13" pathLength="1" strokeDasharray="1" strokeDashoffset={1 - progress} />
    </svg>
  );
}
