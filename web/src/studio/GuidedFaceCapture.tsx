import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { Icon } from '../components/core/Icon';
import { StatusCaption } from '../components/mirror/StatusCaption';
import { checkFace, HOLD_STILL_MS, isStill, type FaceCheck, type Hint } from '../faceCapture/captureGuide';
import { startFaceTracking, type FaceReading } from '../faceCapture/faceTracker';
import { photoFromVideo } from '../faceCapture/photoFromVideo';
import type { FaceAngle, Photo } from '../types';

const HINT_TEXT: Record<Hint, string> = {
  'no-face': 'Put your face in the circle',
  'move-closer': 'Move closer',
  'move-back': 'Move back',
  center: 'Keep your face in the middle',
  'look-straight': 'Look straight at the camera',
  'turn-left': 'Turn your head to the left',
  'turn-right': 'Turn your head to the right',
  'turn-less': 'Turn back a little',
  level: 'Hold your head level',
  'hold-still': 'Hold still',
};

/** After a photo, the check mark stays this long. Then the parent gets the photo and the next angle starts. */
const CAPTURED_PAUSE_MS = 900;

// The ring around the camera picture is made of short marks. Each number is the place of one mark,
// in degrees clockwise from the top of the ring.
const MARK_COUNT = 60;
const MARKS = Array.from({ length: MARK_COUNT }, (_, index) => index * 360 / MARK_COUNT);

/** The shortest way around the ring between two places, in degrees: from 0 (same place) to 180 (opposite side). */
function ringDistance(degreesA: number, degreesB: number): number {
  const difference = Math.abs(degreesA - degreesB) % 360;
  return Math.min(difference, 360 - difference);
}

interface GuidedFaceCaptureProps {
  /** The running camera, from getUserMedia. This component shows it but does not stop it. */
  stream: MediaStream;
  /** The photo to take now. */
  angle: FaceAngle;
  /** Receives each photo shortly after it was taken. The parent then passes the next `angle`, or closes the guide. */
  onCapture: (angle: FaceAngle, photo: Photo) => void;
}

/**
 * Round camera preview that guides the user to one face photo and takes it by itself. The ring of marks turns
 * green as the head gets into place. The user never presses a button.
 *
 * The rules (distances, angles, timing) are in faceCapture/captureGuide.ts. This file only shows them.
 */
export function GuidedFaceCapture({ stream, angle, onCapture }: GuidedFaceCaptureProps) {
  const videoRef = useRef<HTMLVideoElement>(null);

  // What the screen shows.
  /**
   * The guide's answer for the newest camera picture, and the angle that the answer is for.
   * Null until the face tracking has looked at its first camera picture.
   */
  const [lastCheck, setLastCheck] = useState<(FaceCheck & { angle: FaceAngle }) | null>(null);
  /** True while the check mark of a new photo is on screen. */
  const [captured, setCaptured] = useState(false);
  const [failed, setFailed] = useState(false);
  /** Goes up by one each time the user starts to hold still. It restarts the animation of the hold ring. */
  const [holdCount, setHoldCount] = useState(0);

  // What the guide remembers between camera pictures. These are refs, because the next camera picture
  // must see a change at once, before React has drawn the screen again.
  /** Where the head was when the user started to hold still, and when that was. Null while the pose is not right. */
  const holdStart = useRef<{ face: FaceReading; time: number } | null>(null);
  /** True from the moment a photo is taken until the parent has got it. Camera pictures are ignored meanwhile. */
  const pausedForPhoto = useRef(false);
  const pauseTimer = useRef(0);

  const takePhoto = (video: HTMLVideoElement) => {
    pausedForPhoto.current = true;
    holdStart.current = null;
    setCaptured(true);
    const photoReady = photoFromVideo(video, angle);
    pauseTimer.current = window.setTimeout(async () => {
      const photo = await photoReady;
      pausedForPhoto.current = false;
      setCaptured(false);
      if (photo) onCapture(angle, photo);
    }, CAPTURED_PAUSE_MS);
  };

  // Runs for every camera picture. useEffectEvent makes sure that it always works with the newest `angle`
  // and `onCapture`, although the face tracking below is only started once.
  const onFace = useEffectEvent((face: FaceReading | null) => {
    const video = videoRef.current;
    if (!video || pausedForPhoto.current) return;

    const check = checkFace(angle, face);
    setLastCheck({ ...check, angle });
    if (!face || check.hint !== 'hold-still') {
      holdStart.current = null;
      return;
    }

    // The pose is right. Take the photo once the head has been still for long enough.
    const now = performance.now();
    if (!holdStart.current || !isStill(holdStart.current.face, face)) {
      holdStart.current = { face, time: now };
      setHoldCount(count => count + 1);
    }
    if (now - holdStart.current.time >= HOLD_STILL_MS) takePhoto(video);
  });

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.srcObject = stream;
    // play() fails when the browser blocks autoplay. The tracking then gets no pictures and the guide waits.
    video.play().catch(() => {});
    const stopTracking = startFaceTracking(video, face => onFace(face), () => setFailed(true));
    return () => {
      stopTracking();
      video.srcObject = null;
      // A photo that is still waiting behind its check mark is dropped.
      window.clearTimeout(pauseTimer.current);
      pausedForPhoto.current = false;
      setCaptured(false);
    };
  }, [stream]);

  // Right after a photo, the parent passes the next angle. For a moment the answer on hand is still the one for
  // the old angle. It must not be shown: it would say "Hold still" for a pose that the user has not taken yet.
  const check = lastCheck?.angle === angle ? lastCheck : null;
  const poseIsRight = check?.hint === 'hold-still';

  /** Decides if one mark of the ring is green. `markDegrees` is its place, clockwise from the top. */
  const isMarkLit = (markDegrees: number): boolean => {
    if (captured || poseIsRight) return true;
    if (!check || angle === 'front') return false;
    // The preview is a mirror: when the user turns to their left, the face on screen turns to the left edge.
    // So the marks on that side light up. The mark in the middle of the side (9 o'clock for left, 3 o'clock
    // for right) is always lit and shows where to turn. From there the green spreads over half of the ring
    // as the head turns.
    const sideDegrees = angle === 'left' ? 270 : 90;
    return ringDistance(markDegrees, sideDegrees) <= check.turnProgress * 90;
  };

  return (
    <div className="kit-faceguide">
      <div className="kit-faceguide__stage">
        <video ref={videoRef} className="kit-faceguide__video" muted playsInline autoPlay />
        {/* The numbers in this drawing are on a 200 x 200 grid. The camera circle has a radius of 76 (see the CSS). */}
        <svg className="kit-faceguide__ring" viewBox="0 0 200 200" aria-hidden>
          {MARKS.map(degrees => (
            <line
              key={degrees} x1="100" y1="5" x2="100" y2="15" transform={'rotate(' + degrees + ' 100 100)'}
              className={'kit-faceguide__mark' + (isMarkLit(degrees) ? ' kit-faceguide__mark--lit' : '')}
            />
          ))}
          {/* The hold ring: a thin circle that closes while the user holds still. The photo is taken when it is closed. */}
          {poseIsRight && !captured ? (
            <circle
              key={holdCount} className="kit-faceguide__hold" cx="100" cy="100" r="80.5" pathLength="1"
              transform="rotate(-90 100 100)" style={{ animationDuration: HOLD_STILL_MS + 'ms' }}
            />
          ) : null}
        </svg>
        {captured ? (
          <>
            <span className="kit-faceguide__flash" />
            <span className="kit-faceguide__check"><Icon name="check" size={26} strokeWidth={2.5} /></span>
          </>
        ) : null}
      </div>
      {failed ? <StatusCaption>Face guide failed. Upload photos instead.</StatusCaption>
        : captured ? <StatusCaption tone="primary">Got it</StatusCaption>
        : check ? <StatusCaption tone="primary">{HINT_TEXT[check.hint]}</StatusCaption>
        : !lastCheck ? <StatusCaption shimmer>Getting ready</StatusCaption>
        // Waiting for the first answer for a new angle. The empty line keeps the height, so nothing below jumps.
        : <StatusCaption>&nbsp;</StatusCaption>}
    </div>
  );
}
