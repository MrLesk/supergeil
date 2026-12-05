import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react';
import { Eyebrow } from '../components/core/Eyebrow';
import { TextButton } from '../components/core/TextButton';
import { StatusCaption } from '../components/mirror/StatusCaption';
import { UploadSlot } from '../components/overlay/UploadSlot';
import type { AvatarFiles, FaceAngle, FacePhotos, Photo } from '../types';
import { GuidedFaceCapture } from './GuidedFaceCapture';

// The face slots in the order they are shown on screen. The front photo sits in the middle, between the two sides.
const FACE_SLOTS: { angle: FaceAngle; label: string }[] = [
  { angle: 'left', label: 'Left 3/4' },
  { angle: 'front', label: 'Front' },
  { angle: 'right', label: 'Right 3/4' },
];

// The order in which the webcam takes the photos. It is not the order on screen: the guide starts with the front,
// because the user first has to find the right distance to the camera.
const WEBCAM_ORDER: FaceAngle[] = ['front', 'left', 'right'];

/** True when the user has given at least one photo. */
export function hasPhotos(face: FacePhotos, body: Photo | null): boolean {
  return Boolean(face.front || face.left || face.right || body);
}

/** The files to send to the backend, without the local preview URLs. */
export function toAvatarFiles(face: FacePhotos, body: Photo | null): AvatarFiles {
  return {
    face: { front: face.front?.file, left: face.left?.file, right: face.right?.file },
    body: body?.file,
  };
}

/** The webcam is off (null), starting, running, or not available. */
type Camera = null | { stream: MediaStream | null; error: string | null };

interface AvatarCaptureProps {
  face: FacePhotos;
  setFace: Dispatch<SetStateAction<FacePhotos>>;
  body: Photo | null;
  setBody: Dispatch<SetStateAction<Photo | null>>;
}

/**
 * The photo inputs for an avatar: Face (three angles, by upload or webcam) and Body (one photo).
 * Used by the setup wizard and by the Edit avatar sheet. The parent owns the photos.
 *
 * With the webcam, GuidedFaceCapture tells the user how to stand and takes the photos by itself.
 */
export function AvatarCapture({ face, setFace, body, setBody }: AvatarCaptureProps) {
  const [camera, setCamera] = useState<Camera>(null);
  // The camera that is starting or running, or null when the webcam is off. `stream` stays null while the browser
  // is still opening the camera. This is a ref and not state, so that the code below can see at once that the
  // user has stopped the webcam.
  const cameraRun = useRef<{ stream: MediaStream | null } | null>(null);

  const stopCamera = () => {
    cameraRun.current?.stream?.getTracks().forEach(track => track.stop());
    cameraRun.current = null;
  };
  // Turn the camera light off when the sheet or wizard step closes.
  useEffect(() => stopCamera, []);

  const closeCamera = () => {
    stopCamera();
    setCamera(null);
  };

  // The next photo for the webcam: the first empty slot in WEBCAM_ORDER. Undefined when all three slots are full.
  const nextAngle = WEBCAM_ORDER.find(angle => !face[angle]);

  const toggleCamera = async () => {
    if (camera) {
      closeCamera();
      return;
    }
    const run: NonNullable<typeof cameraRun.current> = { stream: null };
    cameraRun.current = run;
    setCamera({ stream: null, error: null });
    try {
      // Ask for a large picture, because the photos are cut out of it. The browser gives the closest size the camera has.
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      // Opening the camera takes a moment, and longer when the browser asks for permission. If the user pressed
      // "Stop webcam" or closed the form in that time, this run is over: turn the new camera off again.
      if (cameraRun.current !== run) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      run.stream = stream;
      // All three slots are full, so the user wants new photos. Empty the slots and start again at the front.
      if (!nextAngle) setFace({});
      setCamera({ stream, error: null });
    } catch {
      // No camera, or the user refused permission. Stay quiet if the user has already stopped the webcam.
      if (cameraRun.current === run) setCamera({ stream: null, error: 'No camera found' });
    }
  };

  const setFacePhoto = (angle: FaceAngle, photo: Photo | null) => {
    setFace(current => {
      const next = { ...current };
      if (photo) next[angle] = photo;
      else delete next[angle];
      return next;
    });
  };

  /** GuidedFaceCapture calls this for each photo it takes. */
  const addWebcamPhoto = (angle: FaceAngle, photo: Photo) => {
    setFacePhoto(angle, photo);
    // Turn the camera off when this photo filled the last empty slot.
    const moreSlotsAreEmpty = WEBCAM_ORDER.some(other => other !== angle && !face[other]);
    if (!moreSlotsAreEmpty) closeCamera();
  };

  return (
    <div className="kit-capture-set">
      <section className="kit-section">
        <div className="kit-section__head">
          <Eyebrow as="h3">Face</Eyebrow>
          <TextButton tone="quiet" icon="webcam" onClick={toggleCamera}>
            {camera ? 'Stop webcam' : nextAngle ? 'Use webcam' : 'Retake with webcam'}
          </TextButton>
        </div>
        {!camera ? null
          : camera.error ? <StatusCaption>{camera.error}. Upload photos instead.</StatusCaption>
          : !camera.stream ? <StatusCaption shimmer>Starting camera</StatusCaption>
          : nextAngle ? <GuidedFaceCapture stream={camera.stream} angle={nextAngle} onCapture={addWebcamPhoto} />
          // The user filled the last slots by upload while the camera was on.
          : <StatusCaption>All three angles captured</StatusCaption>}
        <div className="kit-slots">
          {FACE_SLOTS.map(slot => (
            <UploadSlot
              key={slot.angle} label={slot.label} icon="scan-face"
              photo={face[slot.angle] ?? null} onChange={photo => setFacePhoto(slot.angle, photo)}
            />
          ))}
        </div>
      </section>
      <section className="kit-section">
        <div className="kit-section__head"><Eyebrow as="h3">Body</Eyebrow></div>
        <UploadSlot label="Full-body photo" hint="Standing, arms relaxed" icon="person-standing" shape="wide" photo={body} onChange={setBody} />
      </section>
    </div>
  );
}
