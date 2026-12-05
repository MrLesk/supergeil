import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react';
import { Button } from '../components/core/Button';
import { Eyebrow } from '../components/core/Eyebrow';
import { TextButton } from '../components/core/TextButton';
import { PipPreview } from '../components/mirror/PipPreview';
import { StatusCaption } from '../components/mirror/StatusCaption';
import { UploadSlot } from '../components/overlay/UploadSlot';
import type { AvatarFiles, FaceAngle, FacePhotos, Photo } from '../types';

const FACE_SLOTS: { angle: FaceAngle; label: string }[] = [
  { angle: 'front', label: 'Front' },
  { angle: 'left', label: 'Left 3/4' },
  { angle: 'right', label: 'Right 3/4' },
];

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
 */
export function AvatarCapture({ face, setFace, body, setBody }: AvatarCaptureProps) {
  const [camera, setCamera] = useState<Camera>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  // The running stream is also kept in a ref, so the cleanup below can stop it when this component goes away.
  const streamRef = useRef<MediaStream | null>(null);

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
  };
  // Turn the camera light off when the sheet or wizard step closes.
  useEffect(() => stopCamera, []);

  const toggleCamera = async () => {
    if (camera) {
      stopCamera();
      setCamera(null);
      return;
    }
    setCamera({ stream: null, error: null });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
      streamRef.current = stream;
      setCamera({ stream, error: null });
    } catch {
      // No camera, or the user refused permission.
      setCamera({ stream: null, error: 'No camera found' });
    }
  };

  // Webcam captures fill the face slots in order: front, left, right.
  const nextSlot = FACE_SLOTS.find(slot => !face[slot.angle]);

  const capture = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !nextSlot) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) return;
    // The preview is flipped like a mirror. Flip the saved photo the same way, so it matches what the user saw.
    context.translate(canvas.width, 0);
    context.scale(-1, 1);
    context.drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      if (!blob) return;
      const photo: Photo = { file: new File([blob], nextSlot.angle + '.jpg', { type: 'image/jpeg' }), url: URL.createObjectURL(blob) };
      setFace(current => ({ ...current, [nextSlot.angle]: photo }));
    }, 'image/jpeg', 0.92);
  };

  const setFacePhoto = (angle: FaceAngle, photo: Photo | null) => {
    setFace(current => {
      const next = { ...current };
      if (photo) next[angle] = photo;
      else delete next[angle];
      return next;
    });
  };

  return (
    <div className="kit-capture-set">
      <section className="kit-section">
        <div className="kit-section__head">
          <Eyebrow as="h3">Face</Eyebrow>
          <TextButton tone="quiet" icon="webcam" onClick={toggleCamera}>{camera ? 'Stop webcam' : 'Use webcam'}</TextButton>
        </div>
        {camera ? (
          <div className="kit-capture">
            <PipPreview stream={camera.stream} videoRef={videoRef} width={66} message={camera.error ?? 'Starting camera'} />
            {camera.error ? <StatusCaption>Upload photos instead</StatusCaption>
              : nextSlot ? <Button variant="outline" size="sm" icon="camera" disabled={!camera.stream} onClick={capture}>{'Capture ' + nextSlot.label.toLowerCase()}</Button>
              : <StatusCaption>All three angles captured</StatusCaption>}
          </div>
        ) : null}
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
