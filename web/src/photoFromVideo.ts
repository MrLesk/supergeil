// Shared by the two guided webcam photos: the face guide (faceCapture/) and the body guide (bodyCapture/).
// Copies the current camera picture into a photo file.

import type { Photo } from './types';

/** A rectangle inside the camera picture, in camera pixels. */
interface PictureArea {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * The part of the camera picture that becomes the photo: the middle, in the upright 3:4 shape of the photo slots.
 * A preview that is 3:4 and uses "object-fit: cover" shows exactly this part.
 */
export function photoAreaOfVideo(video: HTMLVideoElement): PictureArea {
  // A wide camera picture loses its left and right sides. A very tall one loses its top and bottom.
  const height = Math.round(Math.min(video.videoHeight, video.videoWidth * 4 / 3));
  const width = Math.round(height * 3 / 4);
  return { left: (video.videoWidth - width) / 2, top: (video.videoHeight - height) / 2, width, height };
}

/**
 * Makes a JPEG photo from the picture that a <video> shows right now. `fileName` is the name of the new file,
 * for example 'front.jpg'. The picture is copied at once; only the packing into a JPEG file takes a moment.
 * The answer is null when the browser cannot make the photo.
 */
export function photoFromVideo(video: HTMLVideoElement, fileName: string): Promise<Photo | null> {
  // The guide brought the user to the middle of the picture, so the head or the body is inside this part.
  const area = photoAreaOfVideo(video);
  const canvas = document.createElement('canvas');
  canvas.width = area.width;
  canvas.height = area.height;
  const context = canvas.getContext('2d');
  if (!context) return Promise.resolve(null);

  // Do not flip the picture here. The preview on the screen is flipped like a mirror, but the photo must show
  // the user as a camera sees them. A flipped photo would swap the left and the right side.
  context.drawImage(video, area.left, area.top, area.width, area.height, 0, 0, area.width, area.height);

  return new Promise(resolve => {
    canvas.toBlob(blob => {
      resolve(blob ? { file: new File([blob], fileName, { type: 'image/jpeg' }), url: URL.createObjectURL(blob) } : null);
    }, 'image/jpeg', 0.92);
  });
}
