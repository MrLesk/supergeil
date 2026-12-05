// Guided face capture: copies the current camera picture into a photo file.

import type { FaceAngle, Photo } from '../types';

/**
 * Makes a JPEG photo from the picture that a <video> shows right now. The picture is copied at once;
 * only the packing into a JPEG file takes a moment. The answer is null when the browser cannot make the photo.
 */
export function photoFromVideo(video: HTMLVideoElement, angle: FaceAngle): Promise<Photo | null> {
  // Keep the middle of the camera picture, in the upright 3:4 shape of the photo slots.
  // The user was guided to the middle, so the head is inside this part.
  const height = Math.round(Math.min(video.videoHeight, video.videoWidth * 4 / 3));
  const width = Math.round(height * 3 / 4);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) return Promise.resolve(null);

  // Do not flip the picture here. The preview on the screen is flipped like a mirror, but the photo must show
  // the face as a camera sees it. A flipped photo would swap the left and the right side of the face.
  const cutLeft = (video.videoWidth - width) / 2;
  const cutTop = (video.videoHeight - height) / 2;
  context.drawImage(video, cutLeft, cutTop, width, height, 0, 0, width, height);

  return new Promise(resolve => {
    canvas.toBlob(blob => {
      resolve(blob ? { file: new File([blob], angle + '.jpg', { type: 'image/jpeg' }), url: URL.createObjectURL(blob) } : null);
    }, 'image/jpeg', 0.92);
  });
}
