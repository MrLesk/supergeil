import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react';
import type { AvatarRenderContext } from '../components/mirror/MirrorViewport';
import type { LoadedAvatarHead } from '../services/avatar';
import type { BodyProfile } from '../services/bodyProfile';
import { createMannequinRig, type MannequinRig } from './mannequinRig';

interface MannequinAvatarProps extends AvatarRenderContext {
  ref?: Ref<AvatarCaptureHandle>;
  /** Reports whether the mirror can render an avatar. */
  onReadyChange: (ready: boolean) => void;
  /** Space in px that the top bar covers. */
  insetTop: number;
  /** Space in px that the dock covers at the bottom. */
  insetBottom: number;
  /** Space in px that the dock covers on the right (side layout). */
  insetRight: number;
  /** Photorealistic 4K PBR head (.glb) and sampled neck skin tone, or null while using the clay placeholder. */
  avatarHead: LoadedAvatarHead | null;
  /** Gender, height and weight used to proportion the mannequin. */
  bodyProfile: BodyProfile | null;
}

export type AvatarCaptureHandle = Pick<MannequinRig, 'captureOutfit'>;

/**
 * Full-body 3D mirror viewer: mounts the user's photorealistic v9 head onto the skin-matched mannequin
 * and drives rotation, zoom, wardrobe garments, and live webcam pose tracking.
 */
export function MannequinAvatar({
  ref,
  onReadyChange,
  rotation,
  zoom,
  equippedGarments,
  livePose,
  insetTop,
  insetBottom,
  insetRight,
  avatarHead,
  bodyProfile,
}: MannequinAvatarProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const rigRef = useRef<MannequinRig | null>(null);
  const [failed, setFailed] = useState(false);

  useImperativeHandle(ref, () => ({
    captureOutfit: signal => rigRef.current?.captureOutfit(signal) ?? Promise.resolve(null),
  }), []);

  // Create the rig once. The effects below run after this one and pass the current props to the rig.
  useEffect(() => {
    let rig: MannequinRig;
    try {
      rig = createMannequinRig(hostRef.current!);
    } catch (error) {
      console.warn('Mannequin: WebGL is not available', error);
      setFailed(true);
      return;
    }
    rigRef.current = rig;
    onReadyChange(true);
    return () => {
      rig.dispose();
      rigRef.current = null;
      onReadyChange(false);
    };
  }, [onReadyChange]);

  useEffect(() => rigRef.current?.setInsets(insetTop, insetBottom), [insetTop, insetBottom]);
  useEffect(() => rigRef.current?.setRotation(rotation), [rotation]);
  useEffect(() => rigRef.current?.setZoom(zoom), [zoom]);
  useEffect(() => rigRef.current?.setGarments(equippedGarments), [equippedGarments]);
  useEffect(() => rigRef.current?.setPose(livePose), [livePose]);
  useEffect(() => rigRef.current?.setHead(avatarHead), [avatarHead]);
  useEffect(() => rigRef.current?.setBodyProfile(bodyProfile), [bodyProfile]);

  return (
    <div ref={hostRef} style={{ position: 'absolute', top: 0, left: 0, bottom: 0, right: insetRight }}>
      {failed ? <div className="kit-avatar-fallback">3D preview unavailable in this browser</div> : null}
    </div>
  );
}
