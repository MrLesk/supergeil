import { useCallback, useEffect, useRef, useState, type CSSProperties, type DragEvent, type PointerEvent, type ReactNode } from 'react';
import type { Garment, LivePose, Mood } from '../../types';
import { Eyebrow } from '../core/Eyebrow';
import { Icon } from '../core/Icon';
import { Spinner } from '../core/Spinner';
import { StatusCaption } from './StatusCaption';

const MIN_ZOOM = 1;
const MAX_ZOOM = 3;
const ROTATION_DEGREES_PER_PIXEL = 0.45;
// The avatar turns at most this far to each side. Its back has no high-quality model, so it must never face the user.
const MAX_ROTATION_DEGREES = 45;
const BUILD_STATUS_LINES = [
  'Normalizing studio lighting',
  'Sculpting 3D head mesh',
  'Unwrapping UV topology',
  'Baking 4K skin & hair PBR',
];

// Size in px of the icon before each build status line.
const BUILD_ICON_SIZE = 14;

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
// True while the user drags files from the desktop, not text or page elements.
const carriesFiles = (event: DragEvent) => Array.from(event.dataTransfer.types).includes('Files');

// The icon before a build status line: a check when the step is done, a spinner while it runs,
// and an empty ring while it waits. The ring has the spinner's size, so the lines never move sideways.
function buildStepIcon(index: number, buildStep: number) {
  if (index < buildStep) return <Icon name="check" size={BUILD_ICON_SIZE} strokeWidth={3} className="sg-mirror__step-done" />;
  if (index === buildStep) return <Spinner size={BUILD_ICON_SIZE} />;
  return <span className="sg-mirror__step-waiting" style={{ width: BUILD_ICON_SIZE, height: BUILD_ICON_SIZE }} />;
}

/** What the avatar viewer receives on every render. */
export interface AvatarRenderContext {
  /** Worn garments, bottom layer first. */
  equippedGarments: Garment[];
  /** Null while Live movement is off. */
  livePose: LivePose | null;
  /** In degrees. 0 faces the user; dragging to the right raises it. Always between -45 and 45 (MAX_ROTATION_DEGREES). */
  rotation: number;
  /** 1 to 3. The mirror already scales the avatar layer; use this only to render more pixels. */
  zoom: number;
}

interface MirrorViewportProps {
  /** Studio paper. Sets data-mood, which also switches the ink colour of everything on the mirror. */
  mood: Mood;
  /** Worn garments, bottom layer first. */
  equippedGarments: Garment[];
  /** A garment is being fitted: shows a soft sheen and the "Fitting…" caption. */
  isFitting: boolean;
  /** Index of the build status line in progress, or null when no avatar is being built. */
  buildStep: number | null;
  /** Null while Live movement is off. */
  livePose: LivePose | null;
  /** Draws the avatar. Mount the 3D viewer here. */
  renderAvatar: (context: AvatarRenderContext) => ReactNode;
  /** Called with the image files the user drops anywhere on the mirror. */
  onDropFiles: (files: File[]) => void;
  className?: string;
  /** Set --mirror-inset-bottom and --mirror-inset-right (px) to the space the dock covers. */
  style?: CSSProperties;
  /** Overlays: top bar, dock, webcam preview, sheets. */
  children: ReactNode;
}

/**
 * The fitting-mirror stage: studio paper, spotlight, avatar layer and feedback captions.
 * Gestures: drag sideways to turn the avatar up to 45 degrees to each side, wheel or pinch to zoom,
 * drag up and down to pan while zoomed, double-click to reset zoom and pan.
 */
export function MirrorViewport({ mood, equippedGarments, isFitting, buildStep, livePose, renderAvatar, onDropFiles, className = '', style, children }: MirrorViewportProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const gestureRef = useRef<HTMLDivElement>(null);
  // Fingers or mouse buttons that are down right now, by pointer id, with their last position.
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  // Distance between two fingers at the last pinch step. 0 while no pinch is running.
  const pinchDistance = useRef(0);
  // dragenter and dragleave also fire for every child element, so count them to know when the drag really left.
  const dragDepth = useRef(0);
  const [view, setView] = useState({ rotation: 0, zoom: 1, x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dropping, setDropping] = useState(false);
  const isBuilding = buildStep !== null;

  // Zoom around the pointer, so the detail under the cursor stays in place.
  const zoomAt = useCallback((factor: number, clientX: number, clientY: number) => {
    const root = rootRef.current;
    if (!root) return;
    const rect = root.getBoundingClientRect();
    setView(current => {
      const zoom = clamp(current.zoom * factor, MIN_ZOOM, MAX_ZOOM);
      const scale = zoom / current.zoom;
      // The avatar layer may move by at most this share of the stage, so it always covers the stage.
      const limit = (zoom - 1) / 2;
      const pointerX = clientX - rect.left - rect.width / 2;
      const pointerY = clientY - rect.top - rect.height / 2;
      return {
        ...current,
        zoom,
        x: clamp(pointerX - (pointerX - current.x) * scale, -limit * rect.width, limit * rect.width),
        y: clamp(pointerY - (pointerY - current.y) * scale, -limit * rect.height, limit * rect.height),
      };
    });
  }, []);

  // React registers wheel listeners as passive, and a passive listener cannot stop the page from scrolling.
  // So this one is attached by hand.
  useEffect(() => {
    const gestureLayer = gestureRef.current;
    if (!gestureLayer) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      // A trackpad pinch arrives as a wheel event with ctrlKey set and small deltas.
      zoomAt(Math.exp(-event.deltaY * (event.ctrlKey ? 0.01 : 0.0015)), event.clientX, event.clientY);
    };
    gestureLayer.addEventListener('wheel', onWheel, { passive: false });
    return () => gestureLayer.removeEventListener('wheel', onWheel);
  }, [zoomAt]);

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    // Capture keeps the drag alive when the pointer leaves the mirror.
    event.currentTarget.setPointerCapture(event.pointerId);
    pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.current.size === 2) {
      const [first, second] = Array.from(pointers.current.values());
      pinchDistance.current = Math.hypot(first.x - second.x, first.y - second.y);
    }
    setDragging(true);
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const last = pointers.current.get(event.pointerId);
    if (!last) return;
    const deltaX = event.clientX - last.x;
    const deltaY = event.clientY - last.y;
    pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });

    // Two fingers: pinch to zoom.
    if (pointers.current.size >= 2) {
      const [first, second] = Array.from(pointers.current.values());
      const distance = Math.hypot(first.x - second.x, first.y - second.y);
      if (pinchDistance.current) zoomAt(distance / pinchDistance.current, (first.x + second.x) / 2, (first.y + second.y) / 2);
      pinchDistance.current = distance;
      return;
    }

    // One pointer: sideways turns the avatar, up and down pans while zoomed in.
    const stageHeight = rootRef.current ? rootRef.current.getBoundingClientRect().height : 0;
    setView(current => {
      const panLimit = ((current.zoom - 1) / 2) * stageHeight;
      return {
        ...current,
        rotation: clamp(current.rotation + deltaX * ROTATION_DEGREES_PER_PIXEL, -MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES),
        y: clamp(current.y + deltaY, -panLimit, panLimit),
      };
    });
  };

  const onPointerUp = (event: PointerEvent<HTMLDivElement>) => {
    pointers.current.delete(event.pointerId);
    if (pointers.current.size < 2) pinchDistance.current = 0;
    if (pointers.current.size === 0) setDragging(false);
  };

  const onDragEnter = (event: DragEvent<HTMLDivElement>) => {
    if (!carriesFiles(event)) return;
    event.preventDefault();
    dragDepth.current += 1;
    setDropping(true);
  };
  const onDragOver = (event: DragEvent<HTMLDivElement>) => {
    // Without preventDefault the browser refuses the drop and opens the file instead.
    if (carriesFiles(event)) event.preventDefault();
  };
  const onDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (!carriesFiles(event)) return;
    dragDepth.current = Math.max(0, dragDepth.current - 1);
    if (dragDepth.current === 0) setDropping(false);
  };
  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    if (!carriesFiles(event)) return;
    event.preventDefault();
    dragDepth.current = 0;
    setDropping(false);
    const images = Array.from(event.dataTransfer.files).filter(file => file.type.startsWith('image/'));
    if (images.length) onDropFiles(images);
  };

  const classes = [
    'sg-mirror',
    isFitting && !isBuilding && 'sg-mirror--fitting',
    isBuilding && 'sg-mirror--building',
    dragging && 'sg-mirror--dragging',
    className,
  ].filter(Boolean).join(' ');

  // The order of the elements below is the stacking order, back to front.
  return (
    <div ref={rootRef} className={classes} style={style} data-mood={mood} onDragEnter={onDragEnter} onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}>
      <div className="sg-mirror__spot" />
      <div className="sg-mirror__avatar" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.zoom})` }}>
        <div className="sg-mirror__fill">{renderAvatar({ equippedGarments, livePose, rotation: view.rotation, zoom: view.zoom })}</div>
      </div>
      <div className="sg-mirror__sheen" />
      <div className="sg-mirror__vignette" />
      <div
        ref={gestureRef} className="sg-mirror__gesture"
        onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}
        onDoubleClick={() => setView(current => ({ ...current, zoom: 1, x: 0, y: 0 }))}
      />
      {isBuilding ? (
        <div className="sg-mirror__build">
          <div className="sg-mirror__steps">
            {BUILD_STATUS_LINES.map((line, index) => (
              <StatusCaption key={line} icon={buildStepIcon(index, buildStep)} shimmer={index === buildStep} tone={index < buildStep ? 'primary' : 'secondary'}>{line}</StatusCaption>
            ))}
          </div>
          <Eyebrow className="sg-mirror__eta">{'~2 min'}</Eyebrow>
        </div>
      ) : null}
      {isFitting && !isBuilding ? <StatusCaption shimmer className="sg-mirror__fitting">Fitting…</StatusCaption> : null}
      {children}
      {dropping ? <div className="sg-mirror__drop">Drop it here</div> : null}
    </div>
  );
}
