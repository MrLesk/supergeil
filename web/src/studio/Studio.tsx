import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import type { Session } from '../auth/useSession';
import { MannequinAvatar, type AvatarCaptureHandle } from '../avatar/MannequinAvatar';
import { Button } from '../components/core/Button';
import { IconButton } from '../components/core/IconButton';
import { MirrorViewport } from '../components/mirror/MirrorViewport';
import { PipPreview } from '../components/mirror/PipPreview';
import { StatusCaption } from '../components/mirror/StatusCaption';
import { BackdropPicker } from '../components/overlay/BackdropPicker';
import { CriticsSheet } from '../critics/CriticsSheet';
import { DEMO_OUTFIT, DEMO_WARDROBE } from '../data/demoWardrobe';
import { ExplainerBubble } from '../explainer/ExplainerBubble';
import { bubbleForHeadBuildStep } from '../explainer/explainerBubbles';
import { useExplainer } from '../explainer/useExplainer';
import { startPoseTracking } from '../pose/webcamPoseTracker';
import * as api from '../services/api';
import { buildAvatarHead, loadSavedAvatarHead, type HeadBuildProgress, type LoadedAvatarHead } from '../services/avatar';
import { saveBodyProfile, type BodyProfile } from '../services/bodyProfile';
import { requestGarmentLabels, type GarmentLabels } from '../services/garmentLabels';
import { loadPreferences, saveAccountMood, savePreferences } from '../services/preferences';
import type { AvatarFiles, Category, Filter, Garment, GarmentTag, LivePose, Mood, Outfit } from '../types';
import { useVoiceControl } from '../voice/useVoiceControl';
import { AccountSheet } from './AccountSheet';
import { AddClothesSheet } from './AddClothesSheet';
import { EditAvatarSheet } from './EditAvatarSheet';
import { useDockInset, useStageLayout } from './layout';
import { Onboarding, type SetupResult } from './Onboarding';
import { QrCodeSheet } from './QrCodeSheet';
import { RemoveGarmentSheet } from './RemoveGarmentSheet';
import { TagFilterSheet } from './TagFilterSheet';
import { TopBar } from './TopBar';
import { useAccountWardrobe } from './useAccountWardrobe';
import { useAvatarReadySound } from './useAvatarReadySound';
import { useBackdropMusic } from './useBackdropMusic';
import { WardrobeDock } from './WardrobeDock';

const EMPTY_OUTFIT: Outfit = { tops: null, outerwear: null, bottoms: null };
// The order in which garments are layered on the avatar, bottom layer first.
const LAYER_ORDER: Category[] = ['bottoms', 'tops', 'outerwear'];
const MAX_FILES_PER_UPLOAD = 20;

/** Live movement: the webcam is off (null), starting, running, or not available. */
type LiveCamera = null | { stream: MediaStream | null; error: string | null };

export interface StudioProps {
  session: Session;
  /** Why the last sign-in failed, or null. */
  signInError: string | null;
  onSignIn: () => Promise<void>;
  onSignOut: () => void;
  /** The body details the server has for the signed-in user. Null when none are saved yet, and always null in the demo studio. */
  savedBodyProfile: BodyProfile | null;
  /** The backdrop the server has for the signed-in user. Null when none is saved yet, and always null in the demo studio. */
  savedMood: Mood | null;
  /** The Auth0 ID token for calls to our server. Fails in the demo studio. */
  getIdToken: () => Promise<string>;
}

/**
 * The whole product is this one screen: the mirror with the avatar, the wardrobe dock and two small sheets.
 * The setup wizard covers it on first use. This component owns the state; the pieces it renders only display it.
 */
export function Studio({ session, signInError, onSignIn, onSignOut, savedBodyProfile, savedMood, getIdToken }: StudioProps) {
  const signedIn = session.kind === 'user';
  // Preferences are stored per user. The demo studio has its own entry.
  const userKey = signedIn ? session.userId : 'demo';

  const stageRef = useRef<HTMLDivElement>(null);
  const dockRef = useRef<HTMLDivElement>(null);
  const avatarRef = useRef<AvatarCaptureHandle>(null);
  const layout = useStageLayout(stageRef);
  const side = layout === 'side';
  const inset = useDockInset(dockRef, side);

  // The browser remembers the preferences per user. For a signed-in user, the backdrop that the server has wins
  // (App.tsx loads it before the studio opens), so the backdrop is the same on every device.
  const [preferences, setPreferences] = useState(() => {
    const remembered = loadPreferences(userKey);
    return savedMood ? { ...remembered, mood: savedMood } : remembered;
  });
  // The wizard opens by itself for a signed-in user who has no saved body details yet, and to show a failed sign-in.
  // Its last step saves the body details, so it opens only until the user has finished it once.
  const [wizardOpen, setWizardOpen] = useState(() => (signedIn && savedBodyProfile === null) || signInError !== null);
  const [sheet, setSheet] = useState<null | 'avatar' | 'account' | 'filter' | 'clothes' | 'critics' | 'qr'>(null);
  // The garment whose × the user pressed, while the popup asks whether to remove it. Null when that popup is closed.
  const [garmentToRemove, setGarmentToRemove] = useState<Garment | null>(null);
  const [reviewedOutfit, setReviewedOutfit] = useState<Garment[]>([]);
  const { musicOn, toggleMusic } = useBackdropMusic(preferences.mood);
  const prepareAvatarReadySound = useAvatarReadySound();
  // Explainer bubbles tell the audience of the demo what the app is doing. Their texts are in explainer/explainerBubbles.ts.
  const explainer = useExplainer();

  // The wardrobe starts as the demo wardrobe. For a signed-in user, useAccountWardrobe adds the clothes from earlier
  // visits and keeps new uploads in the account. In the demo studio, uploads are gone after a page reload.
  const [garments, setGarments] = useState<Garment[]>(DEMO_WARDROBE);
  const accountWardrobe = useAccountWardrobe({ signedIn, getIdToken, garments, setGarments });
  const [outfit, setOutfit] = useState<Outfit>(DEMO_OUTFIT);
  // The wardrobe filter has two parts: the category tab above the rail, and the tags chosen in the filter sheet.
  const [filter, setFilter] = useState<Filter>('all');
  const [tagFilter, setTagFilter] = useState<GarmentTag[]>([]);
  // How many "put on" requests are still running. The fitting feedback shows while this is above zero.
  const [fittingCount, setFittingCount] = useState(0);
  // Index of the avatar build step in progress, or null when no avatar is being built.
  const [buildStep, setBuildStep] = useState<number | null>(null);
  const [avatarReady, setAvatarReady] = useState(false);
  const reviewUnavailable = wizardOpen ? 'Finish setup and open the mirror to review your outfit.'
    : buildStep !== null ? 'Your avatar is still building. The review starts when it is visible.'
    : !avatarReady ? 'The critics need a visible avatar to review your outfit.'
    : null;
  const showMirrorFeedback = !wizardOpen && (signedIn || reviewUnavailable === null);
  const [avatarHead, setAvatarHead] = useState<LoadedAvatarHead | null>(null);
  const [bodyProfile, setBodyProfile] = useState<BodyProfile | null>(savedBodyProfile);

  useEffect(() => {
    setBodyProfile(savedBodyProfile);
  }, [savedBodyProfile]);

  // A saved 3D head belongs to an account. The demo studio has no account, so it starts with the plain mannequin head.
  useEffect(() => {
    if (!signedIn) return;
    let cancelled = false;
    let loadedUrl: string | null = null;
    (async () => {
      try {
        const saved = await loadSavedAvatarHead(await getIdToken());
        if (cancelled) {
          if (saved) URL.revokeObjectURL(saved.blobUrl);
          return;
        }
        loadedUrl = saved?.blobUrl ?? null;
        setAvatarHead(prev => {
          if (prev && prev.blobUrl !== loadedUrl) URL.revokeObjectURL(prev.blobUrl);
          return saved;
        });
      } catch (error) {
        console.warn('Could not load saved 3D head', error);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [signedIn, userKey, getIdToken]);

  const [liveCamera, setLiveCamera] = useState<LiveCamera>(null);
  const [livePose, setLivePose] = useState<LivePose | null>(null);
  // The running Live movement session. A ref, because stopping it must reach the newest one, not the one from an old render.
  // `stream` and `stopTracking` are null until the browser has given us the camera.
  const liveRun = useRef<{ stream: MediaStream | null; stopTracking: (() => void) | null } | null>(null);
  // Functions that stop listening for uploads that are still in the queue.
  const uploadStoppers = useRef<Array<() => void>>([]);

  useEffect(() => savePreferences(userKey, preferences), [userKey, preferences]);

  /** The user chose a backdrop. For a signed-in user it is also saved in the account, so other devices get it. */
  const chooseMood = (mood: Mood) => {
    setPreferences({ mood });
    if (!signedIn) return;
    // The mirror shows the choice at once and does not wait for the server.
    // When the save fails, this browser still remembers the choice, but other devices do not get it.
    getIdToken()
      .then(idToken => saveAccountMood(idToken, mood))
      .catch(error => console.warn('Could not save the backdrop choice in the account', error));
  };

  const wornGarments = useMemo(
    () => LAYER_ORDER.map(category => garments.find(garment => garment.id === outfit[category])).filter(garment => garment !== undefined),
    [garments, outfit],
  );

  const captureOutfit = useCallback((signal: AbortSignal) => (
    avatarRef.current?.captureOutfit(signal) ?? Promise.resolve(null)
  ), []);

  const openCritics = () => {
    setReviewedOutfit(wornGarments);
    setSheet('critics');
  };

  // --- Try-on ---
  /**
   * Changes what the avatar wears. One entry per category that changes: a garment id to put on, or null to wear
   * nothing there. The garment tiles and voice control both go through this function.
   */
  const changeOutfit = (changes: Partial<Outfit>) => {
    // Show the change at once. The backend call only drives the fitting feedback.
    setOutfit(current => ({ ...current, ...changes }));
    for (const garmentId of Object.values(changes)) {
      // No fitting feedback for a category that is taken off, or for a garment the avatar wears already.
      if (!garmentId || Object.values(outfit).includes(garmentId)) continue;
      setFittingCount(count => count + 1);
      api.equipGarment(garmentId, true)
        .catch(error => console.error('Could not put the garment on', error))
        .finally(() => setFittingCount(count => count - 1));
    }
  };

  const toggleGarment = (garment: Garment) => {
    const isOn = outfit[garment.category] === garment.id;
    changeOutfit({ [garment.category]: isOn ? null : garment.id });
  };

  /** Removes a garment for good. Call it only after the user has said yes in the popup (RemoveGarmentSheet.tsx). */
  const removeGarment = (garment: Garment) => {
    setGarments(list => list.filter(item => item.id !== garment.id));
    setOutfit(current => (current[garment.category] === garment.id ? { ...current, [garment.category]: null } : current));
    accountWardrobe.removeFromAccount(garment);
  };

  // --- Voice control ---
  // The user says what to wear, for example "the blue hoodie and the jeans", and changeOutfit dresses the avatar.
  // The button for it is only shown to signed-in users, because the server starts voice sessions only for them.
  const { voiceState, voiceCaption, toggleVoice } = useVoiceControl({ garments, getIdToken, onOutfitChange: changeOutfit });

  // --- Clothes upload ---
  /**
   * Asks the server for the name, description, category and tags of one new garment, made from its picture.
   * This never throws. It returns null when the naming fails: the garment then keeps its file name and can still be worn.
   */
  const labelsOrNull = async (pictureUrl: string): Promise<GarmentLabels | null> => {
    try {
      return await requestGarmentLabels(await getIdToken(), pictureUrl);
    } catch (error) {
      console.warn('Could not name a new garment', error);
      return null;
    }
  };

  const addClothes = (files: File[]) => {
    const images = files.filter(file => file.type.startsWith('image/')).slice(0, MAX_FILES_PER_UPLOAD);
    if (!images.length) return;
    const batch = Date.now();
    const uploads: api.ClothesUpload[] = images.map((file, index) => ({
      id: `upload-${batch}-${index}`,
      file,
      name: file.name.replace(/\.[^.]+$/, ''),
      previewUrl: URL.createObjectURL(file),
    }));
    // Each photo appears at the start of the rail at once, as a processing tile with the raw photo on it.
    const processing: Garment[] = uploads.map(upload => ({
      id: upload.id, name: upload.name, category: api.guessCategory(upload.name), src: upload.previewUrl, status: 'processing',
      build: { stage: 'waiting', stageStartedAt: Date.now() },
    }));
    setGarments(list => [...processing, ...list]);
    uploads.forEach(upload => accountWardrobe.saveWhenReady(upload.id));
    // Both parts of the filter are switched off, so the new tiles show. A new tile has no tags yet, and a tag filter would hide it.
    setFilter('all');
    setTagFilter([]);
    /** Puts new values on the garment of one upload. */
    const updateUpload = (id: string, changes: Partial<Garment>) => {
      setGarments(list => list.map(item => (item.id === id ? { ...item, ...changes } : item)));
    };
    // The naming of each upload that has started, by garment id. It runs while the 3D garment is built.
    const naming = new Map<string, Promise<GarmentLabels | null>>();
    let stillProcessing = uploads.length;
    let aBuildFailed = false;

    // What happens to each upload, in this order. The tile shows every step: a progress ring, the name of the step
    // under the tile, and the picture. The explainer bubbles tell the audience the same.
    // 1. The server normalizes the photo: it makes a clean cutout of the garment.
    // 2. Two things start together and both read the cutout: the server builds the 3D garment, and (only for a
    //    signed-in user) an OpenAI model names and tags the garment.
    // 3. The garment turns ready when both have ended.
    explainer.show('clothesNormalizing');
    const stop = api.batchUploadClothes(uploads, {
      onBuildStarted: id => updateUpload(id, { build: { stage: 'normalizing', stageStartedAt: Date.now() } }),
      onNormalized: (id, pictureUrl) => {
        // From here the tile shows the normalized clothing in place of the raw photo.
        updateUpload(id, { src: pictureUrl, build: { stage: 'shaping', stageStartedAt: Date.now() } });
        explainer.show(signedIn ? 'clothesShapingAndNaming' : 'clothesShapingOnly', [pictureUrl]);
        // The naming reads the normalized clothing, never the raw photo: a raw photo can show a room or a person.
        // The server names pictures only for signed-in users. In the demo studio a garment keeps its file name.
        if (signedIn) naming.set(id, labelsOrNull(pictureUrl));
      },
      onReady: async (id, ready) => {
        // Wait for the naming. It has often ended by now, because it is faster than the 3D build.
        // An upload whose photo was never normalized has no naming, and keeps its file name.
        const labels = (await naming.get(id)) ?? null;
        // The garment turns ready here, after its naming has ended. So its category is final before it can be worn.
        updateUpload(id, { ...ready, ...labels, status: 'ready', build: undefined });
        // A garment without a 3D file is the simple shape of a failed build (ReadyGarment in services/api.ts).
        if (!ready.meshUrl) aBuildFailed = true;
        stillProcessing -= 1;
        if (stillProcessing === 0) explainer.show(aBuildFailed ? 'clothesBuildFailed' : 'clothesReady');
      },
    // The last value: a signed-in user starts the builds with their sign-in, a visitor of the demo studio (null) without.
    }, signedIn ? getIdToken : null);
    uploadStoppers.current.push(stop);
  };

  // --- Avatar build ---
  /** Runs about once a second while the head is built: moves the status lines on and shows the bubble of the step. */
  const showHeadBuildProgress = (progress: HeadBuildProgress) => {
    setBuildStep(progress.step);
    const bubble = bubbleForHeadBuildStep(progress.step);
    // The normalized photos are ready when the "shape" step starts. Only its bubble shows them.
    if (bubble) explainer.show(bubble, bubble === 'headShape' ? progress.normalizedFaceUrls : []);
  };

  const buildAvatar = async (files: AvatarFiles, preparedSound?: () => void) => {
    if (buildStep !== null) return;
    setSheet(null);
    const hasFaceAngles = Boolean(files.face.front || files.face.left || files.face.right);
    const playReadySound = preparedSound ?? (hasFaceAngles || files.body ? prepareAvatarReadySound() : undefined);
    let headIsNew = false;
    try {
      setBuildStep(0);
      if (hasFaceAngles) {
        const token = signedIn ? await getIdToken() : null;
        const nextHead = await buildAvatarHead(files.face, token, showHeadBuildProgress);
        if (nextHead) {
          setAvatarHead(prev => {
            if (prev) URL.revokeObjectURL(prev.blobUrl);
            return nextHead;
          });
          headIsNew = true;
        }
      }
      if (files.body) {
        await api.uploadBodyPhoto(files.body);
      }
      if (headIsNew || files.body) playReadySound?.();
    } catch (error) {
      console.error('Avatar build failed', error);
    } finally {
      setBuildStep(null);
      // The build is over, however it ended. The bubbles of its steps must go now, also the ones that still wait:
      // they sit in the middle of the mirror, where the avatar is shown again.
      explainer.clear();
    }
    if (headIsNew) explainer.show('headReady');
  };

  // --- Live movement ---
  const stopLive = () => {
    liveRun.current?.stopTracking?.();
    liveRun.current?.stream?.getTracks().forEach(track => track.stop());
    liveRun.current = null;
    setLiveCamera(null);
    setLivePose(null);
  };

  const toggleLive = async () => {
    if (liveCamera) {
      stopLive();
      return;
    }
    const run: NonNullable<typeof liveRun.current> = { stream: null, stopTracking: null };
    liveRun.current = run;
    setLiveCamera({ stream: null, error: null });
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });
      // The user may have stopped Live movement while the browser asked for camera permission.
      if (liveRun.current !== run) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      run.stream = stream;
      run.stopTracking = startPoseTracking(stream, setLivePose, () => {
        // The tracking did not start. Turn the camera off and say so in the small preview.
        stream.getTracks().forEach(track => track.stop());
        run.stream = null;
        setLiveCamera({ stream: null, error: 'Tracking failed' });
      });
      setLiveCamera({ stream, error: null });
    } catch {
      // No camera, or the user refused permission.
      if (liveRun.current === run) setLiveCamera({ stream: null, error: 'No camera found' });
    }
  };

  // When the studio goes away: turn the camera off and stop waiting for uploads.
  useEffect(() => () => {
    liveRun.current?.stopTracking?.();
    liveRun.current?.stream?.getTracks().forEach(track => track.stop());
    uploadStoppers.current.forEach(stop => stop());
  }, []);

  // --- Setup wizard ---
  const finishSetup = async (result: SetupResult) => {
    const playReadySound = result.avatarFiles ? prepareAvatarReadySound() : undefined;
    // This throws when the server did not save. The wizard then stays open and shows the error.
    await saveBodyProfile(await getIdToken(), result.bodyProfile);
    setBodyProfile(result.bodyProfile);
    chooseMood(result.mood);
    setWizardOpen(false);
    // The avatar is hidden while it is built. So the bubble about the body comes after the build.
    if (result.avatarFiles) await buildAvatar(result.avatarFiles, playReadySound);
    explainer.show('bodySized');
  };

  const updateBodyProfile = async (nextProfile: BodyProfile) => {
    // This throws when the server did not save. The Account sheet then stays open and shows the error.
    await saveBodyProfile(await getIdToken(), nextProfile);
    setBodyProfile(nextProfile);
    setSheet(current => (current === 'account' ? null : current));
    // Skip the bubble while a head build is running, so it does not replace the build-step bubble.
    if (buildStep === null) explainer.show('bodySized');
  };

  // Outfit feedback and webcam preview on the left, mirror controls on the right.
  const floaters = (
    <div className={'kit-floaters' + (side ? ' kit-floaters--free' : '')}>
      <div className="kit-floaters__feedback">
        {liveCamera
          ? <PipPreview stream={liveCamera.stream} message={liveCamera.error ?? 'Starting camera'} width={side ? 72 : 96} onClose={stopLive} />
          : null}
        {showMirrorFeedback ? <Button size="sm" aria-haspopup="dialog" onClick={openCritics}>Get outfit feedback</Button> : null}
      </div>
      <div className="kit-floaters__group">
        <BackdropPicker size="xs" value={preferences.mood} onChange={chooseMood} />
        <IconButton icon={musicOn ? 'volume-2' : 'volume-x'} label="Music" variant="chrome" size="sm" aria-pressed={musicOn} onClick={toggleMusic} />
        {signedIn ? (
          <IconButton
            icon={voiceState === 'off' ? 'mic-off' : 'mic'} label="Voice control" variant="chrome" size="sm"
            aria-pressed={voiceState !== 'off'} onClick={toggleVoice}
          />
        ) : null}
        {wornGarments.length ? <IconButton icon="eraser" label="Clear outfit" variant="chrome" size="sm" onClick={() => setOutfit(EMPTY_OUTFIT)} /> : null}
      </div>
    </div>
  );

  return (
    <div className="kit-stage" ref={stageRef} data-layout={layout} style={{ '--kit-side': inset.right + 'px' } as CSSProperties}>
      <MirrorViewport
        className="kit-mirror" mood={preferences.mood}
        style={{ '--mirror-inset-bottom': inset.bottom + 'px', '--mirror-inset-right': inset.right + 'px' } as CSSProperties}
        equippedGarments={wornGarments} isFitting={fittingCount > 0} buildStep={buildStep} livePose={livePose}
        renderAvatar={context => (
          <MannequinAvatar
            ref={avatarRef}
            onReadyChange={setAvatarReady}
            {...context}
            insetTop={side ? 52 : 64}
            insetBottom={inset.bottom}
            insetRight={inset.right}
            avatarHead={avatarHead}
            bodyProfile={bodyProfile}
          />
        )}
        onDropFiles={addClothes}
      >
        <TopBar
          signedIn={signedIn} avatarHead={avatarHead}
          onEditAvatar={() => setSheet('avatar')} onAccount={() => setSheet('account')} onSignIn={() => setWizardOpen(true)}
        />
        {voiceCaption ? <StatusCaption tone="primary" className="sg-status--pill kit-voice-caption">{voiceCaption}</StatusCaption> : null}
        {side ? floaters : null}
        <div className="kit-bottom" ref={dockRef}>
          {side ? null : floaters}
          <WardrobeDock
            layout={layout} garments={garments} outfit={outfit} filter={filter} onFilter={setFilter}
            tagFilter={tagFilter} onOpenTagFilter={() => setSheet('filter')}
            onToggle={toggleGarment} onRemove={setGarmentToRemove} onAddFiles={addClothes} onOpenAddSheet={() => setSheet('clothes')} live={liveCamera !== null} onToggleLive={toggleLive}
          />
          <ExplainerBubble shown={explainer.shown} place="wardrobe" />
        </div>
        {/* The small QR code button in the lower right corner of the page. product.css places it (.kit-qr-open). */}
        <IconButton
          icon="qr-code" label="Show QR code" variant="chrome" size="sm" className="kit-qr-open"
          aria-haspopup="dialog" onClick={() => setSheet('qr')}
        />
        <ExplainerBubble shown={explainer.shown} place="build" />
        <ExplainerBubble shown={explainer.shown} place="avatar" />
        {sheet === 'account' && signedIn ? (
          <AccountSheet
            email={session.email} bodyProfile={bodyProfile} onSaveBodyProfile={updateBodyProfile}
            onClose={() => setSheet(null)} onSignOut={onSignOut}
          />
        ) : null}
        {sheet === 'avatar' ? <EditAvatarSheet onClose={() => setSheet(null)} onBuild={buildAvatar} /> : null}
        {sheet === 'clothes' ? <AddClothesSheet onAddFiles={addClothes} onClose={() => setSheet(null)} /> : null}
        {sheet === 'filter' ? (
          <TagFilterSheet garments={garments} category={filter} selected={tagFilter} onChange={setTagFilter} onClose={() => setSheet(null)} />
        ) : null}
        {sheet === 'critics' ? (
          <CriticsSheet outfit={reviewedOutfit} signedIn={signedIn} captureOutfit={captureOutfit}
            unavailableReason={reviewUnavailable} getIdToken={getIdToken} onSignIn={onSignIn} onClose={() => setSheet(null)} />
        ) : null}
        {sheet === 'qr' ? <QrCodeSheet onClose={() => setSheet(null)} /> : null}
        {garmentToRemove ? (
          <RemoveGarmentSheet
            garment={garmentToRemove}
            onRemove={() => { removeGarment(garmentToRemove); setGarmentToRemove(null); }}
            onClose={() => setGarmentToRemove(null)}
          />
        ) : null}
      </MirrorViewport>
      {wizardOpen ? (
        <Onboarding
          signedIn={signedIn} signInError={signInError} initialMood={preferences.mood}
          onSignIn={onSignIn} onEnterDemo={() => setWizardOpen(false)} onDone={finishSetup}
          onOpenCritics={signedIn ? openCritics : undefined}
        />
      ) : null}
    </div>
  );
}
