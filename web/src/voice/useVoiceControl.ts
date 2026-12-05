import { useEffect, useRef, useState } from 'react';
import type { Garment, Outfit } from '../types';
import { openLiveSession, VoiceStartError, type LiveEvent, type LiveSession } from './liveSession';
import { buildOutfitQuestions, readOutfitAnswers } from './outfitQuestions';

/** off: the microphone is off. starting: asking for the microphone and connecting. on: the mirror listens. */
export type VoiceState = 'off' | 'starting' | 'on';

// How long the mirror shows what it did, or why voice stopped.
const CAPTION_MS = 7000;

interface VoiceControlOptions {
  /** The wardrobe. The user can ask for every garment in it that is ready. */
  garments: Garment[];
  /** The Auth0 ID token for our server. Voice works only for signed-in users. */
  getIdToken: () => Promise<string>;
  /** Called with what the user asked for: per category a garment id to put on, or null to wear nothing there. */
  onOutfitChange: (changes: Partial<Outfit>) => void;
}

/**
 * The answers in a "decision.event", with the id GPT-Live gave the request. Null for every other event.
 * The answers are passed on as they arrived; readOutfitAnswers checks them.
 */
function finishedDecision(event: LiveEvent): { delegationId: string; answers: unknown } | null {
  const inner = event.event as { type?: unknown; decision?: { answers?: unknown } } | undefined;
  if (event.type !== 'decision.event' || typeof event.delegation_id !== 'string' || inner?.type !== 'decision.completed') return null;
  return { delegationId: event.delegation_id, answers: inner.decision?.answers };
}

/**
 * Voice control for the outfit: "I want to wear the blue hoodie and the jeans."
 *
 * How one request travels:
 * 1. GPT-Live hears the user and hands the request to the Decisions API, with the questions from outfitQuestions.ts.
 * 2. The answers arrive here as a "decision.event". readOutfitAnswers turns them into outfit changes and a report.
 * 3. onOutfitChange dresses the avatar. The report goes back to GPT-Live, which says it to the user.
 *
 * GPT-Live never changes the outfit itself and does not know the wardrobe. It only says what this hook reports.
 */
export function useVoiceControl({ garments, getIdToken, onOutfitChange }: VoiceControlOptions) {
  const [voiceState, setVoiceState] = useState<VoiceState>('off');
  const [voiceCaption, setVoiceCaption] = useState<string | null>(null);

  // The running session and the questions GPT-Live has for it (as JSON text, to compare them cheaply).
  const session = useRef<LiveSession | null>(null);
  const sentQuestions = useRef('');
  // Changes on every start and stop. A start that finishes late compares it to see that it is no longer wanted.
  const startCount = useRef(0);
  // The events arrive long after the render that started the session. This ref gives them the newest wardrobe and callback.
  const latest = useRef({ garments, onOutfitChange });
  latest.current = { garments, onOutfitChange };

  const stopVoice = (caption: string | null = null) => {
    startCount.current += 1;
    session.current?.close();
    session.current = null;
    setVoiceState('off');
    setVoiceCaption(caption);
  };

  const onEvent = (event: LiveEvent) => {
    // GPT-Live accepts commands only after this event.
    if (event.type === 'session.started') {
      setVoiceState('on');
      setVoiceCaption('Listening. Say what you want to wear.');
    }
    if (event.type === 'error') console.error('GPT-Live reported an error', event.error);

    const decision = finishedDecision(event);
    if (!decision) return;
    const { changes, report } = readOutfitAnswers(decision.answers, latest.current.garments);
    if (Object.keys(changes).length) latest.current.onOutfitChange(changes);
    setVoiceCaption(report);
    // "commentary" is text GPT-Live says aloud in its own words. The delegation id ties it to the user's request.
    session.current?.send({ type: 'session.commentary.append', delegation_id: decision.delegationId, content: report });
  };

  const startVoice = async () => {
    const thisStart = (startCount.current += 1);
    setVoiceState('starting');
    setVoiceCaption(null);
    const questions = buildOutfitQuestions(latest.current.garments);
    try {
      const live = await openLiveSession({
        idToken: await getIdToken(),
        questions,
        onEvent,
        onEnded: () => stopVoice('Voice stopped'),
      });
      // The user may have turned voice off while the browser asked for the microphone.
      if (startCount.current !== thisStart) {
        live.close();
        return;
      }
      session.current = live;
      sentQuestions.current = JSON.stringify(questions);
    } catch (error) {
      if (startCount.current !== thisStart) return;
      console.error('Voice control did not start', error);
      stopVoice(error instanceof VoiceStartError ? error.message : 'Voice is not available');
    }
  };

  const toggleVoice = () => {
    if (voiceState === 'off') startVoice();
    else stopVoice();
  };

  // While voice is on, tell GPT-Live when the wardrobe changes, so new garments can be asked for and removed ones cannot.
  useEffect(() => {
    if (voiceState !== 'on') return;
    const questions = buildOutfitQuestions(garments);
    const questionsAsText = JSON.stringify(questions);
    if (questionsAsText === sentQuestions.current) return;
    sentQuestions.current = questionsAsText;
    // The delegation type must be repeated in an update. OpenAI rejects the event without it.
    session.current?.send({ type: 'session.update', session: { delegation: { type: 'decisions', decisions: { questions } } } });
  }, [voiceState, garments]);

  // The caption goes away by itself.
  useEffect(() => {
    if (voiceCaption === null) return;
    const timer = setTimeout(() => setVoiceCaption(null), CAPTION_MS);
    return () => clearTimeout(timer);
  }, [voiceCaption]);

  // When the studio goes away: end the session, so the microphone turns off and OpenAI stops billing.
  useEffect(() => () => session.current?.close(), []);

  return { voiceState, voiceCaption, toggleVoice };
}
