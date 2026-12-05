// Voice control: starts voice sessions with GPT-Live, OpenAI's voice model, for the mirror.
//
// Why the browser needs this server: starting a session needs the secret OpenAI key. So the browser sends its half of
// the connection setup here (an "SDP offer": a text that describes its audio connection). This file adds the key and the
// session settings and asks OpenAI to start the session. OpenAI's answer goes back to the browser. From then on the
// browser and OpenAI exchange the audio directly. No audio passes through this server.
//
// Cost: OpenAI bills every started session per second until it is closed. Standby time costs less than active time.
// Only signed-in users can start one: the route in app.ts goes through forSignedInUser.
//
// The website's side is in web/src/voice/.
// Reference: https://developers.openai.com/api/docs/guides/realtime-webrtc (section "Connect a browser to GPT-Live")
//            https://developers.openai.com/api/docs/guides/decisions-voice

import { readOpenAiKey } from './config.ts';

const LIVE_SESSIONS_URL = 'https://api.openai.com/v1/live/sessions';

/** The voice model. It listens to the user and speaks. */
const VOICE_MODEL = 'gpt-live-1.1';
/** The model that answers the wardrobe questions. The Decisions API supports only this one. */
const DECISION_MODEL = 'gpt-6-luna';
/** After this many quiet seconds the session goes to standby. Speech wakes it up again. OpenAI allows 5 to 60. */
const STANDBY_AFTER_SECONDS = 20;

// Limits for what the browser may send. A normal offer has about 3,000 characters, and the website sends 3 questions.
const MAX_SDP_LENGTH = 20_000;
const MAX_QUESTIONS = 10;

// How the voice behaves. The headings "Backchannel policy", "Interruption policy" and "Delegation policy" are the ones
// OpenAI's prompting guide asks for (https://developers.openai.com/api/docs/guides/live-prompting). Keep them.
// "Backend" in this text is the website: it changes the outfit and reports back what happened.
// This wording was tested with a real session. Without the "stay silent until the backend reports" part, the voice
// said "the red dress is on now" for a dress that is not in the wardrobe.
const INSTRUCTIONS = `You are the voice of Supergeil, a fitting mirror. The user stands in front of the mirror and tells you which clothes their avatar should wear.

You do one thing only: you pass clothing requests to the backend and report its result. You are not a chat partner.

Speak in one short sentence. Be calm and friendly.

Backchannel policy: Do not use backchannels.

Interruption policy: Stop speaking when the user interrupts.

Delegation policy:
Backend tools:
- Wardrobe: knows the clothes in the user's wardrobe, puts them on the avatar and takes them off.

Delegate to the backend when:
- The user asks to wear, try, change or take off clothes.

Do not delegate when:
- The user is not asking for a change of the avatar's clothes.

After you delegate, stay silent until the backend reports what happened. Then tell the user that result in one short sentence.
Never say that clothes were changed before the backend reports it. You do not know what is in the wardrobe.

Respond only when the user asks to change the avatar's clothes. When the user says anything else, say nothing and keep listening.
Do not treat a cough, music, or nearby conversation as a new request.`;

/** What the browser sends to start a voice session. */
export interface VoiceSessionRequest {
  /** The browser's SDP offer. */
  sdp: string;
  /** The wardrobe questions for the Decisions API. The website builds them in web/src/voice/outfitQuestions.ts. */
  questions: object[];
}

/** OpenAI's SDP answer for the browser, or why the session did not start (with the HTTP status for our own answer). */
export type VoiceSessionResult = { sdp: string } | { error: string; status: number };

/** Starts one voice session. The real one is startVoiceSessionAtOpenAi below; the tests pass a fake. */
export type StartVoiceSession = (request: VoiceSessionRequest) => Promise<VoiceSessionResult>;

/**
 * Checks data that came from outside, such as a request body.
 * Returns the request, or a message that says what is wrong. Fields it does not know are dropped.
 */
export function parseVoiceSessionRequest(input: unknown): { request: VoiceSessionRequest } | { error: string } {
  if (typeof input !== 'object' || input === null) return { error: 'Send sdp and questions as JSON.' };
  const { sdp, questions } = input as Record<string, unknown>;

  if (typeof sdp !== 'string' || !sdp.trim() || sdp.length > MAX_SDP_LENGTH) {
    return { error: `sdp must be a text of at most ${MAX_SDP_LENGTH} characters.` };
  }
  const isListOfObjects = Array.isArray(questions) && questions.every(question => typeof question === 'object' && question !== null);
  if (!isListOfObjects || questions.length < 1 || questions.length > MAX_QUESTIONS) {
    return { error: `questions must be a list of 1 to ${MAX_QUESTIONS} objects.` };
  }
  return { request: { sdp, questions } };
}

/** The SDP answer in OpenAI's reply ({ transport: { sdp } }), or null when the reply has none. */
function sdpAnswerIn(reply: unknown): string | null {
  const transport = typeof reply === 'object' && reply !== null && 'transport' in reply ? reply.transport : null;
  const sdp = typeof transport === 'object' && transport !== null && 'sdp' in transport ? transport.sdp : null;
  return typeof sdp === 'string' ? sdp : null;
}

/**
 * Asks OpenAI to start a voice session for the browser's offer.
 *
 * SECRET: the OpenAI key is used only for this one call. Never put it in an answer to the browser or in a log line.
 */
export const startVoiceSessionAtOpenAi: StartVoiceSession = async ({ sdp, questions }) => {
  const openAiKey = readOpenAiKey();
  if (!openAiKey) return { status: 503, error: 'Voice is not set up. Add OPENAI_KEY to the .env file in the repo root.' };

  const session = {
    model: VOICE_MODEL,
    instructions: INSTRUCTIONS,
    // Wait for speech before the model starts to work, and go back to standby when it is quiet.
    wake_policy: { type: 'speech' },
    idle_timeout_s: STANDBY_AFTER_SECONDS,
    // "decisions": GPT-Live hands every clothing request to the Decisions API, which answers the wardrobe questions.
    // The answers arrive in the browser as "decision.event".
    delegation: { type: 'decisions', decisions: { model: DECISION_MODEL, questions } },
  };

  let response: Awaited<ReturnType<typeof fetch>>;
  try {
    response = await fetch(LIVE_SESSIONS_URL, {
      method: 'POST',
      headers: { Authorization: `Bearer ${openAiKey}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ session, transport: { type: 'webrtc', sdp } }),
    });
  } catch {
    return { status: 502, error: 'OpenAI could not be reached.' };
  }

  const reply: unknown = await response.json().catch(() => null);
  const answerSdp = sdpAnswerIn(reply);
  if (!response.ok || !answerSdp) {
    // OpenAI's reply says what was wrong, for example a setting it does not accept. It does not contain the key.
    console.error(`OpenAI did not start the voice session (status ${response.status}).`, reply);
    return { status: 502, error: 'OpenAI did not start the voice session.' };
  }
  return { sdp: answerSdp };
};
