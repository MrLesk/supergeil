import { readOpenAiKey } from './config.ts';

const RESPONSES_URL = 'https://api.openai.com/v1/responses';
const MODEL = 'gpt-5.4-mini';
export const MAX_OUTFIT_IMAGE_BYTES = 512 * 1024;

const PERSONAS = {
  cruella: 'Cruella de Vil. Theatrical, sharp and irreverent. Notice drama, contrast and whether one piece commands attention.',
  anna: 'Anna Wintour. Brief, cool and decisive. Find a clear editorial point of view and suggest one edit.',
  karl: 'Karl Lagerfeld. Dry, exacting and analytical. Judge the lines, layering and overall silhouette.',
  coco: 'Coco Chanel. Composed, assured and concise. Look for an easy silhouette, balance and one detail that is worth keeping.',
  law: 'Law Roach. Confident, vivid and intentional. Read the look as an entrance and build a visual story from what is already there.',
  iris: 'Iris Apfel. Playful, curious and expressive. Notice colour or texture and suggest one personal, unexpected touch.',
};

export type CriticId = keyof typeof PERSONAS;
type CritiqueNotes = Record<CriticId, string>;
type ReviewResult = { critiques: CritiqueNotes } | { status: number; error: string };
export type ReviewOutfit = (image: Buffer, signal: AbortSignal) => Promise<ReviewResult>;

const INSTRUCTIONS = `You are writing six imagined fashion critiques of the same outfit shown on a 3D fitting-mirror mannequin.
Use the voice and styling priorities of each critic described in the response schema. These are imagined impressions, never real quotations.
Look at the image. For each critic, comment on a visible relationship between the pieces, such as colour, contrast, layering, length or silhouette, then give one concrete styling change. If only one piece is visible, discuss that piece and what would complement it. Write about 25 to 35 words per critic in plain English, with no labels or scores.
Vary the observations and recommendations across the six critics. It's fine for critics to disagree. Ground every observation in what is visible. Treat obscured details as uncertain. The bare areas of the clay mannequin, its pose, and the studio background are not clothes. Do not invent existing garments, accessories, fabric composition, brands, or fit measurements. Keep the focus on the styling, not the person's body.`;

const CRITIQUE_SCHEMA = {
  type: 'object',
  properties: Object.fromEntries(Object.entries(PERSONAS).map(([key, description]) => [key, { type: 'string', description }])),
  required: Object.keys(PERSONAS),
  additionalProperties: false,
};

export function isOutfitJpeg(body: unknown): body is Buffer {
  return Buffer.isBuffer(body) && body.length >= 5 && body.length <= MAX_OUTFIT_IMAGE_BYTES &&
    body[0] === 0xff && body[1] === 0xd8 && body[2] === 0xff && body.at(-2) === 0xff && body.at(-1) === 0xd9;
}

export function isCriticId(value: unknown): value is CriticId {
  return typeof value === 'string' && Object.hasOwn(PERSONAS, value);
}

function readCritiques(reply: unknown): CritiqueNotes | null {
  if (!reply || typeof reply !== 'object' || !('status' in reply) || reply.status !== 'completed' ||
      !('output' in reply) || !Array.isArray(reply.output)) return null;
  const output = reply.output as Array<{ type?: string; content?: Array<{ type?: string; text?: unknown }> }>;
  const message = output.find(item => item?.type === 'message');
  const text = Array.isArray(message?.content) ? message.content.find(item => item?.type === 'output_text')?.text : undefined;
  if (typeof text !== 'string') return null;
  const notes: unknown = JSON.parse(text);
  if (!notes || typeof notes !== 'object') return null;
  const entries = notes as Record<string, unknown>;
  const keys = Object.keys(PERSONAS);
  if (Object.keys(entries).length !== keys.length || !keys.every(key => typeof entries[key] === 'string' && entries[key].trim())) return null;
  return Object.fromEntries(keys.map(key => [key, (entries[key] as string).trim()])) as CritiqueNotes;
}

/** Review the avatar image in memory. The browser never receives the OpenAI key. */
export const reviewOutfitAtOpenAi: ReviewOutfit = async (image, signal) => {
  const key = readOpenAiKey();
  if (!key) return { status: 503, error: 'Outfit feedback is not set up on this server.' };

  try {
    const response = await fetch(RESPONSES_URL, {
      method: 'POST',
      headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
      signal: AbortSignal.any([signal, AbortSignal.timeout(35_000)]),
      body: JSON.stringify({
        model: MODEL,
        store: false,
        max_output_tokens: 1200,
        instructions: INSTRUCTIONS,
        input: [{ role: 'user', content: [{ type: 'input_image', image_url: `data:image/jpeg;base64,${image.toString('base64')}`, detail: 'high' }] }],
        text: { format: { type: 'json_schema', name: 'outfit_critiques', strict: true, schema: CRITIQUE_SCHEMA } },
      }),
    });
    if (response.ok) {
      const critiques = readCritiques(await response.json());
      if (critiques) return { critiques };
    }
    console.warn('OpenAI did not return six outfit critiques.', response.status, response.headers.get('x-request-id'));
  } catch (error) {
    if (!signal.aborted) console.warn('Outfit feedback request failed.', error instanceof Error ? error.name : 'Unknown error');
  }
  return { status: 502, error: 'The critics could not review this image. Try again.' };
};
