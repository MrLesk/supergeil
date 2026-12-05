import { useEffect, useReducer } from 'react';
import { EXPLAINER_BUBBLES, type BubbleId } from './explainerBubbles';

/** Every bubble stays on screen at least this long, so the presenter has time to talk about it. */
const MINIMUM_VISIBLE_MS = 12_000;

/** One bubble that is on screen, or that waits for its turn. */
export interface ShownBubble {
  id: BubbleId;
  /** URLs of pictures to draw in the bubble, for example the normalized face photos. Empty for most bubbles. */
  pictures: string[];
}

interface ExplainerState {
  /** The bubble on screen, or null. */
  shown: ShownBubble | null;
  /** True once the bubble on screen has had its minimum time. The next bubble then replaces it at once. */
  hadMinimumTime: boolean;
  /** Bubbles that wait until the one on screen has had its minimum time. Oldest first. */
  waiting: ShownBubble[];
}

type ExplainerAction =
  | { type: 'show'; bubble: ShownBubble }
  | { type: 'minimumTimeOver'; bubble: ShownBubble }
  | { type: 'clear' };

const NOTHING_SHOWN: ExplainerState = { shown: null, hadMinimumTime: false, waiting: [] };

function explainerReducer(state: ExplainerState, action: ExplainerAction): ExplainerState {
  switch (action.type) {
    case 'show': {
      const { bubble } = action;
      // The head build asks for the bubble of its step again every second. Only the first request counts.
      const alreadyAskedFor = state.shown?.id === bubble.id || state.waiting.some(waiting => waiting.id === bubble.id);
      if (alreadyAskedFor) return state;
      if (!state.shown || state.hadMinimumTime) return { shown: bubble, hadMinimumTime: false, waiting: [] };
      return { ...state, waiting: [...state.waiting, bubble] };
    }
    case 'minimumTimeOver': {
      // This timer belongs to a bubble that has already left.
      if (state.shown !== action.bubble) return state;
      const [next, ...stillWaiting] = state.waiting;
      if (next) return { shown: next, hadMinimumTime: false, waiting: stillWaiting };
      if (EXPLAINER_BUBBLES[state.shown.id].kind === 'result') return NOTHING_SHOWN;
      // A "step" bubble stays, because its work is still running. The next "show" replaces it.
      return { ...state, hadMinimumTime: true };
    }
    case 'clear':
      return NOTHING_SHOWN;
  }
}

export interface Explainer {
  /** The bubble to draw now, or null. Pass it to ExplainerBubble. */
  shown: ShownBubble | null;
  /**
   * Asks for a bubble. It appears at once, or after the bubbles that were asked for earlier.
   * Asking again for a bubble that is on screen or waiting does nothing.
   */
  show: (id: BubbleId, pictures?: string[]) => void;
  /**
   * Hides the bubble on screen at once, also before its minimum time, and forgets the waiting ones.
   * Call it when the work that the bubbles explain is over, for example at the end of an avatar build.
   */
  clear: () => void;
}

/**
 * Decides which explainer bubble is on screen. The rules:
 * - One bubble at a time. Each one stays at least MINIMUM_VISIBLE_MS.
 * - A bubble that is asked for during that time waits for its turn.
 * - After its minimum time, a "result" bubble leaves by itself. A "step" bubble stays until the next bubble
 *   comes. So every flow that shows a "step" bubble must end with a "result" bubble or with clear().
 *
 * show and clear only send a message to the reducer above. So an old copy of them, kept by a function that
 * runs for minutes (the avatar build), works the same as a new one.
 */
export function useExplainer(): Explainer {
  const [state, dispatch] = useReducer(explainerReducer, NOTHING_SHOWN);
  const { shown } = state;

  // Every bubble that appears gets its own timer for the minimum time.
  useEffect(() => {
    if (!shown) return;
    const timer = setTimeout(() => dispatch({ type: 'minimumTimeOver', bubble: shown }), MINIMUM_VISIBLE_MS);
    return () => clearTimeout(timer);
  }, [shown]);

  return {
    shown,
    show: (id, pictures = []) => dispatch({ type: 'show', bubble: { id, pictures } }),
    clear: () => dispatch({ type: 'clear' }),
  };
}
