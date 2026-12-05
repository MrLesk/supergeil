// Small choices the mirror remembers per user, in this browser's localStorage.
// The server (see bodyProfile.ts) would be the better home for them: then they would follow the user to other devices.

import type { Mood } from '../types';

export interface Preferences {
  /** The chosen backdrop. */
  mood: Mood;
  /** This mirror has completed an avatar build for the current user. */
  avatarBuilt: boolean;
}

const MOODS: Mood[] = ['street', 'club', 'gala'];
const DEFAULTS: Preferences = { mood: 'street', avatarBuilt: false };

// userKey is the Auth0 user id, or 'demo' for the demo studio.
const storageKey = (userKey: string) => 'supergeil.preferences.' + userKey;

export function loadPreferences(userKey: string): Preferences {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey(userKey)) ?? '{}');
    // Stored data can be old or edited by hand, so check every field.
    return { mood: MOODS.includes(saved.mood) ? saved.mood : DEFAULTS.mood, avatarBuilt: saved.avatarBuilt === true };
  } catch {
    return DEFAULTS;
  }
}

export function savePreferences(userKey: string, preferences: Preferences): void {
  try {
    localStorage.setItem(storageKey(userKey), JSON.stringify(preferences));
  } catch {
    // Storage can be full or blocked (private browsing). The choice then lasts until the page reloads.
  }
}
