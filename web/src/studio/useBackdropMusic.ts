import { useEffect, useState } from 'react';
import clubTrack from '../assets/soundtracks/club/concrete-pulse.mp3';
import galaTrack from '../assets/soundtracks/gala/satin-afterglow.mp3';
import streetTrack from '../assets/soundtracks/street/tramline-shuffle.mp3';
import type { Mood } from '../types';

// One instrumental loop per backdrop. To change a track: put the new file in src/assets/soundtracks/ and change its import above.
const TRACKS: Record<Mood, string> = {
  street: streetTrack,
  club: clubTrack,
  gala: galaTrack,
};

// 0 is silent, 1 is the full volume of the file.
const MUSIC_VOLUME = 0.5;

/**
 * Background music for the mirror: while it is on, the track of the current backdrop plays in a loop.
 * The music starts off and is not saved. Browsers only allow sound after a click, so it cannot start by itself after a page reload.
 */
export function useBackdropMusic(mood: Mood) {
  const [musicOn, setMusicOn] = useState(false);

  // Runs when the music is switched on and when the backdrop changes. The cleanup stops the old track first.
  useEffect(() => {
    if (!musicOn) return;
    const audio = new Audio(TRACKS[mood]);
    audio.loop = true;
    audio.volume = MUSIC_VOLUME;
    audio.play().catch((error: unknown) => {
      // AbortError is normal: the cleanup below paused this track before it could start.
      if (error instanceof DOMException && error.name === 'AbortError') return;
      // The browser refused to play, or the file did not load. Switch the button back to off, so it does not lie.
      console.error('Could not play the backdrop music', error);
      setMusicOn(false);
    });
    return () => audio.pause();
  }, [mood, musicOn]);

  return { musicOn, toggleMusic: () => setMusicOn(on => !on) };
}
