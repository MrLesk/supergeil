import { useEffect, useState } from 'react';
import clubTrack from '../assets/soundtracks/club/concrete-pulse.mp3';
import galaTrack from '../assets/soundtracks/gala/satin-afterglow.mp3';
import streetTrack from '../assets/soundtracks/street/tramline-shuffle.mp3';
import type { Mood } from '../types';

// One instrumental loop per backdrop. To change a track: put the new file in src/assets/soundtracks/ and change its import above.
// A track must be cut to a whole number of bars, with no silence at its start or end, or the loop will have a break.
const TRACKS: Record<Mood, string> = {
  street: streetTrack,
  club: clubTrack,
  gala: galaTrack,
};

// 0 is silent, 1 is the full volume of the file.
const MUSIC_VOLUME = 0.5;

/**
 * Plays one track in an endless loop. Returns the function that stops it.
 *
 * This uses the Web Audio API and not an <audio> element. An <audio loop> leaves a short silence each time an MP3 file
 * starts again. Here the whole file is decoded into memory first, and the browser repeats the sound without a break.
 */
function playLoop(url: string, onError: (error: unknown) => void): () => void {
  // The browser allows the sound, because this runs right after the user's click on the music button or on a backdrop.
  const context = new AudioContext();
  const volume = context.createGain();
  volume.gain.value = MUSIC_VOLUME;
  volume.connect(context.destination);
  let stopped = false;

  fetch(url)
    .then(response => {
      if (!response.ok) throw new Error(`Could not load ${url}: ${response.status}`);
      return response.arrayBuffer();
    })
    .then(file => context.decodeAudioData(file))
    .then(sound => {
      // The user may have stopped the music while the file was loading.
      if (stopped) return;
      const source = context.createBufferSource();
      source.buffer = sound;
      source.loop = true;
      source.connect(volume);
      source.start();
    })
    .catch((error: unknown) => {
      // After a stop, a failure only means that the loading was cut short.
      if (!stopped) onError(error);
    });

  return () => {
    stopped = true;
    // Closing the context stops the sound and frees the decoded file.
    void context.close();
  };
}

/**
 * Background music for the mirror: while it is on, the track of the current backdrop plays in a loop.
 * The music starts off and is not saved. Browsers only allow sound after a click, so it cannot start by itself after a page reload.
 */
export function useBackdropMusic(mood: Mood) {
  const [musicOn, setMusicOn] = useState(false);

  // Runs when the music is switched on and when the backdrop changes. The cleanup stops the old track first.
  useEffect(() => {
    if (!musicOn) return;
    return playLoop(TRACKS[mood], error => {
      // The file did not load, or the browser could not decode it. Switch the button back to off, so it does not lie.
      console.error('Could not play the backdrop music', error);
      setMusicOn(false);
    });
  }, [mood, musicOn]);

  return { musicOn, toggleMusic: () => setMusicOn(on => !on) };
}
