import { useEffect, useRef, useState } from 'react';
import type { CriticId } from './critics';

type Playback =
  | { critic: CriticId; status: 'loading' | 'playing' }
  | { critic: CriticId; status: 'error'; message: string };

/** Speak only on request, and keep each clip in this pop-up so it can be replayed. */
export function useCriticSpeech(getIdToken: () => Promise<string>) {
  const [playback, setPlayback] = useState<Playback | null>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const request = useRef<AbortController | null>(null);
  const clips = useRef(new Map<CriticId, string>());

  useEffect(() => {
    const audio = audioRef.current;
    const urls = clips.current;
    return () => {
      request.current?.abort();
      audio?.pause();
      urls.forEach(url => URL.revokeObjectURL(url));
      urls.clear();
    };
  }, []);

  const stop = () => {
    request.current?.abort();
    audioRef.current?.pause();
    setPlayback(null);
  };

  const listen = async (critic: CriticId, text: string) => {
    const audio = audioRef.current;
    if (!audio) return;
    stop();
    if (playback?.critic === critic && playback.status === 'playing') {
      return;
    }

    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    try {
      let url = clips.current.get(critic);
      if (!url) {
        setPlayback({ critic, status: 'loading' });
        const idToken = await getIdToken();
        if (signal.aborted) return;
        const response = await fetch('/api/critics/speech', {
          method: 'POST',
          headers: { Authorization: `Bearer ${idToken}`, 'Content-Type': 'application/json' },
          body: JSON.stringify({ critic, text }),
          signal,
        });
        if (!response.ok) {
          const answer = await response.json().catch(() => null) as { error?: string } | null;
          throw new Error(answer?.error || 'Audio is unavailable. Try again.');
        }
        const clip = await response.blob();
        if (signal.aborted) return;
        if (!clip.size || !clip.type.startsWith('audio/')) throw new Error('Audio is unavailable. Try again.');
        url = URL.createObjectURL(clip);
        clips.current.set(critic, url);
      }
      audio.src = url;
      await audio.play();
      if (!signal.aborted && !audio.ended) setPlayback({ critic, status: 'playing' });
    } catch (error) {
      if (signal.aborted) return;
      const message = error instanceof Error && error.name === 'NotAllowedError'
        ? 'Audio is ready. Select Listen again to play it.'
        : error instanceof Error ? error.message : 'Audio is unavailable. Try again.';
      setPlayback({ critic, status: 'error', message });
    }
  };

  const finish = () => {
    if (audioRef.current?.ended) setPlayback(null);
  };

  return { audioRef, playback, listen, stop, finish };
}
