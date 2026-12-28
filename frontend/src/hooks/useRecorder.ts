import { useCallback, useEffect, useRef, useState } from 'react';

const LEVEL_COUNT = 48;
const LEVEL_INTERVAL_MS = 80;
const FORMATS = ['audio/webm;codecs=opus', 'audio/mp4'];

interface Session {
  recorder: MediaRecorder;
  release: () => void;
}

/** Microphone recording with elapsed time and live levels. Calls `onDone` with the file. */
export function useRecorder(onDone: (file: File) => void) {
  const [isRecording, setIsRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [levels, setLevels] = useState<number[]>([]);
  const session = useRef<Session | null>(null);
  const isMounted = useRef(false);

  // Leaving the page or closing a dialog must turn the microphone off.
  useEffect(() => {
    isMounted.current = true;
    return () => {
      isMounted.current = false;
      session.current?.release();
      session.current = null;
    };
  }, []);

  const start = useCallback(async () => {
    if (session.current) return;
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      throw new Error('Microphone access was blocked. Allow it in your browser and try again.');
    }
    if (!isMounted.current || session.current) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }

    const context = new AudioContext();
    const analyser = context.createAnalyser();
    context.createMediaStreamSource(stream).connect(analyser);
    const samples = new Float32Array(analyser.fftSize);

    const mimeType = FORMATS.find((format) => MediaRecorder.isTypeSupported(format));
    const recorder = new MediaRecorder(stream, { mimeType });
    const chunks: Blob[] = [];
    const startedAt = performance.now();

    const timer = setInterval(() => {
      analyser.getFloatTimeDomainData(samples);
      const peak = samples.reduce((max, sample) => Math.max(max, Math.abs(sample)), 0);
      setLevels((previous) => [...previous, Math.min(1, peak * 2)].slice(-LEVEL_COUNT));
      setSeconds((performance.now() - startedAt) / 1000);
    }, LEVEL_INTERVAL_MS);

    const release = () => {
      clearInterval(timer);
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
    };

    recorder.ondataavailable = (event) => chunks.push(event.data);
    recorder.onstop = () => {
      if (!isMounted.current) return;
      release();
      session.current = null;
      setIsRecording(false);
      const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const extension = recorder.mimeType.includes('mp4') ? 'm4a' : 'webm';
      const name = `Recording ${time.replace(':', '.')}.${extension}`;
      onDone(new File(chunks, name, { type: recorder.mimeType }));
    };

    session.current = { recorder, release };
    setLevels([]);
    setSeconds(0);
    setIsRecording(true);
    recorder.start();
  }, [onDone]);

  const stop = useCallback(() => {
    if (session.current?.recorder.state === 'recording') session.current.recorder.stop();
  }, []);

  return { isRecording, seconds, levels, start, stop };
}
