import { Pause, Play } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { formatTime, loadPeaks } from '../lib/audio';
import Bars from './Bars';

const BAR_COUNT = 96;
const FLAT = Array<number>(BAR_COUNT).fill(0);

interface AudioPlayerProps {
  source: string | Blob;
  label: string;
  /** Recordings made in the browser do not report their own length. */
  duration?: number;
}

/** Waveform player. When `source` changes it carries on from the same moment. */
export default function AudioPlayer({ source, label, duration }: AudioPlayerProps) {
  const audio = useRef<HTMLAudioElement>(null);
  const [url, setUrl] = useState<string>();
  const [peaks, setPeaks] = useState(FLAT);
  const [isPlaying, setIsPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [mediaLength, setMediaLength] = useState(0);
  const resume = useRef({ time: 0, playing: false });

  useEffect(() => {
    if (typeof source === 'string') {
      setUrl(source);
      return;
    }
    const objectUrl = URL.createObjectURL(source);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [source]);

  useEffect(() => {
    let isCurrent = true;
    loadPeaks(source, BAR_COUNT).then(
      (loaded) => isCurrent && setPeaks(loaded),
      () => isCurrent && setPeaks(FLAT), // the browser cannot decode it, but may still play it
    );
    const element = audio.current;
    return () => {
      isCurrent = false;
      if (element) resume.current = { time: element.currentTime, playing: !element.paused };
    };
  }, [source]);

  // Animation frames move the playhead smoothly; `timeupdate` fires only 4 times a second.
  useEffect(() => {
    if (!isPlaying) return;
    let frame = requestAnimationFrame(function tick() {
      if (audio.current) setTime(audio.current.currentTime);
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [isPlaying]);

  const length = duration ?? mediaLength;

  const onLoaded = () => {
    const element = audio.current!;
    setMediaLength(Number.isFinite(element.duration) ? element.duration : 0);
    if (resume.current.time > 0) element.currentTime = resume.current.time;
    if (resume.current.playing) void element.play();
    resume.current = { time: 0, playing: false };
  };

  const toggle = () => {
    const element = audio.current!;
    if (element.paused) void element.play();
    else element.pause();
  };

  const seek = (value: number) => {
    audio.current!.currentTime = value;
    setTime(value);
  };

  return (
    <div className="player">
      <audio
        ref={audio}
        src={url}
        preload="metadata"
        onLoadedMetadata={onLoaded}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => seek(0)}
      />
      <button
        type="button"
        className="play"
        onClick={toggle}
        aria-label={`${isPlaying ? 'Pause' : 'Play'} ${label}`}
      >
        {isPlaying ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
      </button>
      <div className="track">
        <Bars peaks={peaks} progress={length ? time / length : 0} />
        <input
          type="range"
          min={0}
          max={length || 1}
          step={0.01}
          value={Math.min(time, length)}
          onChange={(event) => seek(Number(event.target.value))}
          aria-label={`Position in ${label}`}
          aria-valuetext={formatTime(time)}
        />
      </div>
      <span className="time">
        {formatTime(time)}
        {length > 0 && ` / ${formatTime(length)}`}
      </span>
    </div>
  );
}
