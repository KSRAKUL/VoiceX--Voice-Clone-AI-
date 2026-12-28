import { Mic, RotateCcw, Square, Upload } from 'lucide-react';
import { useState, type DragEvent } from 'react';
import { useRecorder } from '../hooks/useRecorder';
import { errorMessage } from '../lib/api';
import { formatTime } from '../lib/audio';
import AudioPlayer from './AudioPlayer';
import Bars from './Bars';

interface AudioInputProps {
  file: File | null;
  onChange: (file: File | null) => void;
  label: string;
  hint: string;
  disabled?: boolean;
}

/** Record from the microphone, choose a file or drop one, then listen back. */
export default function AudioInput(props: AudioInputProps) {
  const { file, onChange, label, hint, disabled } = props;
  const { isRecording, seconds, levels, start, stop } = useRecorder(onChange);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState('');

  const accept = (candidate?: File) => {
    if (!candidate) return;
    setError('');
    onChange(candidate);
  };

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setIsDragging(false);
    accept(event.dataTransfer.files[0]);
  };

  const record = () => {
    setError('');
    start().catch((reason) => setError(errorMessage(reason)));
  };

  if (isRecording) {
    return (
      <div className="audio-input recording">
        <Bars peaks={levels} />
        <p className="timer" role="timer">{formatTime(seconds)}</p>
        <button type="button" className="button record" onClick={stop}>
          <Square fill="currentColor" /> Stop recording
        </button>
      </div>
    );
  }

  if (file) {
    return (
      <div className="audio-input loaded">
        <AudioPlayer source={file} label={label} />
        <div className="file-row">
          <span className="file-name">{file.name}</span>
          <button
            type="button"
            className="button quiet"
            onClick={() => onChange(null)}
            disabled={disabled}
          >
            <RotateCcw /> Replace
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      className={`audio-input empty ${isDragging ? 'dragging' : ''}`}
      onDragOver={(event) => {
        event.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={onDrop}
    >
      <div className="choices">
        <button type="button" className="button record" onClick={record}>
          <Mic /> Record
        </button>
        <label className="button outline">
          <Upload /> Choose a file
          <input
            type="file"
            className="visually-hidden"
            accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.aac,.webm"
            onChange={(event) => accept(event.target.files?.[0])}
          />
        </label>
      </div>
      <p className="hint">{hint}</p>
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
}
