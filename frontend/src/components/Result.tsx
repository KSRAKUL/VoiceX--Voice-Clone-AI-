import { Download } from 'lucide-react';
import { useState } from 'react';
import type { Conversion } from '../lib/api';
import AudioPlayer from './AudioPlayer';

/** The converted audio, with a switch to compare it with the original at the same moment. */
export default function Result({ conversion }: { conversion: Conversion }) {
  const [showOriginal, setShowOriginal] = useState(false);
  const { name, voice_name, audio_url, original_url, duration } = conversion;

  return (
    <div className="result">
      <div className="result-bar">
        <div className="compare" role="group" aria-label="Compare">
          <button type="button" aria-pressed={!showOriginal} onClick={() => setShowOriginal(false)}>
            {voice_name}
          </button>
          <button type="button" aria-pressed={showOriginal} onClick={() => setShowOriginal(true)}>
            Original
          </button>
        </div>
        <a className="button dark" href={audio_url} download={`${name} (${voice_name}).wav`}>
          <Download /> Download
        </a>
      </div>
      <AudioPlayer
        source={showOriginal ? original_url : audio_url}
        label={showOriginal ? 'original' : 'converted speech'}
        duration={duration}
      />
    </div>
  );
}
