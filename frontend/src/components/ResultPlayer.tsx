import { getAudioUrl } from '../lib/api';

interface ResultPlayerProps {
  outputUrl: string;
  duration: number;
}

export default function ResultPlayer({ outputUrl, duration }: ResultPlayerProps) {
  const fullUrl = getAudioUrl(outputUrl);

  return (
    <div className="result-card glass-card fade-in">
      <div className="result-header">
        <h3>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="var(--accent-emerald)" strokeWidth="2" style={{ verticalAlign: 'middle', marginRight: '8px' }}>
            <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
            <polyline points="22 4 12 14.01 9 11.01"/>
          </svg>
          Converted Audio
        </h3>
        <a
          className="download-btn"
          href={fullUrl}
          download={`voicex_converted_${Date.now()}.wav`}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="7 10 12 15 17 10"/>
            <line x1="12" y1="15" x2="12" y2="3"/>
          </svg>
          Download WAV
        </a>
      </div>

      <div className="audio-player">
        <audio controls src={fullUrl} style={{ width: '100%' }}>
          Your browser does not support the audio element.
        </audio>
        <div style={{ marginTop: '12px', display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
          <span>Duration: {duration.toFixed(1)}s</span>
          <span>Format: WAV 40kHz</span>
        </div>
      </div>
    </div>
  );
}
