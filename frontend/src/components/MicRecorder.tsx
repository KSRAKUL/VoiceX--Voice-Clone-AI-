import { useState, useRef, useEffect, useCallback } from 'react';
import { AudioRecorder, type RecordingResult } from '../lib/api';

interface MicRecorderProps {
  type: 'target' | 'source';
  onRecordingComplete: (result: RecordingResult) => void;
  existingId?: string;
}

export default function MicRecorder({ type, onRecordingComplete, existingId }: MicRecorderProps) {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [chunksReceived, setChunksReceived] = useState(0);
  const recorderRef = useRef<AudioRecorder | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animFrameRef = useRef<number>(0);
  const analyserRef = useRef<AnalyserNode | null>(null);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, []);

  // Draw waveform visualization
  const drawWaveform = useCallback(() => {
    if (!analyserRef.current || !canvasRef.current) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const analyser = analyserRef.current;
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    const draw = () => {
      animFrameRef.current = requestAnimationFrame(draw);
      analyser.getByteTimeDomainData(dataArray);

      ctx.fillStyle = 'rgba(15, 13, 26, 0.3)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      ctx.lineWidth = 2;
      ctx.strokeStyle = '#8b5cf6';
      ctx.beginPath();

      const sliceWidth = canvas.width / bufferLength;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }

      ctx.lineTo(canvas.width, canvas.height / 2);
      ctx.stroke();
    };

    draw();
  }, []);

  const startRecording = async () => {
    setError(null);
    setChunksReceived(0);
    setElapsed(0);

    try {
      const recorder = new AudioRecorder();
      recorder.onChunkReceived = (count) => setChunksReceived(count);

      await recorder.startRecording(type, existingId);
      recorderRef.current = recorder;
      setIsRecording(true);

      // Start timer
      timerRef.current = setInterval(() => {
        setElapsed((prev) => prev + 1);
      }, 1000);

      // Start waveform visualization
      const stream = recorder.getStream();
      if (stream && canvasRef.current) {
        const audioCtx = new AudioContext();
        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 2048;
        source.connect(analyser);
        analyserRef.current = analyser;
        drawWaveform();
      }
    } catch (err: any) {
      setError(err.message || 'Failed to start recording');
    }
  };

  const stopRecording = async () => {
    if (!recorderRef.current) return;

    // Stop timer
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }

    // Stop waveform
    if (animFrameRef.current) {
      cancelAnimationFrame(animFrameRef.current);
      animFrameRef.current = 0;
    }

    try {
      const result = await recorderRef.current.stopRecording();
      setIsRecording(false);
      onRecordingComplete(result);
    } catch (err: any) {
      setError(err.message || 'Failed to stop recording');
      setIsRecording(false);
    }
  };

  const formatTime = (seconds: number): string => {
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  return (
    <div className="mic-recorder">
      {/* Record Button */}
      <button
        className={`record-btn ${isRecording ? 'recording' : ''}`}
        onClick={isRecording ? stopRecording : startRecording}
        title={isRecording ? 'Stop recording' : 'Start recording'}
      >
        {isRecording ? (
          <div className="rec-dot" />
        ) : (
          <svg className="mic-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
            <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
            <line x1="12" y1="19" x2="12" y2="23"/>
            <line x1="8" y1="23" x2="16" y2="23"/>
          </svg>
        )}
      </button>

      {/* Timer */}
      {isRecording && (
        <div className="recording-timer">{formatTime(elapsed)}</div>
      )}

      {/* Hint */}
      <p className="recording-hint">
        {isRecording
          ? `Recording... (${chunksReceived} chunks sent)`
          : type === 'target'
            ? 'Record 5-15 minutes for best results'
            : 'Click to start recording'
        }
      </p>

      {/* Waveform */}
      <canvas
        ref={canvasRef}
        className="waveform-canvas"
        width={400}
        height={60}
        style={{ display: isRecording ? 'block' : 'none' }}
      />

      {/* Error */}
      {error && (
        <p style={{ color: 'var(--accent-rose)', fontSize: '0.8rem', marginTop: '8px' }}>
          ⚠ {error}
        </p>
      )}
    </div>
  );
}
