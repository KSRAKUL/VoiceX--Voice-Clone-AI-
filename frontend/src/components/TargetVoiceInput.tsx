import { useState, useRef, useCallback } from 'react';
import { uploadTarget, type RecordingResult } from '../lib/api';
import MicRecorder from './MicRecorder';

interface TargetVoiceInputProps {
  onUploaded: (id: string, duration: number) => void;
  targetId: string | null;
  duration: number;
}

export default function TargetVoiceInput({ onUploaded, targetId, duration }: TargetVoiceInputProps) {
  const [activeTab, setActiveTab] = useState<'upload' | 'record'>('upload');
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(async (file: File) => {
    setIsUploading(true);
    setUploadError(null);
    setFileName(file.name);

    try {
      const res = await uploadTarget(file);
      onUploaded(res.id, res.duration);
    } catch (err: any) {
      setUploadError(err.message || 'Upload failed');
      setFileName(null);
    } finally {
      setIsUploading(false);
    }
  }, [onUploaded]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const handleRecordingComplete = (result: RecordingResult) => {
    onUploaded(result.id, result.duration);
  };

  return (
    <div className="voice-input-card glass-card fade-in">
      <div className="card-header">
        <div className="step-badge step-1">1</div>
        <div>
          <h3>Target Voice</h3>
          <span className="card-desc">The voice you want to sound like</span>
        </div>
      </div>

      {/* Tabs */}
      <div className="tabs">
        <button
          className={`tab-btn ${activeTab === 'upload' ? 'active' : ''}`}
          onClick={() => setActiveTab('upload')}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
          Upload File
        </button>
        <button
          className={`tab-btn ${activeTab === 'record' ? 'active' : ''}`}
          onClick={() => setActiveTab('record')}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/></svg>
          Record Live
        </button>
      </div>

      {/* Upload Tab */}
      {activeTab === 'upload' && (
        <>
          {targetId ? (
            <div className="file-info">
              <svg className="file-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>
              <div className="file-details">
                <div className="file-name">{fileName || "Recorded Target Voice"}</div>
                <div className="file-meta">Duration: {duration.toFixed(1)}s • ID: {targetId}</div>
              </div>
            </div>
          ) : (
            <div
              className={`file-upload-zone ${isDragOver ? 'drag-over' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setIsDragOver(true); }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <svg className="upload-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                <polyline points="17 8 12 3 7 8"/>
                <line x1="12" y1="3" x2="12" y2="15"/>
              </svg>
              <p>{isUploading ? 'Processing...' : 'Drop audio file here or click to browse'}</p>
              <span className="formats">WAV • MP3 • M4A • FLAC • OGG (5-15 min recommended)</span>
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.mp3,.m4a,.flac,.ogg,.aac,.wma"
                onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); }}
              />
            </div>
          )}
          {uploadError && (
            <p style={{ color: 'var(--accent-rose)', fontSize: '0.8rem', marginTop: '8px' }}>
              ⚠ {uploadError}
            </p>
          )}
        </>
      )}

      {/* Record Tab */}
      {activeTab === 'record' && (
        <MicRecorder
          type="target"
          onRecordingComplete={handleRecordingComplete}
          existingId={targetId || undefined}
        />
      )}
    </div>
  );
}
