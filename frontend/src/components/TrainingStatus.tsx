import { useState, useEffect, useRef } from 'react';
import { startTraining, getTrainingStatus, type TrainStatus } from '../lib/api';

interface TrainingStatusProps {
  targetId: string;
  canTrain: boolean;
  isModelReady: boolean;
  onTrainingStarted: () => void;
  onTrainingComplete: () => void;
}

export default function TrainingStatus({
  targetId,
  canTrain,
  isModelReady,
  onTrainingStarted,
  onTrainingComplete,
}: TrainingStatusProps) {
  const [status, setStatus] = useState<TrainStatus | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedEpochs, setSelectedEpochs] = useState<number>(50);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Cleanup polling on unmount
  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  const startPolling = (tid: string) => {
    if (pollRef.current) clearInterval(pollRef.current);
    pollRef.current = setInterval(async () => {
      try {
        const s = await getTrainingStatus(tid);
        setStatus(s);

        if (s.status === 'completed') {
          if (pollRef.current) clearInterval(pollRef.current);
          onTrainingComplete();
        } else if (s.status === 'failed') {
          if (pollRef.current) clearInterval(pollRef.current);
          setError(s.error_message || 'Training failed');
        }
      } catch (err: any) {
        // Polling error — don't stop, might be temporary
      }
    }, 1500);
  };

  // Check for existing model or active training on mount / targetId change
  useEffect(() => {
    const checkExisting = async () => {
      try {
        const s = await getTrainingStatus(targetId);
        setStatus(s);
        if (s.status === 'completed') {
          onTrainingComplete();
        } else if (s.status !== 'failed') {
          onTrainingStarted();
          startPolling(targetId);
        }
      } catch {
        setStatus(null);
      }
    };
    checkExisting();
  }, [targetId]);

  const handleStartTraining = async () => {
    setIsStarting(true);
    setError(null);
    setStatus({
      target_id: targetId,
      status: 'queued',
      current_epoch: 0,
      total_epochs: selectedEpochs,
      loss_g: 0,
      loss_d: 0,
      elapsed_seconds: 0,
      eta_seconds: 0,
      error_message: '',
      model_path: '',
    });

    try {
      await startTraining(targetId, { epochs: selectedEpochs });
      onTrainingStarted();
      setIsStarting(false);
      startPolling(targetId);
    } catch (err: any) {
      const errMsg = err.message || '';
      if (errMsg.includes('already in progress') || errMsg.includes('409')) {
        onTrainingStarted();
        setIsStarting(false);
        startPolling(targetId);
      } else {
        setError(errMsg || 'Failed to start training');
        setStatus(null);
        setIsStarting(false);
      }
    }
  };

  const progressPercent = status
    ? status.total_epochs > 0
      ? (status.current_epoch / status.total_epochs) * 100
      : 0
    : 0;

  const formatTime = (seconds: number): string => {
    if (seconds <= 0) return '--:--';
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${m}m ${s}s`;
  };

  const statusLabels: Record<string, string> = {
    queued: 'Queued',
    preprocessing: 'Preprocessing',
    extracting_features: 'Extracting Features',
    training: 'Training',
    building_index: 'Building Index',
    completed: 'Completed',
    failed: 'Failed',
  };

  return (
    <div className="training-card glass-card fade-in">
      <div className="card-header">
        <div className="step-badge step-1">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/>
            <path d="M12 15l-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2z"/>
          </svg>
        </div>
        <div>
          <h3>Model Training</h3>
          <span className="card-desc">Fine-tune the AI model on the target voice</span>
        </div>
      </div>

      {/* Start Training Button & Epoch Selector */}
      {canTrain && !status && (
        <div style={{ textAlign: 'center', padding: '16px 0' }}>
          <div style={{ marginBottom: '14px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}>
            <label style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Epochs:</label>
            <select
              value={selectedEpochs}
              onChange={(e) => setSelectedEpochs(Number(e.target.value))}
              style={{
                background: 'rgba(255, 255, 255, 0.08)',
                border: '1px solid rgba(255, 255, 255, 0.15)',
                color: 'var(--text-primary)',
                padding: '6px 12px',
                borderRadius: '8px',
                fontSize: '0.85rem',
                cursor: 'pointer',
                outline: 'none',
              }}
            >
              <option value={20} style={{ background: '#12131e' }}>20 epochs (Fast ~1-2 min)</option>
              <option value={50} style={{ background: '#12131e' }}>50 epochs (Recommended CPU ~3-5 min)</option>
              <option value={100} style={{ background: '#12131e' }}>100 epochs (Balanced ~8-10 min)</option>
              <option value={300} style={{ background: '#12131e' }}>300 epochs (Maximum Quality)</option>
            </select>
          </div>

          <button
            className="btn-primary"
            onClick={handleStartTraining}
            disabled={isStarting}
          >
            {isStarting ? 'Starting...' : `Start Training (${selectedEpochs} epochs)`}
          </button>
          <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '8px' }}>
            Selected: {selectedEpochs} epochs fine-tuning
          </p>
        </div>
      )}

      {/* Model Already Ready */}
      {isModelReady && status?.status === 'completed' && (
        <div style={{ textAlign: 'center', padding: '16px 0' }}>
          <div className="status-label completed" style={{ display: 'inline-block', marginBottom: '8px' }}>
            ✓ Model Ready
          </div>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
            Target voice model is trained and ready for conversion
          </p>
        </div>
      )}

      {/* Training Progress */}
      {status && status.status !== 'completed' && status.status !== 'failed' && (
        <>
          <div className="training-status-bar">
            <span className={`status-label ${status.status}`}>
              {statusLabels[status.status] || status.status}
            </span>
            <div className="progress-bar-container">
              <div
                className="progress-bar-fill"
                style={{ width: `${Math.max(progressPercent, 2)}%` }}
              />
            </div>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem', color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
              {progressPercent.toFixed(0)}%
            </span>
          </div>

          <div className="training-stats">
            <div className="stat-item">
              <div className="stat-value">{status.current_epoch}/{status.total_epochs}</div>
              <div className="stat-label">Epoch</div>
            </div>
            <div className="stat-item">
              <div className="stat-value">{status.loss_g.toFixed(4)}</div>
              <div className="stat-label">G Loss</div>
            </div>
            <div className="stat-item">
              <div className="stat-value">{status.loss_d.toFixed(4)}</div>
              <div className="stat-label">D Loss</div>
            </div>
            <div className="stat-item">
              <div className="stat-value">{formatTime(status.eta_seconds)}</div>
              <div className="stat-label">ETA</div>
            </div>
          </div>
        </>
      )}

      {/* Error */}
      {error && (
        <p style={{ color: 'var(--accent-rose)', fontSize: '0.85rem', marginTop: '12px', textAlign: 'center' }}>
          ⚠ {error}
        </p>
      )}
    </div>
  );
}
