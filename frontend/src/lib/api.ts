/**
 * Voice X AI — API Client
 *
 * Type-safe API client for communicating with the FastAPI backend.
 */

const API_BASE = 'http://localhost:8000/api';
const WS_BASE = 'ws://localhost:8000/api';

// ============================================================
// Types
// ============================================================

export interface UploadResponse {
  id: string;
  duration: number;
  sample_rate: number;
  message: string;
}

export interface TrainRequest {
  epochs?: number;
  batch_size?: number;
  learning_rate?: number;
}

export interface TrainResponse {
  target_id: string;
  status: string;
  total_epochs: number;
  message: string;
}

export interface TrainStatus {
  target_id: string;
  status: 'queued' | 'preprocessing' | 'extracting_features' | 'training' | 'building_index' | 'completed' | 'failed';
  current_epoch: number;
  total_epochs: number;
  loss_g: number;
  loss_d: number;
  elapsed_seconds: number;
  eta_seconds: number;
  error_message: string;
  model_path: string;
}

export interface ConvertRequest {
  target_id: string;
  source_id: string;
  index_rate?: number;
  pitch_shift?: number;
}

export interface ConvertResponse {
  output_id: string;
  output_url: string;
  duration: number;
  target_id: string;
  source_id: string;
  message: string;
}

export interface HistoryEntry {
  output_id: string;
  target_id: string;
  source_id: string;
  output_url: string;
  duration: number;
  index_rate: number;
  pitch_shift: number;
  timestamp: number;
}

export interface HealthCheck {
  status: string;
  device: string;
  cuda_available: boolean;
  gpu_name: string | null;
  checkpoints: {
    hubert: boolean;
    rmvpe: boolean;
    pretrained_g: boolean;
    pretrained_d: boolean;
  };
}

// ============================================================
// API Functions
// ============================================================

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${endpoint}`, options);
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(error.detail || `API error: ${res.status}`);
  }
  return res.json();
}

/** Upload target voice audio file */
export async function uploadTarget(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  return request('/upload-target', { method: 'POST', body: formData });
}

/** Upload source voice audio file */
export async function uploadSource(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  return request('/upload-source', { method: 'POST', body: formData });
}

/** Start training on a target voice */
export async function startTraining(targetId: string, params?: TrainRequest): Promise<TrainResponse> {
  return request(`/train/${targetId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params || {}),
  });
}

/** Poll training status */
export async function getTrainingStatus(targetId: string): Promise<TrainStatus> {
  return request(`/train/${targetId}/status`);
}

/** Convert source voice to target voice */
export async function convertVoice(params: ConvertRequest): Promise<ConvertResponse> {
  return request('/convert', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
}

/** Get conversion history */
export async function getHistory(limit = 50): Promise<{ entries: HistoryEntry[]; total: number }> {
  return request(`/history?limit=${limit}`);
}

/** Health check */
export async function healthCheck(): Promise<HealthCheck> {
  return request('/health');
}

/** Get full audio URL from relative path */
export function getAudioUrl(relativePath: string): string {
  return `http://localhost:8000${relativePath}`;
}

// ============================================================
// WebSocket Recording
// ============================================================

export interface RecordingResult {
  id: string;
  duration: number;
  sample_rate: number;
  chunks_created?: number;
  message: string;
}

export class AudioRecorder {
  private ws: WebSocket | null = null;
  private mediaRecorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  public onChunkReceived?: (count: number) => void;

  async startRecording(type: 'target' | 'source', existingId?: string): Promise<void> {
    // Get microphone access
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 44100 },
    });

    // Open WebSocket
    let url = `${WS_BASE}/ws/record-${type}`;
    if (existingId) url += `?existing_id=${existingId}`;
    this.ws = new WebSocket(url);

    await new Promise<void>((resolve, reject) => {
      this.ws!.onopen = () => resolve();
      this.ws!.onerror = () => reject(new Error('WebSocket connection failed'));
    });

    // Handle incoming messages
    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'chunk_received' && this.onChunkReceived) {
          this.onChunkReceived(data.chunks);
        }
      } catch {
        // Non-JSON message, ignore
      }
    };

    // Start MediaRecorder
    this.mediaRecorder = new MediaRecorder(this.stream, {
      mimeType: MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : 'audio/webm',
    });

    this.mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0 && this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(event.data);
      }
    };

    // Send chunks every 500ms
    this.mediaRecorder.start(500);
  }

  async stopRecording(): Promise<RecordingResult> {
    return new Promise((resolve, reject) => {
      if (!this.mediaRecorder || !this.ws) {
        reject(new Error('Not recording'));
        return;
      }

      // Listen for the final result
      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.type === 'recording_complete') {
            resolve(data as RecordingResult);
          } else if (data.type === 'error') {
            reject(new Error(data.message));
          }
        } catch {
          reject(new Error('Invalid response'));
        }
      };

      // Stop the MediaRecorder first
      this.mediaRecorder.onstop = () => {
        // Then signal the server to finalize
        if (this.ws?.readyState === WebSocket.OPEN) {
          this.ws.send('STOP');
        }
      };

      this.mediaRecorder.stop();

      // Stop all mic tracks
      this.stream?.getTracks().forEach(t => t.stop());
    });
  }

  getStream(): MediaStream | null {
    return this.stream;
  }

  isRecording(): boolean {
    return this.mediaRecorder?.state === 'recording';
  }
}
