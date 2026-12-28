/** Typed client for the backend. */

export interface Voice {
  id: string;
  name: string;
  duration: number;
  created_at: number;
  audio_url: string;
}

export interface Conversion {
  id: string;
  name: string;
  duration: number;
  created_at: number;
  voice_name: string;
  pitch: number;
  strength: number;
  original_url: string;
  audio_url: string;
}

export interface Health {
  device: string;
  model_ready: boolean;
}

export interface ConversionSettings {
  pitch: number;
  strength: number;
  denoise: boolean;
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new Error('The backend is not reachable. Is it running?');
  }
  if (response.status === 204) return undefined as T;

  const body = await response.json().catch(() => null);
  if (!response.ok) {
    // Validation errors carry a list instead of a message.
    const detail = body?.detail;
    throw new Error(
      typeof detail === 'string' ? detail : `The request failed (${response.status}).`,
    );
  }
  return body as T;
}

function post<T>(path: string, fields: Record<string, string | File>): Promise<T> {
  const body = new FormData();
  for (const [key, value] of Object.entries(fields)) body.append(key, value);
  return request<T>(path, { method: 'POST', body });
}

export const getHealth = () => request<Health>('/health');

export const listVoices = () => request<Voice[]>('/voices');
export const addVoice = (file: File, name: string) => post<Voice>('/voices', { file, name });
export const deleteVoice = (id: string) => request<void>(`/voices/${id}`, { method: 'DELETE' });

export const listConversions = () => request<Conversion[]>('/conversions');
export const deleteConversion = (id: string) =>
  request<void>(`/conversions/${id}`, { method: 'DELETE' });

export const convertSpeech = (file: File, voiceId: string, settings: ConversionSettings) =>
  post<Conversion>('/conversions', {
    file,
    voice_id: voiceId,
    pitch: String(settings.pitch),
    strength: String(settings.strength),
    denoise: String(settings.denoise),
  });

export const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : 'Something went wrong.';
