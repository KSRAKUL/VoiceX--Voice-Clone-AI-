import { Plus } from 'lucide-react';
import type { Voice } from '../lib/api';
import DeleteButton from './DeleteButton';

interface VoicePickerProps {
  voices: Voice[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onAdd: () => void;
  onDelete: (id: string) => void;
}

export default function VoicePicker(props: VoicePickerProps) {
  const { voices, selectedId, onSelect, onAdd, onDelete } = props;

  return (
    <div className="voices">
      {voices.map((voice) => (
        <div key={voice.id} className="voice">
          <label>
            <input
              type="radio"
              name="voice"
              className="visually-hidden"
              checked={voice.id === selectedId}
              onChange={() => onSelect(voice.id)}
            />
            <span className="avatar" aria-hidden="true">{[...voice.name][0].toUpperCase()}</span>
            <span className="voice-text">
              <strong>{voice.name}</strong>
              <small>{Math.round(voice.duration)}s sample</small>
            </span>
          </label>
          <DeleteButton label={voice.name} onDelete={() => onDelete(voice.id)} />
        </div>
      ))}
      <button type="button" className="add-voice" onClick={onAdd}>
        <Plus /> Add a voice
      </button>
    </div>
  );
}
