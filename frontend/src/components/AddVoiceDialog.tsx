import { X } from 'lucide-react';
import { useEffect, useRef, useState, type FormEvent } from 'react';
import { addVoice, errorMessage, type Voice } from '../lib/api';
import AudioInput from './AudioInput';

interface AddVoiceDialogProps {
  onAdded: (voice: Voice) => void;
  onClose: () => void;
}

export default function AddVoiceDialog({ onAdded, onClose }: AddVoiceDialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  const save = async (event: FormEvent) => {
    event.preventDefault();
    if (!file) return;
    setIsSaving(true);
    setError('');
    try {
      onAdded(await addVoice(file, name));
    } catch (reason) {
      setError(errorMessage(reason));
      setIsSaving(false);
    }
  };

  return (
    <dialog
      ref={dialog}
      aria-labelledby="add-voice-title"
      onCancel={(event) => {
        event.preventDefault(); // let React remove the dialog
        onClose();
      }}
    >
      <form onSubmit={save}>
        <header>
          <h2 id="add-voice-title">Add a voice</h2>
          <button type="button" className="icon-button" onClick={onClose} aria-label="Close">
            <X />
          </button>
        </header>

        <label className="field">
          Name
          <input
            type="text"
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="For example, Priya"
            maxLength={60}
            required
          />
        </label>

        <div className="field">
          Voice sample
          <AudioInput
            file={file}
            onChange={setFile}
            label="voice sample"
            hint="10 to 30 seconds of one person speaking, without music."
            disabled={isSaving}
          />
        </div>

        {error && <p className="error" role="alert">{error}</p>}
        <footer>
          <p className="hint">Only add a voice if its owner has agreed.</p>
          <button className="button primary" disabled={!file || !name.trim() || isSaving}>
            {isSaving ? 'Saving…' : 'Save voice'}
          </button>
        </footer>
      </form>
    </dialog>
  );
}
