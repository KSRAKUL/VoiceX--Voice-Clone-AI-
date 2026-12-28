import { ArrowRight } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import AddVoiceDialog from './components/AddVoiceDialog';
import AudioInput from './components/AudioInput';
import History from './components/History';
import Result from './components/Result';
import SettingsPanel from './components/SettingsPanel';
import VoicePicker from './components/VoicePicker';
import { useHealth } from './hooks/useHealth';
import {
  convertSpeech,
  deleteConversion,
  deleteVoice,
  errorMessage,
  listConversions,
  listVoices,
  type Conversion,
  type ConversionSettings,
  type Voice,
} from './lib/api';

const DEFAULT_SETTINGS: ConversionSettings = { pitch: 0, strength: 1, denoise: false };

export default function App() {
  const health = useHealth();
  const isOnline = Boolean(health);

  const [voices, setVoices] = useState<Voice[]>([]);
  const [conversions, setConversions] = useState<Conversion[]>([]);
  const [speech, setSpeech] = useState<File | null>(null);
  const [voiceId, setVoiceId] = useState<string | null>(null);
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [result, setResult] = useState<Conversion | null>(null);
  const [isAdding, setIsAdding] = useState(false);
  const [isConverting, setIsConverting] = useState(false);
  const [error, setError] = useState('');
  const resultSection = useRef<HTMLElement>(null);

  // Load again whenever the backend comes back.
  useEffect(() => {
    if (!isOnline) return;
    Promise.all([listVoices(), listConversions()]).then(
      ([loadedVoices, loadedConversions]) => {
        setVoices(loadedVoices);
        setConversions(loadedConversions);
        setVoiceId((current) => current ?? loadedVoices[0]?.id ?? null);
      },
      (reason) => setError(errorMessage(reason)),
    );
  }, [isOnline]);

  useEffect(() => {
    resultSection.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [result]);

  const voice = voices.find((item) => item.id === voiceId);

  const convert = async () => {
    if (!speech || !voice) return;
    setIsConverting(true);
    setError('');
    try {
      const conversion = await convertSpeech(speech, voice.id, settings);
      setConversions((items) => [conversion, ...items]);
      setResult(conversion);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setIsConverting(false);
    }
  };

  const onVoiceAdded = (added: Voice) => {
    setVoices((items) => [added, ...items]);
    setVoiceId(added.id);
    setIsAdding(false);
  };

  const removeVoice = async (id: string) => {
    try {
      await deleteVoice(id);
      const remaining = voices.filter((item) => item.id !== id);
      setVoices(remaining);
      if (voiceId === id) setVoiceId(remaining[0]?.id ?? null);
    } catch (reason) {
      setError(errorMessage(reason));
    }
  };

  const removeConversion = async (id: string) => {
    try {
      await deleteConversion(id);
      setConversions((items) => items.filter((item) => item.id !== id));
      if (result?.id === id) setResult(null);
    } catch (reason) {
      setError(errorMessage(reason));
    }
  };

  let action = `Convert to ${voice?.name}`;
  if (isConverting) action = 'Converting…';
  else if (!speech) action = 'Add your speech to convert';
  else if (!voice) action = 'Choose a voice to convert';

  return (
    <>
      <header className="top">
        <h1>Voice X</h1>
        <p>Say anything in another voice.</p>
        {health && <span className="status">Ready on this computer</span>}
      </header>

      {health === null && (
        <p className="banner" role="alert">
          The backend is not running. Start it with <code>.\start.ps1</code> in the project folder.
        </p>
      )}
      {health?.model_ready === false && (
        <p className="banner" role="alert">
          The voice model is missing. Run <code>python scripts/download_models.py</code> once.
        </p>
      )}

      <main>
        <div className="workspace">
          <div className="console">
            <section>
              <h2>Your speech</h2>
              <AudioInput
                file={speech}
                onChange={setSpeech}
                label="your speech"
                hint="Or drop an audio file here. Up to 10 minutes."
                disabled={isConverting}
              />
            </section>

            <section>
              <h2>Voice</h2>
              <VoicePicker
                voices={voices}
                selectedId={voiceId}
                onSelect={setVoiceId}
                onAdd={() => setIsAdding(true)}
                onDelete={removeVoice}
              />
            </section>

            <section className="adjust">
              <h2>Adjust</h2>
              <SettingsPanel settings={settings} onChange={setSettings} />
            </section>

            <button
              type="button"
              className={`button convert ${isConverting ? 'busy' : ''}`}
              onClick={convert}
              disabled={!speech || !voice || !isOnline || isConverting}
            >
              {action}
              {isConverting ? <span className="progress" /> : <ArrowRight />}
            </button>
          </div>
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}

          {result && (
            <section ref={resultSection}>
              <Result key={result.id} conversion={result} />
            </section>
          )}
        </div>

        <aside>
          <h2>History</h2>
          <History
            conversions={conversions}
            selectedId={result?.id}
            onSelect={setResult}
            onDelete={removeConversion}
          />
        </aside>
      </main>

      {isAdding && <AddVoiceDialog onAdded={onVoiceAdded} onClose={() => setIsAdding(false)} />}
    </>
  );
}
