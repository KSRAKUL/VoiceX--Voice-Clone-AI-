import type { ConversionSettings } from '../lib/api';

interface SettingsPanelProps {
  settings: ConversionSettings;
  onChange: (settings: ConversionSettings) => void;
}

function describePitch(pitch: number): string {
  if (pitch === 0) return 'Natural';
  const steps = Math.abs(pitch) === 1 ? 'semitone' : 'semitones';
  return `${Math.abs(pitch)} ${steps} ${pitch > 0 ? 'higher' : 'lower'}`;
}

export default function SettingsPanel({ settings, onChange }: SettingsPanelProps) {
  return (
    <div className="settings">
      <label className="slider">
        <span>Pitch <output>{describePitch(settings.pitch)}</output></span>
        <input
          type="range"
          min={-12}
          max={12}
          value={settings.pitch}
          onChange={(event) => onChange({ ...settings, pitch: Number(event.target.value) })}
        />
      </label>
      <label className="slider">
        <span>Voice match <output>{Math.round(settings.strength * 100)}%</output></span>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={settings.strength}
          onChange={(event) => onChange({ ...settings, strength: Number(event.target.value) })}
        />
      </label>
      <label className="switch">
        <input
          type="checkbox"
          role="switch"
          checked={settings.denoise}
          onChange={(event) => onChange({ ...settings, denoise: event.target.checked })}
        />
        Remove background noise
      </label>
    </div>
  );
}
