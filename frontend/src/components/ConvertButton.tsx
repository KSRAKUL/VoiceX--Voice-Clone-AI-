import { convertVoice } from '../lib/api';

interface ConvertButtonProps {
  targetId: string | null;
  sourceId: string | null;
  canConvert: boolean;
  isConverting: boolean;
  onConvertStart: () => void;
  onConvertComplete: (url: string, duration: number) => void;
  onConvertError: () => void;
}

export default function ConvertButton({
  targetId,
  sourceId,
  canConvert,
  isConverting,
  onConvertStart,
  onConvertComplete,
  onConvertError,
}: ConvertButtonProps) {
  const handleConvert = async () => {
    if (!targetId || !sourceId) return;

    onConvertStart();

    try {
      const result = await convertVoice({
        target_id: targetId,
        source_id: sourceId,
      });
      onConvertComplete(result.output_url, result.duration);
    } catch (err: any) {
      alert(`Conversion failed: ${err.message}`);
      onConvertError();
    }
  };

  let label = 'Convert Voice';
  let disabled = true;

  if (isConverting) {
    label = 'Converting...';
  } else if (!targetId) {
    label = 'Upload target voice first';
  } else if (!canConvert && !sourceId) {
    label = 'Upload your voice to convert';
  } else if (!canConvert) {
    label = 'Train the target model first';
  } else {
    disabled = false;
  }

  return (
    <button
      className={`convert-btn ${isConverting ? 'loading' : ''}`}
      onClick={handleConvert}
      disabled={disabled || isConverting}
    >
      {isConverting ? (
        <div className="spinner" />
      ) : (
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M12 2L2 7l10 5 10-5-10-5z"/>
          <path d="M2 17l10 5 10-5"/>
          <path d="M2 12l10 5 10-5"/>
        </svg>
      )}
      {label}
    </button>
  );
}
