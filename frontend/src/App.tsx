import { useState, useEffect } from 'react';
import { healthCheck, type HealthCheck } from './lib/api';
import Navbar from './components/Navbar';
import TargetVoiceInput from './components/TargetVoiceInput';
import SourceVoiceInput from './components/SourceVoiceInput';
import TrainingStatus from './components/TrainingStatus';
import ConvertButton from './components/ConvertButton';
import ResultPlayer from './components/ResultPlayer';

function App() {
  const [health, setHealth] = useState<HealthCheck | null>(null);
  const [isOnline, setIsOnline] = useState(false);

  // Voice state
  const [targetId, setTargetId] = useState<string | null>(null);
  const [targetDuration, setTargetDuration] = useState(0);
  const [sourceId, setSourceId] = useState<string | null>(null);
  const [sourceDuration, setSourceDuration] = useState(0);

  // Training state
  const [isTraining, setIsTraining] = useState(false);
  const [isModelReady, setIsModelReady] = useState(false);

  // Conversion state
  const [isConverting, setIsConverting] = useState(false);
  const [outputUrl, setOutputUrl] = useState<string | null>(null);
  const [outputDuration, setOutputDuration] = useState(0);

  // Check backend health
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const h = await healthCheck();
        setHealth(h);
        setIsOnline(true);
      } catch {
        setIsOnline(false);
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  const handleTargetUploaded = (id: string, duration: number) => {
    setTargetId(id);
    setTargetDuration(duration);
    setIsModelReady(false);
    setOutputUrl(null);
  };

  const handleSourceUploaded = (id: string, duration: number) => {
    setSourceId(id);
    setSourceDuration(duration);
    setOutputUrl(null);
  };

  const handleTrainingComplete = () => {
    setIsTraining(false);
    setIsModelReady(true);
  };

  const handleConversionComplete = (url: string, duration: number) => {
    setOutputUrl(url);
    setOutputDuration(duration);
    setIsConverting(false);
  };

  const canTrain = targetId !== null && !isTraining && !isModelReady;
  const canConvert = isModelReady && sourceId !== null && !isConverting;

  return (
    <div className="app">
      <Navbar isOnline={isOnline} device={health?.device || 'unknown'} />

      <main className="app-container">
        {/* Hero */}
        <section className="hero-section fade-in">
          <h2>Transform Your Voice</h2>
          <p>
            Convert your voice into any target voice while preserving your exact words,
            timing, and intonation — powered by AI.
          </p>
        </section>

        {/* Pipeline Grid */}
        <div className="pipeline-grid">
          {/* Step 1: Target Voice */}
          <TargetVoiceInput
            onUploaded={handleTargetUploaded}
            targetId={targetId}
            duration={targetDuration}
          />

          {/* Step 2: Source Voice */}
          <SourceVoiceInput
            onUploaded={handleSourceUploaded}
            sourceId={sourceId}
            duration={sourceDuration}
          />

          {/* Training Section */}
          {targetId && (
            <TrainingStatus
              targetId={targetId}
              canTrain={canTrain}
              isModelReady={isModelReady}
              onTrainingStarted={() => setIsTraining(true)}
              onTrainingComplete={handleTrainingComplete}
            />
          )}

          {/* Convert Button */}
          <div className="convert-section">
            <ConvertButton
              targetId={targetId}
              sourceId={sourceId}
              canConvert={canConvert}
              isConverting={isConverting}
              onConvertStart={() => setIsConverting(true)}
              onConvertComplete={handleConversionComplete}
              onConvertError={() => setIsConverting(false)}
            />
          </div>

          {/* Result Player */}
          {outputUrl && (
            <ResultPlayer
              outputUrl={outputUrl}
              duration={outputDuration}
            />
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
