/** Peak heights from 0 to 1 for drawing `count` waveform bars. */
export async function loadPeaks(source: string | Blob, count: number): Promise<number[]> {
  const blob = typeof source === 'string' ? await (await fetch(source)).blob() : source;
  const context = new OfflineAudioContext(1, 1, 22050);
  const samples = (await context.decodeAudioData(await blob.arrayBuffer())).getChannelData(0);

  const size = samples.length / count;
  const peaks = Array.from({ length: count }, (_, i) => {
    let peak = 0;
    for (let j = Math.floor(i * size); j < (i + 1) * size; j++) {
      peak = Math.max(peak, Math.abs(samples[j] ?? 0));
    }
    return peak;
  });
  const loudest = Math.max(...peaks) || 1;
  return peaks.map((peak) => peak / loudest);
}

export function formatTime(seconds: number): string {
  const total = Number.isFinite(seconds) ? Math.floor(seconds) : 0;
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}
