interface BarsProps {
  /** Heights from 0 to 1. */
  peaks: number[];
  /** Share of the bars, from 0 to 1, drawn as already played. */
  progress?: number;
}

/** A waveform drawn as rounded bars in the current text colour. */
export default function Bars({ peaks, progress = 1 }: BarsProps) {
  return (
    <div className="bars" aria-hidden="true">
      {peaks.map((peak, i) => (
        <i
          key={i}
          className={i / peaks.length < progress ? 'played' : undefined}
          style={{ height: `${Math.max(4, peak * 100)}%` }}
        />
      ))}
    </div>
  );
}
