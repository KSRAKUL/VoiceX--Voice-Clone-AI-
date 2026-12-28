import type { Conversion } from '../lib/api';
import { formatTime } from '../lib/audio';
import DeleteButton from './DeleteButton';

interface HistoryProps {
  conversions: Conversion[];
  selectedId?: string;
  onSelect: (conversion: Conversion) => void;
  onDelete: (id: string) => void;
}

const formatDate = (timestamp: number) =>
  new Date(timestamp * 1000).toLocaleString([], {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
  });

export default function History({ conversions, selectedId, onSelect, onDelete }: HistoryProps) {
  if (conversions.length === 0) {
    return <p className="hint">Everything you convert is kept here, on this computer.</p>;
  }
  return (
    <ul className="history">
      {conversions.map((item) => (
        <li key={item.id}>
          <button
            type="button"
            className="history-item"
            aria-current={item.id === selectedId}
            onClick={() => onSelect(item)}
          >
            <strong>{item.name}</strong>
            <small>
              <b>{item.voice_name}</b>
              {` · ${formatTime(item.duration)} · ${formatDate(item.created_at)}`}
            </small>
          </button>
          <DeleteButton label={item.name} onDelete={() => onDelete(item.id)} />
        </li>
      ))}
    </ul>
  );
}
