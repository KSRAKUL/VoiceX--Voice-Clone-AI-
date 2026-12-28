import { Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';

/** Asks for a second click, so that nothing is deleted by accident. */
export default function DeleteButton({ label, onDelete }: { label: string; onDelete: () => void }) {
  const [isArmed, setIsArmed] = useState(false);

  useEffect(() => {
    if (!isArmed) return;
    const timer = setTimeout(() => setIsArmed(false), 3000);
    return () => clearTimeout(timer);
  }, [isArmed]);

  return (
    <button
      type="button"
      className={`icon-button delete ${isArmed ? 'armed' : ''}`}
      onClick={() => (isArmed ? onDelete() : setIsArmed(true))}
      aria-label={isArmed ? `Confirm: delete ${label}` : `Delete ${label}`}
    >
      {isArmed ? 'Delete?' : <Trash2 />}
    </button>
  );
}
