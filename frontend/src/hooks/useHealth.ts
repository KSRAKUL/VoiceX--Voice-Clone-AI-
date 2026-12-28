import { useEffect, useState } from 'react';
import { getHealth, type Health } from '../lib/api';

/** Backend state, checked regularly. `undefined` until known, `null` while offline. */
export function useHealth(): Health | null | undefined {
  const [health, setHealth] = useState<Health | null>();

  useEffect(() => {
    const check = () => getHealth().then(setHealth, () => setHealth(null));
    check();
    const timer = setInterval(check, 5000);
    return () => clearInterval(timer);
  }, []);

  return health;
}
