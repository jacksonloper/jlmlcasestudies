import { useEffect, useState } from 'react';

// Loads the training output written by case6/scripts/modal_train.py.
export default function useRacers() {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    let cancelled = false;
    fetch(`${import.meta.env.BASE_URL}case6/data/racers.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data) => { if (!cancelled) setState({ data, error: null }); })
      .catch((error) => { if (!cancelled) setState({ data: null, error }); });
    return () => { cancelled = true; };
  }, []);
  return state;
}
