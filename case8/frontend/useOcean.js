import { useEffect, useState } from 'react';

const load = (name) =>
  fetch(`${import.meta.env.BASE_URL}case8/data/${name}`).then((r) => {
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    return r.json();
  });

// Loads the training output (case8/scripts/modal_train.py) and, if asked,
// the herding measurements (case8/scripts/analyze.mjs).
export default function useOcean({ withAnalysis = false } = {}) {
  const [state, setState] = useState({ data: null, analysis: null, error: null });
  useEffect(() => {
    let cancelled = false;
    Promise.all([load('ocean.json'), withAnalysis ? load('analysis.json') : null])
      .then(([data, analysis]) => { if (!cancelled) setState({ data, analysis, error: null }); })
      .catch((error) => { if (!cancelled) setState({ data: null, analysis: null, error }); });
    return () => { cancelled = true; };
  }, [withAnalysis]);
  return state;
}
