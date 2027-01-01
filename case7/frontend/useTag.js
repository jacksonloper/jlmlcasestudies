import { useEffect, useState } from 'react';

const load = (name) =>
  fetch(`${import.meta.env.BASE_URL}case7/data/${name}`).then((r) => {
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    return r.json();
  });

// Loads the training output written by case7/scripts/modal_train.py:
//   data  the bots with local senses (tag.json)
//   omni  the bots that see everything (tag_omni.json), if `omni` is set
//   compare  the head-to-head measurements (compare.json), if `compare` is set
export default function useTag({ omni = false, compare = false } = {}) {
  const [state, setState] = useState({ data: null, omni: null, compare: null, error: null });
  useEffect(() => {
    let cancelled = false;
    // The second experiment's files are optional: without them the page shows the first experiment only.
    const optional = (name) => load(name).catch(() => null);
    Promise.all([load('tag.json'), omni ? optional('tag_omni.json') : null, compare ? optional('compare.json') : null])
      .then(([data, omniData, compareData]) => {
        if (!cancelled) setState({ data, omni: omniData, compare: compareData, error: null });
      })
      .catch((error) => { if (!cancelled) setState({ data: null, omni: null, compare: null, error }); });
    return () => { cancelled = true; };
  }, [omni, compare]);
  return state;
}
