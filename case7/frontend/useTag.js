import { useEffect, useState } from 'react';

const load = (name) =>
  fetch(`${import.meta.env.BASE_URL}case7/data/${name}`).then((r) => {
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    return r.json();
  });

// One file per trained pair of teams, written by case7/scripts/modal_train.py.
export const TEAM_FILES = {
  es_local: 'tag.json',
  es_omni: 'tag_omni.json',
  ppo_local: 'tag_ppo_local.json',
  ppo_omni: 'tag_ppo_omni.json',
  shoal: 'shoal.json',
  thrust: 'thrust.json',
};
export const TEAM_LABELS = {
  es_local: 'Local senses, evolution',
  es_omni: 'Sees everything, evolution',
  ppo_local: 'Local senses, PPO',
  ppo_omni: 'Sees everything, PPO',
  shoal: 'Hunters and fish',
  thrust: 'Thrusters and gravity',
};

// Loads the original experiment (`data`) and, on request, the later ones:
//   want     ids from TEAM_FILES to load as well; missing files are skipped
//   compare  also load the head-to-head measurements (compare.json)
// Returns { data, teams: { id: data }, compare, shoalAnalysis, error }; shoalAnalysis comes with compare.
export default function useTag({ want = '', compare = false } = {}) {
  const [state, setState] = useState({ data: null, teams: {}, compare: null, shoalAnalysis: null, thrustAnalysis: null, error: null });
  useEffect(() => {
    let cancelled = false;
    const ids = want ? want.split(',').filter((id) => TEAM_FILES[id] && id !== 'es_local') : [];
    const optional = (name) => load(name).catch(() => null);
    Promise.all([load(TEAM_FILES.es_local), compare ? optional('compare.json') : null, compare ? optional('shoal_analysis.json') : null, compare ? optional('thrust_analysis.json') : null, ...ids.map((id) => optional(TEAM_FILES[id]))])
      .then(([data, compareData, shoalAnalysis, thrustAnalysis, ...rest]) => {
        if (cancelled) return;
        const teams = { es_local: data };
        ids.forEach((id, i) => { if (rest[i]) teams[id] = rest[i]; });
        setState({ data, teams, compare: compareData, shoalAnalysis, thrustAnalysis, error: null });
      })
      .catch((error) => { if (!cancelled) setState({ data: null, teams: {}, compare: null, shoalAnalysis: null, thrustAnalysis: null, error }); });
    return () => { cancelled = true; };
  }, [want, compare]);
  return state;
}
