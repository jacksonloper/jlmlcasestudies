import { useSearchParams } from 'react-router-dom';
import TagShow from './TagShow';
import useTag, { TEAM_FILES } from './useTag';

// The show on its own, filling the whole screen. Point a TV's browser here.
// /case7/tv shows the original bots. /case7/tv?team=ppo_omni (or es_omni, ppo_local) shows another trained pair.
export default function Case7TV() {
  const [params] = useSearchParams();
  const asked = params.has('omni') ? 'es_omni' : params.get('team');
  const team = TEAM_FILES[asked] ? asked : 'es_local';
  const { data, teams, error } = useTag({ want: team });
  if (error) {
    return <div className="w-screen h-screen bg-black text-white flex items-center justify-center">Could not load the trained bots: {error.message}</div>;
  }
  if (!data) return <div className="w-screen h-screen bg-black" />;
  return <TagShow data={teams[team] || data} tv />;
}
