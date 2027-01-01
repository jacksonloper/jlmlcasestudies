import { useSearchParams } from 'react-router-dom';
import TagShow from './TagShow';
import useTag from './useTag';

// The show on its own, filling the whole screen. Point a TV's browser here.
// /case7/tv shows the bots with local senses; /case7/tv?omni shows the bots that see everything.
export default function Case7TV() {
  const [params] = useSearchParams();
  const wantOmni = params.has('omni');
  const { data, omni, error } = useTag({ omni: wantOmni });
  if (error) {
    return <div className="w-screen h-screen bg-black text-white flex items-center justify-center">Could not load the trained bots: {error.message}</div>;
  }
  if (!data) return <div className="w-screen h-screen bg-black" />;
  return <TagShow data={wantOmni && omni ? omni : data} tv />;
}
