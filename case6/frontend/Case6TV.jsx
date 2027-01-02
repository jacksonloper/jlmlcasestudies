import RacerShow from './RacerShow';
import useRacers from './useRacers';

// The show on its own, filling the whole screen. Point a TV's browser here.
export default function Case6TV() {
  const { data, error } = useRacers();
  if (error) {
    return <div className="w-screen h-screen bg-black text-white flex items-center justify-center">Could not load the trained bots: {error.message}</div>;
  }
  if (!data) return <div className="w-screen h-screen bg-black" />;
  return <RacerShow data={data} tv />;
}
