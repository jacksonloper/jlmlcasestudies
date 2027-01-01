import OceanShow from './OceanShow';
import useOcean from './useOcean';

// The show on its own, filling the whole screen. Point a TV's browser here.
export default function Case8TV() {
  const { data, error } = useOcean();
  if (error) {
    return <div className="w-screen h-screen bg-black text-white flex items-center justify-center">Could not load the trained bots: {error.message}</div>;
  }
  if (!data) return <div className="w-screen h-screen bg-black" />;
  return <OceanShow data={data} tv />;
}
