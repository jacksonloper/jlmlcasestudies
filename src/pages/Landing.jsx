import { Link } from 'react-router-dom';

export default function Landing() {
  const caseStudies = [
    {
      id: 'case1',
      title: 'Case Study 1: Point Prediction',
      description: 'Predict a single y value given x (evaluated with RMSE)',
    },
    {
      id: 'case2',
      title: 'Case Study 2: Distribution Sampling',
      description: 'Generate two samples from the conditional distribution (evaluated with Energy Score)',
    },
    {
      id: 'case3',
      title: 'Case Study 3: Modular Arithmetic',
      description: 'Learn modular addition mod 97 with one-hot encodings (evaluated with Accuracy)',
    },
    {
      id: 'case4',
      title: 'Case Study 4: Modular Division',
      description: 'Learn modular division mod 97 with one-hot encodings (evaluated with Accuracy)',
    },
    {
      id: 'case5',
      title: 'Case Study 5: Riddles That Beat Opus',
      description: 'Which models can write riddles whose hidden story beats a strong solver, judged blind?',
    },
    {
      id: 'case6',
      title: 'Case Study 6: Bots Learning to Race',
      description: 'Watch 200 generations of tiny neural networks go from crashing at the first bend to clean laps on tracks they have never seen (made for a TV)',
    },
    {
      id: 'case7',
      title: 'Case Study 7: Hunters and Runners',
      description: 'Two teams of bots learn against each other: hunters learn to tag, runners learn to get away, and neither gets to stop (made for a TV)',
    },
    {
      id: 'case8',
      title: 'Case Study 8: Herding in 3D',
      description: 'The hunters and runners move into a tank of water. Do the hunters learn to herd, like dolphins driving fish to the surface? (made for a TV)',
    },
  ];

  return (
    <div className="min-h-screen bg-white">
      <div className="max-w-4xl mx-auto px-6 py-16">
        <header className="mb-16">
          <h1 className="text-4xl font-light text-gray-900 mb-2">
            ML Case Studies
          </h1>
          <p className="text-gray-600">
            A collection of machine learning challenges and experiments
          </p>
        </header>

        <div className="space-y-4">
          {caseStudies.map((study) => (
            <Link
              key={study.id}
              to={`/${study.id}`}
              className="block border border-gray-200 rounded-lg p-6 hover:border-gray-400 transition-colors"
            >
              <h2 className="text-xl font-medium text-gray-900 mb-2">
                {study.title}
              </h2>
              <p className="text-gray-600">{study.description}</p>
            </Link>
          ))}
        </div>
      </div>
    </div>
  );
}
