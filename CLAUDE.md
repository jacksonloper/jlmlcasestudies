# CLAUDE.md - Guidelines for AI Assistants

## Important Rules

### Never Show Fake Results
**CRITICAL**: Never generate synthetic or placeholder data to demonstrate expected patterns. All training results, plots, and data shown in this repository must come from actual training runs. If training data is not available, clearly indicate that and run the actual training.

## Running Training on Modal

This project uses [Modal](https://modal.com) for GPU-accelerated training.

### Authentication

Modal credentials are provided via environment variable:
- `MODAL_TOKEN_COMMAND` - Contains the command to set up Modal authentication

To authenticate, run the command stored in this environment variable:
```bash
$MODAL_TOKEN_COMMAND
```

### Case Study 3: Modular Arithmetic Training

To train the neural network for Case Study 3:

```bash
cd /path/to/jlmlcasestudies
modal run case3/scripts/modal_train_reference_jax.py --weight-decay 1.0 --output-suffix "_wd"
```

Available arguments:
- `--hidden-size` (default: 128) - Size of hidden layers
- `--n-epochs` (default: 50000) - Number of training epochs
- `--learning-rate` (default: 0.001) - Learning rate for Adam
- `--batch-size` (default: 512) - Minibatch size
- `--log-interval-epochs` (default: 10) - Log every N epochs for CSV storage
- `--weight-decay` (default: 0.0) - Weight decay for AdamW (try 1.0 for grokking)
- `--output-suffix` - Suffix for output filename (e.g., "_wd" for weight decay run)

### Case Study 2: Distribution Sampling Training

Similar pattern - see `case2/scripts/modal_train_reference.py` for details.

### Case Study 6: Bots Learning to Race

```bash
modal run case6/scripts/modal_train.py
```

Trains the racing bots (about 30 seconds on a T4) and writes `case6/data/racers.json`, which the page replays in the browser. The deployed site never calls Modal, so Netlify needs no Modal credentials.

The simulator exists twice and the two must match: `case6/scripts/racer_es.py` (JAX, for training) and `case6/frontend/sim.js` (for the page). All shared constants live in `CONFIG` in `racer_es.py` and reach the page through `racers.json`. If you change the simulator, change both and retrain.

### Case Study 7: Hunters and Runners

```bash
modal run case7/scripts/modal_train.py
```

Trains both teams (about 13 minutes on a T4) and writes `case7/data/tag.json`. Same arrangement as Case Study 6: the simulator exists in JAX (`case7/scripts/tag_es.py`) and in JavaScript (`case7/frontend/sim.js`), the shared constants live in `CONFIG` in `tag_es.py`, and the deployed site never calls Modal.

A second experiment in the same arena gives every bot the whole situation through an order-independent attention network (`case7/scripts/tag_omni_es.py`, ported in the same `sim.js`):

```bash
modal run case7/scripts/modal_train.py --omni   # about 40 minutes on a T4, writes case7/data/tag_omni.json
node case7/scripts/compare.mjs                  # writes case7/data/compare.json
```

A third experiment trains both kinds of bot with PPO instead of evolution strategies (`case7/scripts/tag_ppo.py`):

```bash
modal run case7/scripts/modal_train.py --ppo local   # about 11 minutes, writes case7/data/tag_ppo_local.json
modal run case7/scripts/modal_train.py --ppo omni    # about 80 minutes, writes case7/data/tag_ppo_omni.json
```

PPO runs checkpoint to a Modal volume and resume if the GPU is preempted. Rerun `compare.mjs` afterwards (about 35 minutes with all four teams) and reread "The same game learned with PPO" on the page.

`compare.mjs` plays every trained pair of teams against every other; rerun it whenever either data file changes, then reread the "What if every bot could see everything?" prose in `case7/frontend/Case7.jsx`, which describes what that particular run did.

A fourth experiment trains only the hunters, all-seeing, against fish whose schooling behaviour is written by hand (`case7/scripts/shoal_es.py`; the fish and a chase-the-nearest yardstick hunter are ported in `sim.js`, with their constants in `FISH` and `CHASE`):

```bash
modal run case7/scripts/modal_train.py --shoal --generations 800   # about 21 minutes, writes case7/data/shoal.json
node case7/scripts/shoal_analyze.mjs                               # about 4 minutes, writes case7/data/shoal_analysis.json
```

`shoal_es.py` changes the team sizes by setting `CASE7_CONFIG` before it imports `tag_es.py`, so it must be imported first in its process. Reread "Hunters against hand-written fish" on the page after retraining.

A fifth experiment repeats the fourth with different physics: two thrusters per bot, drag, and an inverse-square attraction between hunters (`case7/scripts/thrust_es.py`, constants in `THRUST`, ported in `sim.js` and switched on by `THRUST` in the saved config):

```bash
modal run case7/scripts/modal_train.py --thrust --generations 700   # about 18 minutes, writes case7/data/thrust.json
node case7/scripts/shoal_analyze.mjs thrust                         # about 10 minutes, writes case7/data/thrust_analysis.json
```

### Case Study 8: Herding in 3D

```bash
modal run case8/scripts/modal_train.py
node case8/scripts/analyze.mjs
```

The first command trains both teams in the 3D tank (about 18 minutes on a T4) and writes `case8/data/ocean.json`. The second measures herding with the JavaScript simulator (about 8 minutes, no GPU) and writes `case8/data/analysis.json`; rerun it whenever `ocean.json` changes. The simulator exists in JAX (`case8/scripts/ocean_es.py`) and in JavaScript (`case8/frontend/sim.js`), with shared constants in `CONFIG` in `ocean_es.py`. The page's findings are written from `analysis.json`, so reread the prose in `case8/frontend/Case8.jsx` after retraining: a different run may not show the same behaviour.

### Modal behind an HTTPS proxy

If `modal` reports "Could not connect to the Modal server" in a sandbox that routes traffic through an HTTPS proxy, install `modal[api-proxy-support]` and set `MODAL_EXTRA_CA_CERT_FILE` to the proxy's CA bundle.
