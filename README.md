# Transformer NFL

Predicting NFL games with a Transformer, compared against a ridge regression and the closing betting line.

## Results

Average absolute error on the point margin, 2024 onwards (lower is better):

| Model | Error |
|---|---|
| Closing betting line | 9.59 |
| Ridge + missing starters | 9.75 |
| Ridge | 9.88 |
| Transformer + ridge | 9.89 |

- The model never takes betting lines as input.
- The Transformer ties the ridge, and neither shows an edge against the spread.
- Its win probabilities are well calibrated: games it put near 65% were won 71% of the time, and near 74%, 72%.

**What helped:** updating ratings every week (by far the most), knowing the quarterback, knowing which starters are out, and on-field player values for preseason forecasts.

**What did not:** attention pooling, a bigger network, scheme and unit matchups, team-specific home field, and a player-level Transformer.

Many ideas were tried on the same seasons, so small gains may be luck. The cleanest test is `predictions.csv`, logged before the games. Full details, in Portuguese, are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

```bash
git clone https://github.com/lfernascimento/Transformer-NFL.git
cd Transformer-NFL
pip install torch pandas numpy scipy scikit-learn
```

## Usage

```bash
python prep.py                 # builds data.pkl
python pretrain.py             # optional, play_encoder.pt is included
python team.py --with-ridge    # trains the game model, saves pred.pkl
python log.py                  # logs upcoming games
python check.py                # calibration against the line
python sim.py                  # season simulation
```

## Project structure

| File | Description |
|---|---|
| `prep.py` | Data preparation |
| `pretrain.py`, `play_encoder.pt` | Play encoder and its weights |
| `team.py`, `team2.py` | Game model (`team2.py` is the attention pooling test) |
| `common.py`, `log.py`, `check.py` | Shared code, prediction log, calibration |
| `sim.py`, `season.py`, `league.py`, `record.py` | Season simulation and playoff rules |
| `players.py`, `values.py`, `player_value.py`, `player_net.py` | Player experiments |
| `matchups.py`, `schemes.py`, `homefield.py`, `preseason test.py` | Other experiments |

The player experiments build on each other. Run them in this order: `players.py`, `sim.py` (builds `data_long.pkl`), `values.py` (downloads `players.csv`), `schemes.py` (downloads the participation files), `player_value.py`, `player_net.py`.

## Data

Play-by-play, snap counts, participation and schedules from [nflverse](https://github.com/nflverse/nflverse-data). `data.pkl` and `data_long.pkl` are not included because they exceed GitHub's file size limit.

## Outputs

- `predictions.csv`: picks logged before the games
- `season_odds.csv`, `sim_now.csv`: current playoff and Super Bowl odds
- `sim_preseason.csv`: odds from before Week 1
- `record.csv`: simulated preseason records against real ones