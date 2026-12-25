# Transformer NFL

A Transformer-based project for modeling NFL plays and simulating seasons.

## Project structure

| File | Description |
|---|---|
| `prep.py` | Data preparation |
| `pretrain.py` | Pretrains the play encoder |
| `play_encoder.pt` | Trained play encoder weights |
| `common.py` | Shared code |
| `players.py`, `values.py` | Player-level logic and values |
| `team.py`, `team2.py`, `league.py` | Team and league modeling |
| `sim.py`, `season.py` | Game and season simulation |
| `record.py`, `log.py`, `check.py` | Records, logging and checks |

## Data

- `2016.csv.gz` to `2026.csv.gz`: yearly data
- `snaps_2015.csv` to `snaps_2026.csv`: snap counts

`data.pkl` and `data_long.pkl` are not included because they exceed GitHub's file size limit.

## Setup

```bash
git clone https://github.com/lfernascimento/Transformer-NFL.git
cd Transformer-NFL
pip install torch pandas numpy
```

## Usage

```bash
python prep.py
python pretrain.py
python sim.py
```

## Outputs

- `predictions.csv`: predictions
- `season_odds.csv`: season odds
- `sim_preseason.csv`, `sim_now.csv`: preseason and current simulations
- `record.csv`: prediction record