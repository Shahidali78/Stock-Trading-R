# Stock Trading RL (DDPG)

A reinforcement learning stock-trading project using a custom `gymnasium` environment and a DDPG agent in PyTorch.

## Features
- CSV preprocessing with technical indicators (`SMA_20`, `RSI`)
- Custom trading environment with:
  - transaction costs
  - max allocation cap
  - portfolio-value log rewards
- Train/validation split for out-of-sample checking
- Early stopping on validation equity
- Eval-only mode using saved `best_actor.pth`
- Validation report + equity curve plot generation

## Project Structure
- `stock_trading_rl.py`: training, evaluation, environment, and DDPG implementation
- `requirements.txt`: Python dependencies
- `HistoricalQuotes.csv`: price dataset used by default
- `checkpoints/` (generated): model weights and evaluation artifacts

## Setup
```powershell
cd C:\AI_Work\My_projects\Stock-Trading-R
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Train
```powershell
.\.venv\Scripts\python stock_trading_rl.py --episodes 100 --patience 20 --seed 42 --checkpoint-dir checkpoints
```

## Evaluate Only
```powershell
.\.venv\Scripts\python stock_trading_rl.py --eval-only --seed 42 --checkpoint-dir checkpoints
```

## Useful Arguments
- `--dataset`: path to CSV file
- `--train-ratio`: train split ratio (default `0.8`)
- `--transaction-cost`: per-trade-side fee (default `0.001`)
- `--max-allocation`: max stock allocation (default `0.95`)
- `--initial-cash`: starting capital (default `100000`)
- `--batch-size`: DDPG batch size (default `64`)
- `--seed`: random seed (default `42`)
- `--patience`: early-stop patience (default `20`)
- `--eval-only`: skip training, evaluate saved actor

## Outputs
In `--checkpoint-dir`:
- `best_actor.pth`
- `best_critic.pth`
- `evaluation_report.json`
- `validation_equity_curve.png`

## Notes
- This is a research/learning project, not financial advice.
- Results are sensitive to split choice, reward design, and hyperparameters.

