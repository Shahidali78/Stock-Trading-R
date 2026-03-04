import argparse
import json
import os
import random
import warnings
from collections import deque

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from gymnasium import spaces

warnings.filterwarnings("ignore")

DEFAULT_DATASET_PATH = r"C:\AI_Work\My_projects\Stock-Trading-R\HistoricalQuotes.csv"


class StockData:
    def __init__(self, file_path: str):
        self.data = pd.read_csv(file_path)
        self.data.columns = self.data.columns.str.strip()
        self._verify_columns()
        self._coerce_numeric_columns()
        self._coerce_date_column()
        self.preprocess_data()

    def _verify_columns(self):
        required_columns = {"Date", "Close/Last", "Volume", "Open", "High", "Low"}
        missing = required_columns - set(self.data.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}. Available: {list(self.data.columns)}")

    def _coerce_numeric_columns(self):
        price_cols = ["Close/Last", "Open", "High", "Low"]
        for col in price_cols:
            self.data[col] = (
                self.data[col]
                .astype(str)
                .str.replace("$", "", regex=False)
                .str.replace(",", "", regex=False)
            )
            self.data[col] = pd.to_numeric(self.data[col], errors="coerce")

        self.data["Volume"] = (
            self.data["Volume"].astype(str).str.replace(",", "", regex=False)
        )
        self.data["Volume"] = pd.to_numeric(self.data["Volume"], errors="coerce")

    def _coerce_date_column(self):
        self.data["Date"] = pd.to_datetime(self.data["Date"], errors="coerce")

    def preprocess_data(self):
        self.data = self.data.dropna(subset=["Date", "Close/Last", "Volume", "Open", "High", "Low"])
        self.data = self.data.sort_values("Date").reset_index(drop=True)

        self.data["SMA_20"] = self.data["Close/Last"].rolling(20).mean()
        self.data["RSI"] = self._calculate_rsi(14)
        self.data = self.data.dropna().reset_index(drop=True)

        if len(self.data) < 2:
            raise ValueError("Not enough rows after preprocessing to run training.")

    def _calculate_rsi(self, window: int):
        delta = self.data["Close/Last"].diff()
        gain = delta.clip(lower=0).rolling(window).mean()
        loss = (-delta.clip(upper=0)).rolling(window).mean()
        loss = loss.replace(0, np.nan)
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50.0)


class StockTradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_cash: float = 100000.0,
        transaction_cost_pct: float = 0.001,
        max_allocation: float = 0.95,
    ):
        super().__init__()
        self.df = df
        self.current_step = 0
        self.max_steps = len(df) - 1
        self.initial_cash = float(initial_cash)
        self.transaction_cost_pct = float(max(transaction_cost_pct, 0.0))
        self.max_allocation = float(np.clip(max_allocation, 0.0, 1.0))

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)

        self.balance = self.initial_cash
        self.shares = 0

    def _next_observation(self):
        row = self.df.iloc[self.current_step]
        close = float(row["Close/Last"])
        portfolio_value = max(self._portfolio_value(self.current_step), 1e-8)
        position_value = self.shares * close

        obs = np.array(
            [
                float(row["Open"]) / close - 1.0,
                float(row["High"]) / close - 1.0,
                float(row["Low"]) / close - 1.0,
                float(row["SMA_20"]) / close - 1.0,
                (float(row["RSI"]) - 50.0) / 50.0,
                np.log1p(float(row["Volume"])) / 20.0,
                self.balance / portfolio_value,
                position_value / portfolio_value,
                close / 1000.0,
            ],
            dtype=np.float32,
        )
        return obs

    def _take_action(self, action):
        current_price = float(self.df.iloc[self.current_step]["Close/Last"])
        a = float(np.clip(action[0], -1.0, 1.0))
        target_allocation = ((a + 1.0) / 2.0) * self.max_allocation

        portfolio_value = self._portfolio_value(self.current_step)
        desired_position_value = target_allocation * portfolio_value
        desired_shares = int(desired_position_value // current_price)
        delta = desired_shares - self.shares

        if delta > 0:
            max_affordable = int(self.balance // (current_price * (1.0 + self.transaction_cost_pct)))
            shares_to_buy = min(delta, max_affordable)
            if shares_to_buy > 0:
                gross_cost = shares_to_buy * current_price
                fee = gross_cost * self.transaction_cost_pct
                self.shares += shares_to_buy
                self.balance -= (gross_cost + fee)
        elif delta < 0:
            shares_to_sell = min(-delta, self.shares)
            if shares_to_sell > 0:
                gross_proceeds = shares_to_sell * current_price
                fee = gross_proceeds * self.transaction_cost_pct
                self.shares -= shares_to_sell
                self.balance += (gross_proceeds - fee)

    def _portfolio_value(self, step_idx):
        price = float(self.df.iloc[step_idx]["Close/Last"])
        return self.balance + self.shares * price

    def _calculate_reward(self):
        prev_idx = max(self.current_step - 1, 0)
        previous_value = max(self._portfolio_value(prev_idx), 1e-8)
        current_value = max(self._portfolio_value(self.current_step), 1e-8)
        return float(np.log(current_value / previous_value))

    def step(self, action):
        self._take_action(action)
        self.current_step += 1

        terminated = self.current_step >= self.max_steps
        truncated = False
        reward = self._calculate_reward()
        obs = self._next_observation()
        info = {}
        return obs, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = self.initial_cash
        self.shares = 0
        self.current_step = 0
        return self._next_observation(), {}


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, state):
        return self.net(state)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t = torch.FloatTensor(np.array(states))
        actions_t = torch.FloatTensor(np.array(actions))
        rewards_t = torch.FloatTensor(np.array(rewards)).unsqueeze(1)
        next_states_t = torch.FloatTensor(np.array(next_states))
        dones_t = torch.FloatTensor(np.array(dones, dtype=np.float32)).unsqueeze(1)
        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self):
        return len(self.buffer)


class DDPG:
    def __init__(self, state_dim, action_dim):
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim, action_dim)
        self.target_actor = Actor(state_dim, action_dim)
        self.target_critic = Critic(state_dim, action_dim)

        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

        self.replay_buffer = ReplayBuffer(10000)
        self.gamma = 0.99
        self.tau = 0.005

    def update(self, batch_size=64):
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)

        with torch.no_grad():
            target_actions = self.target_actor(next_states)
            target_q = rewards + (1 - dones) * self.gamma * self.target_critic(next_states, target_actions)

        current_q = self.critic(states, actions)
        critic_loss = nn.MSELoss()(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -self.critic(states, self.actor(states)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for param, target_param in zip(self.actor.parameters(), self.target_actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.critic.parameters(), self.target_critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Use deterministic kernels where available for reproducibility.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_data(df: pd.DataFrame, train_ratio: float):
    ratio = float(np.clip(train_ratio, 0.5, 0.95))
    split_idx = int(len(df) * ratio)
    split_idx = min(max(split_idx, 2), len(df) - 2)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    val_df = df.iloc[split_idx:].reset_index(drop=True)
    return train_df, val_df


def run_policy_episode(env: StockTradingEnv, actor: Actor):
    state, _ = env.reset()
    done = False
    total_reward = 0.0
    equity_curve = [env._portfolio_value(env.current_step)]

    while not done:
        with torch.no_grad():
            action = actor(torch.FloatTensor(state).unsqueeze(0)).squeeze(0).numpy()
        next_state, reward, terminated, truncated, _ = env.step(action)
        state = next_state
        total_reward += reward
        equity_curve.append(env._portfolio_value(env.current_step))
        done = terminated or truncated

    return total_reward, equity_curve, env.balance, env.shares


def buy_and_hold_equity_curve(df: pd.DataFrame, initial_cash: float):
    first_price = float(df.iloc[0]["Close/Last"])
    shares = int(initial_cash // first_price)
    cash = initial_cash - shares * first_price
    curve = [cash + shares * float(df.iloc[i]["Close/Last"]) for i in range(len(df))]
    return curve


def save_equity_plot(agent_curve, bh_curve, out_path):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.plot(agent_curve, label="DDPG Agent")
    plt.plot(bh_curve, label="Buy & Hold")
    plt.title("Validation Equity Curve")
    plt.xlabel("Step")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def compute_metrics(curve):
    start = float(curve[0])
    end = float(curve[-1])
    returns = np.diff(curve) / np.maximum(curve[:-1], 1e-8)
    sharpe = 0.0 if returns.std() < 1e-12 else (returns.mean() / returns.std()) * np.sqrt(252)
    max_drawdown = 0.0
    peak = curve[0]
    for v in curve:
        peak = max(peak, v)
        dd = (peak - v) / max(peak, 1e-8)
        max_drawdown = max(max_drawdown, dd)

    return {
        "start_equity": start,
        "end_equity": end,
        "total_return_pct": (end / max(start, 1e-8) - 1.0) * 100.0,
        "sharpe_approx": float(sharpe),
        "max_drawdown_pct": float(max_drawdown * 100.0),
    }


def train(
    dataset_path: str,
    episodes: int,
    batch_size: int,
    checkpoint_dir: str,
    train_ratio: float,
    transaction_cost_pct: float,
    max_allocation: float,
    initial_cash: float,
    seed: int,
    patience: int,
):
    set_seed(seed)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    data = StockData(dataset_path)
    train_df, val_df = split_data(data.data, train_ratio=train_ratio)
    env = StockTradingEnv(
        train_df,
        initial_cash=initial_cash,
        transaction_cost_pct=transaction_cost_pct,
        max_allocation=max_allocation,
    )
    val_env = StockTradingEnv(
        val_df,
        initial_cash=initial_cash,
        transaction_cost_pct=transaction_cost_pct,
        max_allocation=max_allocation,
    )
    agent = DDPG(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0])

    os.makedirs(checkpoint_dir, exist_ok=True)

    best_val_equity = -np.inf
    best_val_metrics = None
    best_bh_metrics = None
    best_val_curve = None
    best_bh_curve = None
    no_improve_count = 0

    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0.0
        noise_std = max(0.05, 0.30 - 0.25 * (episode / max(episodes - 1, 1)))

        while True:
            with torch.no_grad():
                action = agent.actor(torch.FloatTensor(state).unsqueeze(0)).squeeze(0).numpy()
            action = np.clip(action + np.random.normal(0.0, noise_std, size=action.shape), -1.0, 1.0)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.replay_buffer.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            if len(agent.replay_buffer) >= batch_size:
                agent.update(batch_size=batch_size)

            if done:
                break

        _, val_curve, _, _ = run_policy_episode(val_env, agent.actor)
        val_end_equity = float(val_curve[-1])
        if val_end_equity > best_val_equity:
            best_val_equity = val_end_equity
            torch.save(agent.actor.state_dict(), os.path.join(checkpoint_dir, "best_actor.pth"))
            torch.save(agent.critic.state_dict(), os.path.join(checkpoint_dir, "best_critic.pth"))
            best_val_curve = val_curve
            best_bh_curve = buy_and_hold_equity_curve(val_df, initial_cash=initial_cash)
            best_val_metrics = compute_metrics(best_val_curve)
            best_bh_metrics = compute_metrics(best_bh_curve)
            no_improve_count = 0
        else:
            no_improve_count += 1

        print(
            f"Episode {episode + 1:4d}/{episodes} | "
            f"Reward: {episode_reward:8.3f} | "
            f"TrainBal: {env.balance:10.2f} | Shares: {env.shares} | "
            f"ValEndEq: {val_end_equity:10.2f}"
        )

        if no_improve_count >= patience:
            print(
                f"Early stopping at episode {episode + 1} "
                f"(no validation improvement for {patience} episodes)."
            )
            break

    plot_path = os.path.join(checkpoint_dir, "validation_equity_curve.png")
    save_equity_plot(best_val_curve, best_bh_curve, plot_path)

    report = {
        "data": {
            "total_rows": int(len(data.data)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
        },
        "config": {
            "episodes": episodes,
            "batch_size": batch_size,
            "train_ratio": train_ratio,
            "transaction_cost_pct": transaction_cost_pct,
            "max_allocation": max_allocation,
            "initial_cash": initial_cash,
            "seed": seed,
            "early_stop_patience": patience,
        },
        "validation_ddpg": best_val_metrics,
        "validation_buy_and_hold": best_bh_metrics,
        "artifacts": {
            "best_actor": os.path.join(checkpoint_dir, "best_actor.pth"),
            "best_critic": os.path.join(checkpoint_dir, "best_critic.pth"),
            "equity_plot": plot_path,
        },
    }

    report_path = os.path.join(checkpoint_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Validation Summary (best checkpoint) ===")
    print(
        "DDPG: "
        f"EndEq={best_val_metrics['end_equity']:.2f}, "
        f"Return={best_val_metrics['total_return_pct']:.2f}%, "
        f"Sharpe~={best_val_metrics['sharpe_approx']:.3f}, "
        f"MaxDD={best_val_metrics['max_drawdown_pct']:.2f}%"
    )
    print(
        "Buy&Hold: "
        f"EndEq={best_bh_metrics['end_equity']:.2f}, "
        f"Return={best_bh_metrics['total_return_pct']:.2f}%, "
        f"Sharpe~={best_bh_metrics['sharpe_approx']:.3f}, "
        f"MaxDD={best_bh_metrics['max_drawdown_pct']:.2f}%"
    )
    print(f"Saved report: {report_path}")
    print(f"Saved plot:   {plot_path}")


def eval_only(
    dataset_path: str,
    checkpoint_dir: str,
    train_ratio: float,
    transaction_cost_pct: float,
    max_allocation: float,
    initial_cash: float,
    seed: int,
):
    set_seed(seed)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    actor_path = os.path.join(checkpoint_dir, "best_actor.pth")
    if not os.path.exists(actor_path):
        raise FileNotFoundError(f"Actor checkpoint not found at {actor_path}")

    data = StockData(dataset_path)
    _, val_df = split_data(data.data, train_ratio=train_ratio)

    val_env = StockTradingEnv(
        val_df,
        initial_cash=initial_cash,
        transaction_cost_pct=transaction_cost_pct,
        max_allocation=max_allocation,
    )
    actor = Actor(state_dim=val_env.observation_space.shape[0], action_dim=val_env.action_space.shape[0])
    actor.load_state_dict(torch.load(actor_path, map_location="cpu"))
    actor.eval()

    _, val_curve, _, _ = run_policy_episode(val_env, actor)
    bh_curve = buy_and_hold_equity_curve(val_df, initial_cash=initial_cash)
    val_metrics = compute_metrics(val_curve)
    bh_metrics = compute_metrics(bh_curve)

    plot_path = os.path.join(checkpoint_dir, "validation_equity_curve.png")
    save_equity_plot(val_curve, bh_curve, plot_path)

    report = {
        "mode": "eval_only",
        "data": {
            "total_rows": int(len(data.data)),
            "val_rows": int(len(val_df)),
        },
        "config": {
            "train_ratio": train_ratio,
            "transaction_cost_pct": transaction_cost_pct,
            "max_allocation": max_allocation,
            "initial_cash": initial_cash,
            "seed": seed,
        },
        "validation_ddpg": val_metrics,
        "validation_buy_and_hold": bh_metrics,
        "artifacts": {
            "best_actor": actor_path,
            "equity_plot": plot_path,
        },
    }
    report_path = os.path.join(checkpoint_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Eval-Only Validation Summary ===")
    print(
        "DDPG: "
        f"EndEq={val_metrics['end_equity']:.2f}, "
        f"Return={val_metrics['total_return_pct']:.2f}%, "
        f"Sharpe~={val_metrics['sharpe_approx']:.3f}, "
        f"MaxDD={val_metrics['max_drawdown_pct']:.2f}%"
    )
    print(
        "Buy&Hold: "
        f"EndEq={bh_metrics['end_equity']:.2f}, "
        f"Return={bh_metrics['total_return_pct']:.2f}%, "
        f"Sharpe~={bh_metrics['sharpe_approx']:.3f}, "
        f"MaxDD={bh_metrics['max_drawdown_pct']:.2f}%"
    )
    print(f"Saved report: {report_path}")
    print(f"Saved plot:   {plot_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a DDPG stock trading agent.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH, help="Path to CSV dataset")
    parser.add_argument("--episodes", type=int, default=100, help="Number of training episodes")
    parser.add_argument("--batch-size", type=int, default=64, help="DDPG batch size")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Model output directory")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio [0.5, 0.95]")
    parser.add_argument("--transaction-cost", type=float, default=0.001, help="Cost per trade side (e.g. 0.001=0.1%)")
    parser.add_argument("--max-allocation", type=float, default=0.95, help="Max capital allocation to stock [0,1]")
    parser.add_argument("--initial-cash", type=float, default=100000.0, help="Starting cash balance")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience on validation equity")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate saved best_actor.pth")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.eval_only:
        eval_only(
            dataset_path=args.dataset,
            checkpoint_dir=args.checkpoint_dir,
            train_ratio=args.train_ratio,
            transaction_cost_pct=args.transaction_cost,
            max_allocation=args.max_allocation,
            initial_cash=args.initial_cash,
            seed=args.seed,
        )
    else:
        train(
            dataset_path=args.dataset,
            episodes=args.episodes,
            batch_size=args.batch_size,
            checkpoint_dir=args.checkpoint_dir,
            train_ratio=args.train_ratio,
            transaction_cost_pct=args.transaction_cost,
            max_allocation=args.max_allocation,
            initial_cash=args.initial_cash,
            seed=args.seed,
            patience=args.patience,
        )
