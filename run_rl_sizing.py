#!/usr/bin/env python3
"""Reinforcement Learning agent for dynamic position sizing.

Learns optimal bet sizing from historical trade outcomes using a DQN agent.
Compares RL-learned sizing against the fixed quarter-Kelly baseline used
by the existing bankroll simulation.

The environment presents trades chronologically. At each step the agent
observes portfolio state + trade characteristics and chooses a position
size fraction. Reward = realized PnL with a Sharpe-style variance penalty
to encourage consistent returns over aggressive bets.

Prerequisites:
  - run_backtest.py must have been run (creates market_snapshots.parquet)
  - Optionally run_liquidity_analysis.py (creates market_liquidity.parquet)

Usage:
    python run_rl_sizing.py                                    # defaults
    python run_rl_sizing.py --episodes 500 --lr 3e-4           # tune training
    python run_rl_sizing.py -c config/strategy.yaml            # custom config
    python run_rl_sizing.py --holdout-start 2026-01-01         # custom holdout
"""

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tqdm import tqdm

from src.strategy.simulator import simulate_trades
from src.strategy.bankroll import simulate_bankroll
from src.utils.logging import setup_logger

logger = setup_logger("run_rl_sizing", log_file="reports/strategy/rl_sizing.log")


# ─── Device detection ────────────────────────────────────────────────────────

def get_device():
    """Detect GPU and return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return device
    else:
        print("  Device: CPU")
        return torch.device("cpu")


# ─── Trading Environment ─────────────────────────────────────────────────────

class TradingEnv:
    """Gym-like trading environment for position sizing.

    Presents historical trades in chronological order. The agent picks
    a position size fraction for each trade and receives a reward based
    on realized PnL with a variance penalty.

    State vector (7 features):
      0. bankroll_frac   — current bankroll / initial bankroll
      1. price           — entry yes_price (0.80–0.95)
      2. horizon         — normalized hold horizon (hours / 672)
      3. volatility      — rolling std of recent PnL outcomes
      4. concentration   — fraction of bankroll locked in open positions
      5. recent_win_rate — win rate over last 20 trades
      6. drawdown_pct    — current drawdown from peak equity

    Action: index into N_BINS discrete sizing fractions from 0 to max_frac.
    """

    N_BINS = 10
    STATE_DIM = 7
    MAX_HORIZON = 672.0  # 28 days in hours

    def __init__(self, trades_df: pd.DataFrame, initial_bankroll: float,
                 max_frac: float = 0.25, spread_label: str = "baseline",
                 variance_penalty: float = 0.5):
        self.trades = trades_df.sort_values("snapshot_actual_ts").reset_index(drop=True)
        self.initial_bankroll = initial_bankroll
        self.max_frac = max_frac
        self.spread_label = spread_label
        self.variance_penalty = variance_penalty
        self.entry_col = f"entry_price_{spread_label}"
        self.pnl_col = f"pnl_{spread_label}"

        # Pre-compute resolution timestamps
        self.trades["resolution_ts"] = (
            self.trades["snapshot_actual_ts"]
            + self.trades["snapshot_horizon_hours"] * 3600
        ).astype(int)

        # Action bins: evenly spaced from 0 to max_frac
        # Bin 0 = skip trade (size 0), bin N_BINS-1 = max_frac
        self.action_fracs = np.linspace(0, max_frac, self.N_BINS)

        self.reset()

    def reset(self):
        """Reset environment to beginning of trade sequence."""
        self.step_idx = 0
        self.bankroll = self.initial_bankroll
        self.peak_equity = self.initial_bankroll
        self.open_positions = []
        self.recent_pnls = deque(maxlen=20)
        self.recent_outcomes = deque(maxlen=20)
        self.all_pnls = []
        self.trade_log = []
        return self._get_state()

    def _resolve_expired(self, current_ts: int):
        """Close positions that have resolved by current_ts."""
        still_open = []
        for pos in self.open_positions:
            if pos["resolution_ts"] <= current_ts:
                self.bankroll += pos["capital"] + pos["pnl"]
            else:
                still_open.append(pos)
        self.open_positions = still_open

    def _get_state(self) -> np.ndarray:
        """Build state vector for the current trade."""
        if self.step_idx >= len(self.trades):
            return np.zeros(self.STATE_DIM, dtype=np.float32)

        row = self.trades.iloc[self.step_idx]

        # 0. Bankroll fraction relative to initial
        bankroll_frac = self.bankroll / self.initial_bankroll

        # 1. Price (already in 0-1 range)
        price = row["yes_price"]

        # 2. Normalized horizon
        horizon = row["snapshot_horizon_hours"] / self.MAX_HORIZON

        # 3. Volatility: rolling std of recent PnL (normalized)
        if len(self.recent_pnls) >= 2:
            volatility = np.std(list(self.recent_pnls)) / self.initial_bankroll
        else:
            volatility = 0.0

        # 4. Portfolio concentration: locked capital / total equity
        locked = sum(p["capital"] for p in self.open_positions)
        total_equity = self.bankroll + locked
        concentration = locked / total_equity if total_equity > 0 else 0.0

        # 5. Recent win rate
        if len(self.recent_outcomes) > 0:
            recent_win_rate = sum(self.recent_outcomes) / len(self.recent_outcomes)
        else:
            recent_win_rate = 0.5  # prior

        # 6. Drawdown from peak
        if self.peak_equity > 0:
            drawdown_pct = (self.peak_equity - total_equity) / self.peak_equity
        else:
            drawdown_pct = 0.0

        state = np.array([
            bankroll_frac,
            price,
            horizon,
            volatility,
            concentration,
            recent_win_rate,
            drawdown_pct,
        ], dtype=np.float32)

        return state

    def step(self, action: int):
        """Execute one trade with the chosen position size.

        Returns: (next_state, reward, done, info)
        """
        if self.step_idx >= len(self.trades):
            return self._get_state(), 0.0, True, {}

        row = self.trades.iloc[self.step_idx]
        entry_ts = int(row["snapshot_actual_ts"])
        resolution_ts = int(row["resolution_ts"])
        entry_price = row[self.entry_col]
        pnl_per_token = row[self.pnl_col]

        # Resolve expired positions first
        self._resolve_expired(entry_ts)

        # Determine bet size from action
        frac = self.action_fracs[action]
        bet_size = frac * self.bankroll
        bet_size = min(bet_size, self.bankroll)
        bet_size = max(bet_size, 0.0)

        trade_pnl = 0.0
        if bet_size >= 1.0 and entry_price > 0:  # minimum $1 to execute
            n_tokens = bet_size / entry_price
            trade_pnl = n_tokens * pnl_per_token

            self.bankroll -= bet_size
            self.open_positions.append({
                "resolution_ts": resolution_ts,
                "capital": bet_size,
                "pnl": trade_pnl,
            })

        # Track state
        self.recent_pnls.append(trade_pnl)
        self.recent_outcomes.append(1 if pnl_per_token > 0 else 0)
        self.all_pnls.append(trade_pnl)

        # Update peak equity
        locked = sum(p["capital"] for p in self.open_positions)
        total_equity = self.bankroll + locked
        if total_equity > self.peak_equity:
            self.peak_equity = total_equity

        # Reward: PnL normalized by initial bankroll, with variance penalty
        reward = trade_pnl / self.initial_bankroll

        # Variance penalty: penalize large swings in recent returns
        if len(self.all_pnls) >= 5:
            recent_returns = np.array(self.all_pnls[-20:]) / self.initial_bankroll
            reward -= self.variance_penalty * np.std(recent_returns)

        # Log trade
        self.trade_log.append({
            "timestamp": entry_ts,
            "action": action,
            "frac": round(frac, 4),
            "bet_size": round(bet_size, 2),
            "trade_pnl": round(trade_pnl, 2),
            "bankroll": round(self.bankroll + locked, 2),
            "resolved_yes": int(row["resolved_yes"]),
        })

        self.step_idx += 1
        done = self.step_idx >= len(self.trades)

        # If done, resolve all remaining positions
        if done:
            for pos in self.open_positions:
                self.bankroll += pos["capital"] + pos["pnl"]
            self.open_positions = []

        next_state = self._get_state()
        info = {"trade_pnl": trade_pnl, "bet_size": bet_size, "frac": frac}
        return next_state, reward, done, info

    def get_final_bankroll(self) -> float:
        """Return final bankroll after all positions resolved."""
        remaining = self.bankroll
        for pos in self.open_positions:
            remaining += pos["capital"] + pos["pnl"]
        return remaining


# ─── DQN Network ──────────────────────────────────────────────────────────────

class DQNetwork(nn.Module):
    """Dueling DQN network for position sizing.

    Dueling architecture separates value estimation from action advantages,
    which helps the agent learn state values even for actions it rarely takes.
    """

    def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # Value stream: estimates V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        # Advantage stream: estimates A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        # Dueling: Q(s,a) = V(s) + A(s,a) - mean(A)
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q_values


# ─── Replay Buffer ────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Fixed-size experience replay buffer for DQN training."""

    def __init__(self, capacity: int = 50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ─── DQN Agent ────────────────────────────────────────────────────────────────

class DQNAgent:
    """Double DQN agent with target network and epsilon-greedy exploration.

    Uses Double DQN (action selection from online net, evaluation from target
    net) to reduce overestimation bias. Target network is soft-updated each
    step with a small tau.
    """

    def __init__(self, state_dim: int, n_actions: int, lr: float = 1e-3,
                 gamma: float = 0.99, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05, epsilon_decay: int = 200,
                 tau: float = 0.005, buffer_size: int = 50000,
                 batch_size: int = 64, device: torch.device = None):

        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.tau = tau
        self.batch_size = batch_size
        self.device = device or torch.device("cpu")

        # Online and target networks
        self.online_net = DQNetwork(state_dim, n_actions).to(self.device)
        self.target_net = DQNetwork(state_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size)
        self.steps_done = 0

    def get_epsilon(self, episode: int) -> float:
        """Exponential epsilon decay."""
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-episode / self.epsilon_decay)

    def select_action(self, state: np.ndarray, episode: int,
                      evaluate: bool = False) -> int:
        """Epsilon-greedy action selection."""
        epsilon = 0.0 if evaluate else self.get_epsilon(episode)

        if np.random.random() < epsilon:
            return np.random.randint(self.n_actions)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_t)
            return q_values.argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done):
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self) -> float:
        """Sample a batch and perform one gradient step. Returns loss."""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        q_values = self.online_net(states_t)
        q_current = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Double DQN: select actions with online net, evaluate with target net
        with torch.no_grad():
            next_actions = self.online_net(next_states_t).argmax(dim=1)
            q_next = self.target_net(next_states_t).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)
            q_target = rewards_t + self.gamma * q_next * (1.0 - dones_t)

        loss = nn.SmoothL1Loss()(q_current, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()

        # Soft update target network
        for target_param, online_param in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            target_param.data.copy_(
                self.tau * online_param.data + (1.0 - self.tau) * target_param.data
            )

        self.steps_done += 1
        return loss.item()


# ─── Kelly Baseline ───────────────────────────────────────────────────────────

def run_kelly_baseline(trades_df: pd.DataFrame, config: dict,
                       spread_label: str = "baseline") -> dict:
    """Run the existing quarter-Kelly bankroll simulation for comparison."""
    eq_df = simulate_bankroll(trades_df, config, spread_label)

    if len(eq_df) == 0:
        strat = config.get("strategy", {})
        initial = strat.get("bankroll", 10000)
        return {
            "final_bankroll": initial,
            "total_return_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "n_trades": 0,
        }

    initial = eq_df.attrs.get("initial_bankroll", 10000)
    final = eq_df.attrs.get("final_bankroll", initial)

    # Compute Sharpe from per-trade returns
    returns = eq_df["trade_pnl"] / eq_df["bet_size"]
    mean_ret = returns.mean()
    std_ret = returns.std()
    sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0.0

    # Max drawdown from equity curve
    equity = eq_df["total_equity"].values
    peak = np.maximum.accumulate(equity)
    drawdowns = (peak - equity) / peak
    max_dd = drawdowns.max() if len(drawdowns) > 0 else 0.0

    return {
        "final_bankroll": round(final, 2),
        "total_return_pct": round((final / initial - 1) * 100, 2),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
        "n_trades": len(eq_df),
    }


# ─── RL Evaluation ────────────────────────────────────────────────────────────

def evaluate_rl_agent(agent: DQNAgent, env: TradingEnv) -> dict:
    """Run the trained agent greedily (no exploration) and collect metrics."""
    state = env.reset()
    done = False
    total_reward = 0.0
    n_trades = 0

    while not done:
        action = agent.select_action(state, episode=0, evaluate=True)
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        if info.get("bet_size", 0) >= 1.0:
            n_trades += 1
        state = next_state

    final = env.get_final_bankroll()
    initial = env.initial_bankroll

    # Compute metrics from trade log
    log = env.trade_log
    if len(log) == 0:
        return {
            "final_bankroll": round(initial, 2),
            "total_return_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "n_trades": 0,
            "total_reward": 0.0,
            "avg_frac": 0.0,
            "trade_log": [],
        }

    log_df = pd.DataFrame(log)
    traded = log_df[log_df["bet_size"] >= 1.0]

    if len(traded) > 0:
        returns = traded["trade_pnl"] / traded["bet_size"]
        mean_ret = returns.mean()
        std_ret = returns.std()
        sharpe = mean_ret / std_ret * np.sqrt(252) if std_ret > 0 else 0.0

        equity = traded["bankroll"].values
        peak = np.maximum.accumulate(equity)
        drawdowns = (peak - equity) / peak
        max_dd = drawdowns.max() if len(drawdowns) > 0 else 0.0
        avg_frac = traded["frac"].mean()
    else:
        sharpe = 0.0
        max_dd = 0.0
        avg_frac = 0.0

    return {
        "final_bankroll": round(final, 2),
        "total_return_pct": round((final / initial - 1) * 100, 2),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
        "n_trades": len(traded),
        "total_reward": round(total_reward, 4),
        "avg_frac": round(avg_frac, 4),
        "trade_log": log,
    }


# ─── Training Loop ───────────────────────────────────────────────────────────

def train_rl_agent(agent: DQNAgent, train_env: TradingEnv,
                   n_episodes: int, update_freq: int = 4) -> list:
    """Train the DQN agent over multiple episodes.

    Each episode replays the full training trade sequence. The agent
    learns to size positions based on portfolio state, trade features,
    and realized outcomes.

    Returns list of per-episode metrics for tracking convergence.
    """
    episode_stats = []

    pbar = tqdm(range(n_episodes), desc="Training RL agent", unit="ep")
    for episode in pbar:
        state = train_env.reset()
        done = False
        episode_reward = 0.0
        episode_loss = 0.0
        n_updates = 0
        step = 0

        while not done:
            action = agent.select_action(state, episode)
            next_state, reward, done, info = train_env.step(action)

            agent.store_transition(state, action, reward, next_state, done)

            # Update network every update_freq steps
            if step % update_freq == 0:
                loss = agent.update()
                episode_loss += loss
                n_updates += 1

            episode_reward += reward
            state = next_state
            step += 1

        final = train_env.get_final_bankroll()
        epsilon = agent.get_epsilon(episode)
        avg_loss = episode_loss / max(n_updates, 1)

        stats = {
            "episode": episode,
            "reward": round(episode_reward, 4),
            "final_bankroll": round(final, 2),
            "avg_loss": round(avg_loss, 6),
            "epsilon": round(epsilon, 4),
        }
        episode_stats.append(stats)

        # Update progress bar
        pbar.set_postfix({
            "reward": f"{episode_reward:.2f}",
            "bankroll": f"${final:,.0f}",
            "eps": f"{epsilon:.3f}",
            "loss": f"{avg_loss:.4f}",
        })

    return episode_stats


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run(config_path: str, n_episodes: int = 300, lr: float = 1e-3,
        holdout_start: str = "2026-01-01", variance_penalty: float = 0.5):
    config = load_config(config_path)
    strat = config.get("strategy", {})
    initial_bankroll = strat.get("bankroll", 10000)
    kelly_frac = strat.get("kelly_fraction", 0.25)
    spread_label = "baseline"

    print("=" * 70)
    print("RL POSITION SIZING — DQN AGENT vs QUARTER-KELLY BASELINE")
    print("=" * 70)

    device = get_device()
    print(f"  Config: {config_path}")
    print(f"  Episodes: {n_episodes}")
    print(f"  Learning rate: {lr}")
    print(f"  Holdout start: {holdout_start}")
    print(f"  Initial bankroll: ${initial_bankroll:,.0f}")
    print(f"  Kelly fraction: {kelly_frac}")
    print(f"  Variance penalty: {variance_penalty}")

    # ── Load data ─────────────────────────────────────────────────────────
    snap_path = Path("data/processed/market_snapshots.parquet")
    if not snap_path.exists():
        print(f"\nERROR: {snap_path} not found.")
        print("Run 'python run_backtest.py -c config/all_outcomes.yaml' first.")
        sys.exit(1)

    print(f"\n[1/5] Loading snapshots...")
    snapshots = pd.read_parquet(snap_path)
    logger.info(f"Loaded {len(snapshots):,} snapshots")

    # Simulate trades to get entry prices and PnL
    trades = simulate_trades(snapshots, config)
    if len(trades) == 0:
        print("ERROR: No trades generated. Check entry bands in config.")
        sys.exit(1)

    print(f"  {len(trades):,} trades simulated")

    # ── Train/holdout split ───────────────────────────────────────────────
    print(f"\n[2/5] Splitting into train / holdout...")

    holdout_ts = int(datetime.strptime(holdout_start, "%Y-%m-%d").timestamp())
    train_trades = trades[trades["snapshot_actual_ts"] < holdout_ts].copy()
    holdout_trades = trades[trades["snapshot_actual_ts"] >= holdout_ts].copy()

    if len(train_trades) < 50:
        print(f"ERROR: Only {len(train_trades)} training trades (need >= 50).")
        print("Try an earlier holdout start date.")
        sys.exit(1)

    if len(holdout_trades) < 10:
        print(f"WARNING: Only {len(holdout_trades)} holdout trades — results may be unreliable.")

    print(f"  Train: {len(train_trades):,} trades")
    print(f"  Holdout: {len(holdout_trades):,} trades")

    # ── Train the RL agent ────────────────────────────────────────────────
    print(f"\n[3/5] Training DQN agent ({n_episodes} episodes)...")
    t0 = time.time()

    train_env = TradingEnv(
        train_trades, initial_bankroll,
        max_frac=kelly_frac, spread_label=spread_label,
        variance_penalty=variance_penalty,
    )

    agent = DQNAgent(
        state_dim=TradingEnv.STATE_DIM,
        n_actions=TradingEnv.N_BINS,
        lr=lr,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=max(n_episodes // 5, 20),
        tau=0.005,
        buffer_size=min(len(train_trades) * n_episodes, 100000),
        batch_size=min(64, len(train_trades) // 2),
        device=device,
    )

    episode_stats = train_rl_agent(agent, train_env, n_episodes)
    train_time = time.time() - t0
    print(f"  Training completed in {train_time:.1f}s")

    # Show convergence summary
    if len(episode_stats) >= 10:
        early_reward = np.mean([s["reward"] for s in episode_stats[:10]])
        late_reward = np.mean([s["reward"] for s in episode_stats[-10:]])
        early_bank = np.mean([s["final_bankroll"] for s in episode_stats[:10]])
        late_bank = np.mean([s["final_bankroll"] for s in episode_stats[-10:]])
        print(f"  Convergence: reward {early_reward:.2f} -> {late_reward:.2f}")
        print(f"  Convergence: bankroll ${early_bank:,.0f} -> ${late_bank:,.0f}")

    # ── Evaluate on holdout ───────────────────────────────────────────────
    print(f"\n[4/5] Evaluating on holdout period...")

    # RL agent evaluation
    holdout_env = TradingEnv(
        holdout_trades, initial_bankroll,
        max_frac=kelly_frac, spread_label=spread_label,
        variance_penalty=variance_penalty,
    )
    rl_results = evaluate_rl_agent(agent, holdout_env)

    # Kelly baseline on holdout (uses the same initial bankroll)
    holdout_config = config.copy()
    kelly_results = run_kelly_baseline(holdout_trades, holdout_config, spread_label)

    # Also evaluate RL agent on training set for comparison
    train_env_eval = TradingEnv(
        train_trades, initial_bankroll,
        max_frac=kelly_frac, spread_label=spread_label,
        variance_penalty=variance_penalty,
    )
    rl_train_results = evaluate_rl_agent(agent, train_env_eval)

    kelly_train_results = run_kelly_baseline(train_trades, config, spread_label)

    # ── Print comparison ──────────────────────────────────────────────────
    print(f"\n[5/5] Results")

    print("\n" + "=" * 70)
    print("TRAINING SET PERFORMANCE")
    print("=" * 70)
    print(f"  {'Metric':<25s} {'RL Agent':>15s} {'Quarter-Kelly':>15s}")
    print(f"  {'-'*25} {'-'*15} {'-'*15}")
    print(f"  {'Final Bankroll':<25s} {'${:,.0f}'.format(rl_train_results['final_bankroll']):>15s} {'${:,.0f}'.format(kelly_train_results['final_bankroll']):>15s}")
    print(f"  {'Total Return':<25s} {'{:+.1f}%'.format(rl_train_results['total_return_pct']):>15s} {'{:+.1f}%'.format(kelly_train_results['total_return_pct']):>15s}")
    print(f"  {'Sharpe Ratio':<25s} {'{:.3f}'.format(rl_train_results['sharpe']):>15s} {'{:.3f}'.format(kelly_train_results['sharpe']):>15s}")
    print(f"  {'Max Drawdown':<25s} {'{:.1%}'.format(rl_train_results['max_drawdown']):>15s} {'{:.1%}'.format(kelly_train_results['max_drawdown']):>15s}")
    print(f"  {'Trades Executed':<25s} {'{:,}'.format(rl_train_results['n_trades']):>15s} {'{:,}'.format(kelly_train_results['n_trades']):>15s}")
    if rl_train_results['avg_frac'] > 0:
        print(f"  {'Avg Sizing Fraction':<25s} {'{:.3f}'.format(rl_train_results['avg_frac']):>15s} {'{:.3f}'.format(kelly_frac):>15s}")

    print("\n" + "=" * 70)
    print("HOLDOUT PERIOD PERFORMANCE")
    print("=" * 70)
    print(f"  {'Metric':<25s} {'RL Agent':>15s} {'Quarter-Kelly':>15s}")
    print(f"  {'-'*25} {'-'*15} {'-'*15}")
    print(f"  {'Final Bankroll':<25s} {'${:,.0f}'.format(rl_results['final_bankroll']):>15s} {'${:,.0f}'.format(kelly_results['final_bankroll']):>15s}")
    print(f"  {'Total Return':<25s} {'{:+.1f}%'.format(rl_results['total_return_pct']):>15s} {'{:+.1f}%'.format(kelly_results['total_return_pct']):>15s}")
    print(f"  {'Sharpe Ratio':<25s} {'{:.3f}'.format(rl_results['sharpe']):>15s} {'{:.3f}'.format(kelly_results['sharpe']):>15s}")
    print(f"  {'Max Drawdown':<25s} {'{:.1%}'.format(rl_results['max_drawdown']):>15s} {'{:.1%}'.format(kelly_results['max_drawdown']):>15s}")
    print(f"  {'Trades Executed':<25s} {'{:,}'.format(rl_results['n_trades']):>15s} {'{:,}'.format(kelly_results['n_trades']):>15s}")
    if rl_results['avg_frac'] > 0:
        print(f"  {'Avg Sizing Fraction':<25s} {'{:.3f}'.format(rl_results['avg_frac']):>15s} {'{:.3f}'.format(kelly_frac):>15s}")

    # Comparison verdict
    rl_better = rl_results["final_bankroll"] > kelly_results["final_bankroll"]
    diff = rl_results["final_bankroll"] - kelly_results["final_bankroll"]
    print(f"\n  Holdout difference: ${diff:+,.0f} "
          f"({'RL wins' if rl_better else 'Kelly wins'})")
    print("=" * 70)

    # ── Save results ──────────────────────────────────────────────────────
    output_dir = Path("reports/strategy")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "rl_sizing_results.json"

    # Build action distribution from holdout evaluation
    if rl_results["trade_log"]:
        action_counts = {}
        for entry in rl_results["trade_log"]:
            a = entry["action"]
            action_counts[str(a)] = action_counts.get(str(a), 0) + 1
    else:
        action_counts = {}

    results = {
        "run_timestamp": datetime.now().isoformat(),
        "config_path": config_path,
        "hyperparameters": {
            "n_episodes": n_episodes,
            "learning_rate": lr,
            "gamma": 0.99,
            "epsilon_decay": max(n_episodes // 5, 20),
            "variance_penalty": variance_penalty,
            "state_dim": TradingEnv.STATE_DIM,
            "n_action_bins": TradingEnv.N_BINS,
            "max_sizing_frac": kelly_frac,
            "action_fracs": [round(f, 4) for f in np.linspace(0, kelly_frac, TradingEnv.N_BINS).tolist()],
        },
        "data": {
            "total_trades": len(trades),
            "train_trades": len(train_trades),
            "holdout_trades": len(holdout_trades),
            "holdout_start": holdout_start,
            "initial_bankroll": initial_bankroll,
        },
        "training": {
            "train_time_seconds": round(train_time, 1),
            "final_episode_reward": episode_stats[-1]["reward"] if episode_stats else 0,
            "final_episode_bankroll": episode_stats[-1]["final_bankroll"] if episode_stats else 0,
            "convergence": {
                "early_avg_reward": round(np.mean([s["reward"] for s in episode_stats[:10]]), 4) if len(episode_stats) >= 10 else 0,
                "late_avg_reward": round(np.mean([s["reward"] for s in episode_stats[-10:]]), 4) if len(episode_stats) >= 10 else 0,
            },
        },
        "holdout_results": {
            "rl_agent": {
                "final_bankroll": rl_results["final_bankroll"],
                "total_return_pct": rl_results["total_return_pct"],
                "sharpe": rl_results["sharpe"],
                "max_drawdown": rl_results["max_drawdown"],
                "n_trades": rl_results["n_trades"],
                "avg_sizing_frac": rl_results["avg_frac"],
                "action_distribution": action_counts,
            },
            "kelly_baseline": kelly_results,
        },
        "train_results": {
            "rl_agent": {
                "final_bankroll": rl_train_results["final_bankroll"],
                "total_return_pct": rl_train_results["total_return_pct"],
                "sharpe": rl_train_results["sharpe"],
                "max_drawdown": rl_train_results["max_drawdown"],
                "n_trades": rl_train_results["n_trades"],
                "avg_sizing_frac": rl_train_results["avg_frac"],
            },
            "kelly_baseline": kelly_train_results,
        },
    }

    output_path.write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nResults saved to {output_path}")
    logger.info(f"RL sizing results saved to {output_path}")

    # Save model weights
    model_path = output_dir / "rl_sizing_model.pt"
    torch.save({
        "online_net_state_dict": agent.online_net.state_dict(),
        "target_net_state_dict": agent.target_net.state_dict(),
        "state_dim": TradingEnv.STATE_DIM,
        "n_actions": TradingEnv.N_BINS,
        "action_fracs": train_env.action_fracs.tolist(),
    }, model_path)
    print(f"Model weights saved to {model_path}")

    logger.info("=== RL sizing pipeline complete ===")


def main():
    parser = argparse.ArgumentParser(
        description="RL Position Sizing — DQN agent for dynamic bet sizing"
    )
    parser.add_argument(
        "-c", "--config",
        default="config/strategy.yaml",
        help="Path to strategy YAML config (default: config/strategy.yaml)",
    )
    parser.add_argument(
        "--episodes", type=int, default=300,
        help="Number of training episodes (default: 300)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate for the DQN optimizer (default: 1e-3)",
    )
    parser.add_argument(
        "--holdout-start", type=str, default="2026-01-01",
        help="Start date for holdout period (default: 2026-01-01)",
    )
    parser.add_argument(
        "--variance-penalty", type=float, default=0.5,
        help="Sharpe-style variance penalty weight in reward (default: 0.5)",
    )
    args = parser.parse_args()

    run(
        config_path=args.config,
        n_episodes=args.episodes,
        lr=args.lr,
        holdout_start=args.holdout_start,
        variance_penalty=args.variance_penalty,
    )


if __name__ == "__main__":
    main()
