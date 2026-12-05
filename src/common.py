import os
import json
import numpy as np
import pandas as pd
import yfinance as yf
import gymnasium as gym
from gymnasium import spaces
from alpaca.trading.client import TradingClient

FEATURES = ["Returns", "RSI", "MACD_Pct", "SMA_Ratio", "ADX", "ATR_Pct", "BB_Position", "Volume_Change"]


def config():
    with open("config.json", "r") as f:
        return json.load(f)


def client():
    paper = os.environ.get("ALPACA_PAPER", "true").lower() == "true"
    return TradingClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"], paper=paper)


def holdings(c):
    result = {}
    for p in c.get_all_positions():
        asset_class = getattr(p.asset_class, "value", str(p.asset_class))
        if asset_class == "us_equity":
            result[p.symbol] = p
    return result


def download(ticker, period):
    ticker = ticker.replace(".", "-")
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df


def indicators(df):
    df = df.copy()
    cl = df["Close"]
    df["Returns"] = cl.pct_change()
    df["SMA_20"] = cl.rolling(20).mean()
    df["SMA_50"] = cl.rolling(50).mean()
    df["SMA_Ratio"] = df["SMA_20"] / df["SMA_50"]

    d = cl.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + gain / loss)

    ema12 = cl.ewm(span=12, adjust=False).mean()
    ema26 = cl.ewm(span=26, adjust=False).mean()
    df["MACD_Pct"] = (ema12 - ema26) / cl

    prev_close = cl.shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ATR_Pct"] = atr / cl

    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    df["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    mid = cl.rolling(20).mean()
    sd = cl.rolling(20).std()
    df["BB_Position"] = (cl - (mid - 2 * sd)) / (4 * sd)

    df["Volume_Change"] = df["Volume"].pct_change()

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


class StockTradingEnv(gym.Env):
    def __init__(self, features, returns, cost=0.001):
        super().__init__()
        self.features = np.asarray(features, dtype=np.float32)
        self.returns = np.asarray(returns, dtype=np.float32)
        self.cost = cost
        n_features = self.features.shape[1]
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_features + 1,), dtype=np.float32
        )
        self.action_map = {0: -1, 1: 0, 2: 1}
        self.i = 0
        self.position = 0

    def _obs(self):
        return np.append(self.features[self.i], np.float32(self.position)).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.i = 0
        self.position = 0
        return self._obs(), {}

    def step(self, action):
        new = self.action_map[int(action)]
        fee = abs(new - self.position) * self.cost
        self.i += 1
        reward = new * float(self.returns[self.i]) - fee
        self.position = new
        terminated = self.i >= len(self.returns) - 1
        return self._obs(), float(reward), bool(terminated), False, {}


def backtest(model, feats, rets):
    env = StockTradingEnv(feats, rets)
    obs, _ = env.reset()
    rewards = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)
        rewards.append(reward)
    out = np.array(rewards, dtype=np.float64)
    total = float(np.prod(1 + out) - 1)
    sharpe = float(np.sqrt(252) * np.mean(out) / (np.std(out) + 1e-9))
    buyhold = float(np.prod(1 + np.asarray(rets, dtype=np.float64)[1:]) - 1)
    return total, sharpe, buyhold
