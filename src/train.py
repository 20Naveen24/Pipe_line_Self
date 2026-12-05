import os
import json
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import PPO
from common import *


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    cfg = config()
    c = client()
    held = holdings(c)
    tickers = sorted(set(list(held.keys()) + list(cfg.get("watchlist", []))))
    print("Tickers:", tickers)

    metas = []
    for ticker in tickers:
        try:
            print("Training", ticker)
            df = indicators(download(ticker, "5y"))
            split = int(len(df) * 0.7)
            train = df.iloc[:split]
            test = df.iloc[split:]

            scaler = StandardScaler()
            scaler.fit(train[FEATURES])
            train_features = scaler.transform(train[FEATURES])
            test_features = scaler.transform(test[FEATURES])

            model = PPO(
                "MlpPolicy",
                StockTradingEnv(train_features, train["Returns"].values),
                learning_rate=3e-4,
                n_steps=1024,
                batch_size=64,
                gamma=0.99,
                ent_coef=0.01,
                seed=42,
                device="cpu",
                verbose=0,
            )
            model.learn(total_timesteps=100000)

            ret, sharpe, buyhold = backtest(model, test_features, test["Returns"].values)
            test_days = len(test) - 1
            validated = bool((ret > buyhold) and (sharpe > 0.5) and (test_days >= 150))

            meta = {
                "ticker": ticker,
                "validated": validated,
                "ret": float(ret),
                "buyhold": float(buyhold),
                "sharpe": float(sharpe),
                "test_days": int(test_days),
            }

            model.save(f"models/{ticker}")
            joblib.dump(scaler, f"models/{ticker}_scaler.joblib")
            with open(f"models/{ticker}_meta.json", "w") as f:
                json.dump(meta, f)

            print(meta)
            metas.append(meta)
        except Exception as e:
            print(f"{ticker} FAILED: {e}")
            continue

    pd.DataFrame(metas).to_csv("reports/training_summary.csv", index=False)


if __name__ == "__main__":
    main()
