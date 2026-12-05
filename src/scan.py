import os
import json
import datetime
import traceback
import joblib
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus
from common import *
import alerts

NAMES = {0: "SHORT", 1: "CASH", 2: "LONG"}
ORDER = {"EXIT": 0, "HOLD": 1, "ENTRY IDEA": 2}


def run():
    cfg = config()
    c = client()
    held = holdings(c)
    sell_on = os.environ.get("ENABLE_SELL", "0") == "1"
    stop = cfg.get("stop_loss", 0.07)
    paper = os.environ.get("ALPACA_PAPER", "true").lower() == "true"
    mode = "PAPER" if paper else "LIVE"

    tickers = sorted(set(list(held.keys()) + list(cfg.get("watchlist", []))))
    rows = []

    for ticker in tickers:
        row = {
            "ticker": ticker,
            "signal": "",
            "reason": "",
            "confidence": "",
            "pnl": "",
            "validated": "",
            "order": "",
            "last_date": "",
        }
        try:
            if not os.path.exists(f"models/{ticker}.zip"):
                row["signal"] = "NO MODEL"
                row["reason"] = "run weekly-train first"
                rows.append(row)
                continue

            with open(f"models/{ticker}_meta.json", "r") as f:
                meta = json.load(f)
            scaler = joblib.load(f"models/{ticker}_scaler.joblib")
            model = PPO.load(f"models/{ticker}", device="cpu")

            df = indicators(download(ticker, "2y"))
            last = df.iloc[-1]
            scaled = scaler.transform(df[FEATURES].iloc[[-1]])[0]
            is_held = ticker in held
            obs = np.append(scaled, 1.0 if is_held else 0.0).astype(np.float32)

            obs_t, _ = model.policy.obs_to_tensor(obs)
            probs = model.policy.get_distribution(obs_t).distribution.probs
            probs = probs.detach().cpu().numpy()[0]
            a = int(np.argmax(probs))
            confidence = float(probs[a])

            pnl = float(held[ticker].unrealized_plpc) if is_held else None

            if is_held:
                if pnl <= -stop:
                    signal = "EXIT"
                    reason = f"stop-loss: down {abs(pnl) * 100:.1f}%"
                elif a != 2:
                    signal = "EXIT"
                    reason = f"model prefers {NAMES[a]}"
                else:
                    signal = "HOLD"
                    reason = "model still prefers LONG"
            else:
                if a == 2:
                    signal = "ENTRY IDEA"
                    reason = "model prefers LONG"
                else:
                    signal = "NOT HELD"
                    reason = f"model prefers {NAMES[a]}"

            order_note = ""
            if signal == "EXIT" and sell_on:
                if not meta.get("validated", False):
                    order_note = "no order (model not validated)"
                else:
                    req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[ticker])
                    open_orders = c.get_orders(filter=req)
                    if len(open_orders) > 0:
                        order_note = "sell order already open"
                    else:
                        c.close_position(ticker)
                        order_note = "SELL order sent, fills at next US open"

            row["signal"] = signal
            row["reason"] = reason
            row["confidence"] = f"{confidence * 100:.0f}%"
            row["pnl"] = f"{pnl * 100:+.1f}%" if pnl is not None else ""
            row["validated"] = "yes" if meta.get("validated", False) else "NO"
            row["order"] = order_note
            row["last_date"] = str(df.index[-1].date())
            rows.append(row)
        except Exception as e:
            row["signal"] = "ERROR"
            row["reason"] = str(e)[:120]
            rows.append(row)

    rows.sort(key=lambda r: ORDER.get(r["signal"], 3))

    os.makedirs("reports", exist_ok=True)
    today = datetime.date.today().isoformat()
    pd.DataFrame(rows).to_csv(f"reports/scan_{today}.csv", index=False)

    n_exit = sum(1 for r in rows if r["signal"] == "EXIT")
    n_hold = sum(1 for r in rows if r["signal"] == "HOLD")
    n_entry = sum(1 for r in rows if r["signal"] == "ENTRY IDEA")
    subject = f"Stock scan {today}: {n_exit} EXIT, {n_hold} HOLD, {n_entry} ENTRY"

    lines = [
        f"Account: {mode} | sell orders: {'ON' if sell_on else 'OFF'}",
        "Signals use yesterday's closing data.",
        "",
    ]
    for r in rows:
        line = (
            f"{r['ticker']} | {r['signal']} | {r['reason']} | conf {r['confidence']} "
            f"| P/L {r['pnl']} | validated: {r['validated']}"
        )
        if r["order"]:
            line += f" | {r['order']}"
        if r["signal"] == "EXIT":
            line += " >> Exit at next US market open (09:30 New York)"
        lines.append(line)
    lines.append("")
    lines.append("Not financial advice. validated: NO means the model did not beat buy-and-hold in its test.")

    alerts.send(subject, "\n".join(lines))


if __name__ == "__main__":
    try:
        run()
    except Exception:
        alerts.send("Stock scan FAILED", traceback.format_exc())
        raise
