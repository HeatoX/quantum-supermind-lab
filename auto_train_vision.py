"""
QUANTUM SUPERMIND AUTO-TRAINER (100% Automático en GitHub Actions cada domingo, $0/mes).
- Descarga 12 meses reales desde data.binance.vision (sin bloqueo geográfico en EE.UU.).
- Entrena Ensemble LightGBM + HistGradientBoosting para Meta-Sizing inteligente (0.65x / 1.00x / 1.25x).
- Juez estricto Champion vs Challenger OOS: SOLO publica supermind_brain.joblib si supera
  al campeón v4.3.9 en Profit Factor y Retorno Neto con el mismo riesgo promedio (1.00x).
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.request
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import ta
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

warnings.filterwarnings("ignore")

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "SUIUSDT", "LINKUSDT",
    "NEARUSDT", "AAVEUSDT", "INJUSDT", "ARBUSDT", "OPUSDT",
]
TAB_COLS = [
    "rsi", "atr_pct", "volume_ratio", "dist_ema21_atr", "body_ratio",
    "side_num", "hour_utc", "btc_15m_ret", "ema_spread_pct",
]


def recent_year_months(n: int = 12) -> list[str]:
    now = datetime.now(timezone.utc)
    y, m = now.year, now.month
    out = []
    for _ in range(n):
        m -= 1
        if m == 0:
            m = 12
            y -= 1
        out.append(f"{y:04d}-{m:02d}")
    return list(reversed(out))


def _dl_one(args: tuple[str, str]):
    sym, ym = args
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/15m/{sym}-15m-{ym}.zip"
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "QuantumSupermindAuto/4.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            zf = zipfile.ZipFile(io.BytesIO(resp.read()))
            df_m = pd.read_csv(zf.open(zf.namelist()[0]), header=None)
            if str(df_m.iloc[0, 0]).isalpha() or "open_time" in str(df_m.iloc[0, 0]):
                df_m = df_m.iloc[1:].reset_index(drop=True)
            df_m.columns = cols[:len(df_m.columns)]
            return sym, df_m[["open_time", "open", "high", "low", "close", "volume"]]
    except Exception:
        return sym, None


def download_dataset(months_back: int = 12) -> dict[str, pd.DataFrame]:
    months = recent_year_months(months_back)
    print(f"Descargando {months_back} meses ({months[0]} -> {months[-1]}) desde data.binance.vision...")
    by_sym: dict[str, list[pd.DataFrame]] = {s: [] for s in SYMBOLS}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for sym, df_m in ex.map(_dl_one, [(s, ym) for s in SYMBOLS for ym in months]):
            if df_m is not None:
                by_sym[sym].append(df_m)
    ds = {}
    for s, frames in by_sym.items():
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        df["open_time"] = df["open_time"].astype(np.int64)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)
        df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        df["ema_20"] = c.ewm(span=20, adjust=False).mean()
        df["ema_50"] = c.ewm(span=50, adjust=False).mean()
        df["ema_200"] = c.ewm(span=200, adjust=False).mean()
        df["rsi"] = ta.momentum.RSIIndicator(c, window=14).rsi().fillna(50.0)
        df["atr"] = ta.volatility.AverageTrueRange(h, l, c, window=14).average_true_range().fillna(0.0)
        df["atr_pct"] = (df["atr"] / c.replace(0, np.nan) * 100.0).fillna(0.0)
        df["volume_ratio"] = (v / v.rolling(20).mean().replace(0, np.nan)).fillna(1.0)
        ds[s] = df
    print(f"Dataset listo: {len(ds)} pares | {sum(len(v) for v in ds.values()):,} velas 15m")
    return ds


def build_samples(ds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    btc_df = ds["BTCUSDT"]
    b4 = btc_df.set_index(pd.to_datetime(btc_df["open_time"], unit="ms")).resample("4h").agg({"close": "last"}).dropna().reset_index()
    ts4 = (b4["open_time"].astype("int64") // 10**6).to_numpy()
    c4 = b4["close"].astype(float)
    e4_9 = c4.ewm(span=9, adjust=False).mean()
    e4_21 = c4.ewm(span=21, adjust=False).mean()
    bt = btc_df["open_time"].to_numpy(np.int64)
    bc = btc_df["close"].to_numpy(float)
    be20 = btc_df["ema_20"].to_numpy(float)
    btc_idx = {int(t): i for i, t in enumerate(bt)}

    rows = []
    for sym, df in ds.items():
        if sym == "BTCUSDT":
            continue
        ot = df["open_time"].to_numpy(np.int64)
        o = df["open"].to_numpy(float); h = df["high"].to_numpy(float); l = df["low"].to_numpy(float); c = df["close"].to_numpy(float)
        e20 = df["ema_20"].to_numpy(float); e50 = df["ema_50"].to_numpy(float); e200 = df["ema_200"].to_numpy(float)
        rsi = df["rsi"].to_numpy(float); atr = df["atr"].to_numpy(float); atrp = df["atr_pct"].to_numpy(float); vr = df["volume_ratio"].to_numpy(float)

        for i in range(210, len(df) - 26):
            bi = btc_idx.get(int(ot[i]))
            if bi is None or bi < 210:
                continue
            hr = int(pd.to_datetime(int(ot[i]), unit="ms").hour)
            if hr >= 18:
                continue
            i4 = max(0, np.searchsorted(ts4, int(ot[i]), side="right") - 1)
            if i4 < 21:
                continue
            b_dir = "BULL" if (c4.iloc[i4] > e4_9.iloc[i4] > e4_21.iloc[i4]) else ("BEAR" if (c4.iloc[i4] < e4_9.iloc[i4] < e4_21.iloc[i4]) else "NEUTRAL")
            if b_dir == "NEUTRAL":
                continue
            if atr[i] <= 0 or atrp[i] < 0.34 or atrp[i] > 1.00 or vr[i] < 0.82:
                continue
            rng = max(h[i] - l[i], 1e-12)
            body = abs(c[i] - o[i]) / rng
            if body < 0.28:
                continue
            d = (c[i] - e20[i]) / atr[i]
            b15 = (bc[bi] - bc[bi - 1]) / max(bc[bi - 1], 1e-9) * 100.0
            sd = None
            if b_dir == "BULL" and c[i] > e20[i] > e50[i] > e200[i] and c[i] > o[i] and -0.12 <= d <= 0.72 and 46 <= rsi[i] <= 65 and (h[i] - c[i]) / rng <= 0.45:
                if not (bc[bi] < be20[bi] and b15 <= -0.35):
                    sd = "LONG"
            elif b_dir == "BEAR" and c[i] < e20[i] < e50[i] < e200[i] and c[i] < o[i] and -0.72 <= d <= 0.12 and 35 <= rsi[i] <= 54 and (c[i] - l[i]) / rng <= 0.45:
                if not (bc[bi] > be20[bi] and b15 >= 0.35):
                    sd = "SHORT"
            if sd is None:
                continue

            ep = c[i] * (1.0002 if sd == "LONG" else 0.9998)
            sl = -1.0; mfe = 0.0; xm = 0.0; mk = False
            for k in range(1, 25):
                hi, lo, cl, op = h[i + k], l[i + k], c[i + k], o[i + k]
                fav = (hi - ep) / ep * 100 if sd == "LONG" else (ep - lo) / ep * 100
                adv = (lo - ep) / ep * 100 if sd == "LONG" else (ep - hi) / ep * 100
                cur = (cl - ep) / ep * 100 if sd == "LONG" else (ep - cl) / ep * 100
                mfe = max(mfe, fav)
                if adv <= sl: xm = sl - 0.02; break
                if fav >= 2.0: xm = 2.0; mk = True; break
                if mfe >= 1.80 and (mfe - cur) >= 0.50: xm = mfe - 0.52; break
                if mfe >= 1.75 and sl < 1.15: sl = 1.15
                if mfe >= 1.05 and cur >= 0.55 and sl < 0.45:
                    rr = max(hi - lo, 1e-12); opp = (cl < op) if sd == "LONG" else (cl > op)
                    if opp and abs(cl - op) / rr >= 0.45: sl = 0.45
                if k == 24: xm = cur - 0.02
            net_r = xm - (0.029 + (0.02 if mk else 0.05))
            sign = 1.0 if sd == "LONG" else -1.0
            rows.append({
                "open_time": int(ot[i]), "net_r": net_r, "y": 1 if net_r > 0 else 0,
                "rsi": rsi[i], "atr_pct": atrp[i], "volume_ratio": vr[i], "dist_ema21_atr": abs(d),
                "body_ratio": body, "side_num": sign, "hour_utc": float(hr),
                "btc_15m_ret": b15 * sign, "ema_spread_pct": abs(e20[i] - e50[i]) / max(c[i], 1e-9) * 100.0,
            })
    return pd.DataFrame(rows).sort_values("open_time").reset_index(drop=True)


def run_auto(out_dir: str = "out", months: int = 12) -> dict:
    ds = download_dataset(months)
    df = build_samples(ds)
    n = len(df); i_tr, i_va = int(n * 0.65), int(n * 0.80)
    X_tr, y_tr = df[TAB_COLS].iloc[:i_tr], df["y"].iloc[:i_tr].to_numpy(int)
    X_va = df[TAB_COLS].iloc[i_tr:i_va]
    X_oos = df[TAB_COLS].iloc[i_va:]
    r_oos = df["net_r"].iloc[i_va:].to_numpy(float)

    ests = [("hgb", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.04, max_iter=200, min_samples_leaf=25, random_state=42))]
    if HAS_LGB:
        ests.append(("lgb", lgb.LGBMClassifier(n_estimators=260, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)))
    clf = VotingClassifier(estimators=ests, voting="soft")
    clf.fit(X_tr, y_tr)

    p_va = clf.predict_proba(X_va)[:, 1]
    p_oos = clf.predict_proba(X_oos)[:, 1]
    q30, q70 = float(np.quantile(p_va, 0.30)), float(np.quantile(p_va, 0.70))
    mult = np.where(p_oos >= q70, 1.18, np.where(p_oos <= q30, 0.70, 1.00))
    mult_norm = mult / float(mult.mean())

    def _m(arr):
        gp = arr[arr > 0].sum(); gl = abs(arr[arr <= 0].sum())
        return {"n": int(len(arr)), "wr": round(float((arr > 0).mean() * 100), 1), "pf": round(float(gp / gl) if gl > 0 else 9.9, 3), "sum_r": round(float(arr.sum()), 2)}

    champ = _m(r_oos)
    chall = _m(r_oos * mult_norm)
    promoted = (chall["pf"] >= champ["pf"] + 0.02) and (chall["sum_r"] > champ["sum_r"])

    res = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "months": months,
        "total_samples": n,
        "champion_oos": champ,
        "challenger_oos": chall,
        "q30": round(q30, 4),
        "q70": round(q70, 4),
        "promoted": promoted,
    }
    print(json.dumps(res, indent=2))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(os.path.join(out_dir, "supermind_policy.json")).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if promoted:
        bundle = {
            "version": f"supermind-auto-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
            "mode": "sizing",
            "model": clf,
            "feature_names": TAB_COLS,
            "q30": q30,
            "q70": q70,
            "low_mult": 0.70,
            "high_mult": 1.18,
            "oos_pf": chall["pf"],
            "trained_at": res["trained_at"],
        }
        joblib.dump(bundle, os.path.join(out_dir, "supermind_brain.joblib"), compress=3)
        print(f"🏆 PROMOVIDO -> {out_dir}/supermind_brain.joblib (OOS PF {champ['pf']} -> {chall['pf']})")
    else:
        print(f"🛡️ CHAMPION CONSERVADO (OOS PF {champ['pf']} vs Challenger {chall['pf']})")
    return res


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out"
    months = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    run_auto(out_dir=out, months=months)
