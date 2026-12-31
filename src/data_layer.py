import io
import json
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import START, FRED_SERIES, FX_MAP, BIS_POLICY_AREAS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
BIS_URL = "https://stats.bis.org/api/v1/data/WS_CBPOL/D.{area}"
HEADERS = {"User-Agent": "apac-macro-research/1.0"}

def fetch_fred(series_id: str, start: str = START) -> pd.Series:
    r = requests.get(FRED_URL, params={"id": series_id, "cosd": start}, headers=HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    dates = pd.to_datetime(df.iloc[:, 0])
    values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    return pd.Series(values.values, index=dates, name=series_id).dropna()

def fetch_bis_policy(area: str, start: str = START) -> pd.Series:
    r = requests.get(BIS_URL.format(area=area), params={"startPeriod": start, "format": "csv"},
                     headers=HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df[["TIME_PERIOD", "OBS_VALUE"]].dropna()
    s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                  index=pd.to_datetime(df["TIME_PERIOD"]), name=f"pol_{area}")
    return s.dropna().sort_index()

def _cached(name: str, fetch) -> tuple[pd.Series | None, str]:
    path = RAW / f"{name}.csv"
    try:
        s = fetch()
        if s.empty:
            raise ValueError("empty download")
        RAW.mkdir(parents=True, exist_ok=True)
        s.to_csv(path, header=True)
        return s, f"ok, {len(s)} rows to {s.index[-1].date()}"
    except Exception as e:
        if path.exists():
            s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
            return s, f"download failed ({type(e).__name__}), used cache to {s.index[-1].date()}"
        return None, f"failed: {type(e).__name__}: {e}"[:200]


def build_panel(raw: dict[str, pd.Series]) -> pd.DataFrame:
    idx = pd.bdate_range(START, dt.date.today())
    panel = pd.DataFrame(index=idx)
    for ccy, (sid, how) in FX_MAP.items():
        if sid in raw:
            s = raw[sid].reindex(idx)
            panel[f"fx_{ccy}"] = 1.0 / s if how == "invert" else s
    for sid, col in (("DGS2", "us2y"), ("DGS10", "us10y")):
        if sid in raw:
            panel[col] = raw[sid].reindex(idx)
    for area in BIS_POLICY_AREAS:
        key = f"pol_{area}"
        if key in raw:
            panel[key] = raw[key].reindex(idx.union(raw[key].index)).ffill().reindex(idx)
    return panel.dropna(how="all")

WHAT_TO_DO = {
    "fred": "FRED didn't answer. Check your internet connection and run it again later. "
            "If it keeps failing, a free FRED API key is the next fix.",
    "bis": "The BIS data service didn't answer (it was down on 29 Dec 2026). Run it again later; "
           "everything else still runs, only the policy-rate tables will be empty.",
}

def explain_failures(status: dict) -> str:
    bad = {k: v for k, v in status.items() if not v.startswith("ok")}
    if not bad:
        return ""
    fred = [k for k in bad if not k.startswith("pol_")]
    bis = [k for k in bad if k.startswith("pol_")]
    lines = ["Some downloads failed:"]
    if fred:
        lines.append(f"- FRED ({', '.join(fred)}): {WHAT_TO_DO['fred']}")
    if bis:
        lines.append(f"- BIS ({', '.join(bis)}): {WHAT_TO_DO['bis']}")
    return "\n".join(lines)


def update_data() -> tuple[pd.DataFrame, dict]:
    raw, status = {}, {}
    for sid in FRED_SERIES:
        s, status[sid] = _cached(sid, lambda sid=sid: fetch_fred(sid))
        if s is not None:
            raw[sid] = s
    for area in BIS_POLICY_AREAS:
        key = f"pol_{area}"
        s, status[key] = _cached(key, lambda area=area: fetch_bis_policy(area))
        if s is not None:
            raw[key] = s
    if not raw:
        raise RuntimeError("No data could be downloaded or read from cache.\n" + explain_failures(status)
                           + "\n\nDetails:\n" + json.dumps(status, indent=1))
    panel = build_panel(raw)
    panel.to_csv(ROOT / "data" / "panel_daily.csv", index_label="date")
    return panel, status
