#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minsky Fragility Index (MFI)
============================
5개 영역(신용 팽창 / 레버리지 / 자산가격 과열 / 금융 유동성 취약성 / 투기적 금융 확대)을
0~100 점수로 만든 뒤 가중 합산하고, S&P 500 / 나스닥100과 함께 그립니다.

설치:   pip install pandas numpy matplotlib yfinance
실행:   python minsky_fragility_index.py
옵션:   python minsky_fragility_index.py --margin-csv finra_margin.csv --start 1986-01 --refresh

설계 원칙
- 각 지표는 "그 시점까지의 과거 전체" 대비 백분위(expanding percentile)로 점수화합니다.
  미래 데이터를 쓰지 않으므로 look-ahead bias가 없습니다.
- 분기 데이터(Z.1, GDP 등)는 발표 지연(기본 3개월)을 반영해 shift 합니다.
- 일부 데이터가 없으면 해당 지표를 빼고 가중치를 재정규화한 뒤 경고를 출력합니다.
- 이 지수는 연구용 프레임워크입니다. 임계값(40/60/80)은 임의 기준이며 투자 판단 도구가 아닙니다.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 설정
# ----------------------------------------------------------------------------
WEIGHTS = {            # 사용자가 정한 가중치
    "credit": 0.25,        # ① 신용 팽창
    "leverage": 0.20,      # ② 레버리지
    "valuation": 0.20,     # ③ 자산가격 과열
    "liquidity": 0.20,     # ④ 금융 유동성 취약성
    "speculative": 0.15,   # ⑤ 투기적 금융 확대
}

# 후보 FRED 시리즈 ID (앞에서부터 시도, 처음 성공한 것 사용). ID가 바뀌었으면 여기만 고치세요.
FRED_IDS = {
    "gdp":       ["GDP"],
    "corp_debt": ["BCNSDODNS", "NCBDBIQ027S"],   # 비금융 기업 부채(Z.1)
    "hh_debt":   ["CMDEBT", "HHMSDODNS"],        # 가계·비영리 부채(Z.1)
    "fin_debt":  ["DODFS", "TBSDODNS"],          # 금융부문 부채(Z.1) - 없으면 자동 제외
    "hy_oas":    ["BAMLH0A0HYM2"],               # ICE BofA 하이일드 OAS (1996-12~)
    "baa10":     ["BAA10Y"],                     # Moody's Baa - 10Y (1986~, HY 과거 연장용)
    "ted":       ["TEDRATE"],                    # TED 스프레드 (1986~2022-01, 단기자금 스트레스)
    "baa_yield": ["BAA"],                        # Moody's Baa 수익률
    "profits":   ["CP", "CPATAX"],               # 기업 세후이익(연율, 10억 달러)
}
PUB_LAG_MONTHS = {"gdp": 1, "corp_debt": 3, "hh_debt": 3, "fin_debt": 3, "profits": 2}

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"
SHILLER_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
# Shiller 본인 파일(매월 갱신). 위 GitHub 미러는 2023-09 이후 CAPE가 비어 있어 이 파일을 우선 사용한다.
SHILLER_XLS_URLS = [
    "http://www.econ.yale.edu/~shiller/data/ie_data.xls",
    "https://www.econ.yale.edu/~shiller/data/ie_data.xls",
]
CACHE = Path(".mfi_cache")

CRISES = [  # (시작, 끝, 이름) - 음영 표시용, 지수 계산에는 쓰이지 않음
    ("2000-03", "2002-10", "Dotcom"),
    ("2007-10", "2009-03", "GFC"),
    ("2020-02", "2020-03", "COVID"),
    ("2022-01", "2022-10", "Tightening"),
]

LABELS = {
    "ko": {
        "mfi": "Minsky Fragility Index (0~100)", "spx": "S&P 500 (로그, 시작=100)",
        "ndx": "나스닥100 (로그, 시작=100)", "comp": "영역별 기여도 (가중치 × 점수)",
        "credit": "① 신용 팽창", "leverage": "② 레버리지", "valuation": "③ 자산가격 과열",
        "liquidity": "④ 유동성 취약성", "speculative": "⑤ 투기적 금융",
        "title": "Minsky Fragility Index vs S&P 500 / 나스닥100",
        "high": "고위험 80", "elev": "경계 60", "mod": "보통 40",
    },
    "en": {
        "mfi": "Minsky Fragility Index (0-100)", "spx": "S&P 500 (log, start=100)",
        "ndx": "Nasdaq-100 (log, start=100)", "comp": "Contribution (weight x score)",
        "credit": "1 Credit expansion", "leverage": "2 Leverage", "valuation": "3 Valuation froth",
        "liquidity": "4 Liquidity fragility", "speculative": "5 Speculative finance",
        "title": "Minsky Fragility Index vs S&P 500 / Nasdaq-100",
        "high": "High 80", "elev": "Elevated 60", "mod": "Moderate 40",
    },
}


# ----------------------------------------------------------------------------
# 데이터 수집
# ----------------------------------------------------------------------------
def _http_get(url: str, tries: int = 2, timeout: int = 15) -> bytes:
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (MFI script)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    mask = lambda t: re.sub(r"api_key=[^&\s)]+", "api_key=***", str(t))  # noqa: E731
    raise RuntimeError(f"download failed: {mask(url)} ({mask(last)})")


def _cached(name: str, url: str, refresh: bool = False, max_age_days: float = 1.0) -> bytes:
    CACHE.mkdir(exist_ok=True)
    p = CACHE / name
    fresh = p.exists() and (time.time() - p.stat().st_mtime) < max_age_days * 86400
    if fresh and not refresh:
        return p.read_bytes()
    try:
        data = _http_get(url)
        p.write_bytes(data)
        return data
    except Exception:
        if p.exists():  # 네트워크 실패 시 오래된 캐시라도 사용
            warnings.warn(f"{name}: 다운로드 실패, 오래된 캐시를 사용합니다.")
            return p.read_bytes()
        raise


_FRED_FAILS = 0
CAPE_EST_FROM = None   # 공식 CAPE가 끝난 달(이후는 추정)
CAPE_SOURCE = "GitHub mirror"  # CAPE 출처(로그/차트 표기용)
MARGIN_USED = False    # FINRA 마진 부채 사용 여부
SPREAD_SRC = None      # ④ 영역 스프레드 출처


def _fred_api_series(sid: str, key: str, refresh: bool) -> pd.Series:
    url = ("https://api.stlouisfed.org/fred/series/observations"
           f"?series_id={sid}&api_key={key}&file_type=json")
    raw = _cached(f"fredapi_{sid}.json", url, refresh)
    obs = json.loads(raw)["observations"]
    s = pd.Series({pd.Timestamp(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs})
    return s.dropna().rename(sid)


def fetch_fred(key: str, refresh: bool = False) -> pd.Series | None:
    """FRED 데이터. 환경변수 FRED_API_KEY가 있으면 공식 API, 없으면 CSV. 후보 ID를 차례로 시도."""
    global _FRED_FAILS
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    for sid in FRED_IDS[key]:
        if _FRED_FAILS >= 4:  # 연속 실패가 많으면 FRED 접속 불가로 보고 빠르게 포기
            break
        try:
            if api_key:
                s = _fred_api_series(sid, api_key, refresh)
            else:
                raw = _cached(f"fred_{sid}.csv", FRED_CSV.format(id=sid), refresh)
                df = pd.read_csv(io.BytesIO(raw))
                idx = pd.to_datetime(df.iloc[:, 0])
                s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
                s.index = idx
                s = s.dropna().rename(sid)
            if len(s) > 12:
                _FRED_FAILS = 0
                return s
        except Exception as e:  # noqa: BLE001
            _FRED_FAILS += 1
            warnings.warn(f"FRED {sid} 실패: {e}")
    warnings.warn(f"[{key}] 모든 후보 시리즈 실패 -> 해당 지표 제외")
    return None


def _read_excel_sheets(raw: bytes) -> dict:
    """엑셀(.xls/.xlsx) 전체 시트를 헤더 없이 읽는다. .xls용 xlrd가 없으면 한 번 설치를 시도한다."""
    for attempt in range(2):
        try:
            return pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None)
        except ImportError:
            if attempt:
                raise
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "xlrd"], check=True)
    raise RuntimeError("엑셀 읽기 실패")


def _col_values(sh: pd.DataFrame, rows: list, c: int) -> pd.Series:
    vals = pd.to_numeric(sh.iloc[[r for r, _ in rows], c], errors="coerce").to_numpy()
    return pd.Series(vals, index=[d for _, d in rows]).groupby(level=0).last().sort_index()


def _best_column(sh, rows, ref: pd.Series, tol: float, skip: set):
    """엑셀의 각 열을 기존 미러의 같은 지표와 비교해, 가장 비슷한 열을 고른다(열 위치/머리글에 의존하지 않음)."""
    best = (None, np.inf)
    for c in range(1, min(sh.shape[1], 40)):
        if c in skip:
            continue
        v = _col_values(sh, rows, c)
        both = pd.concat([v, ref], axis=1, keys=["new", "old"]).dropna().loc["2000":"2023-06"]
        both = both[(both["old"] != 0)]
        if len(both) < 60:
            continue
        rel = float((both["new"] / both["old"] - 1).abs().median())
        if rel < best[1]:
            best = (c, rel)
    return best if best[1] < tol else (None, best[1])


def _parse_shiller_xls(raw: bytes, ref: pd.DataFrame | None):
    """Shiller ie_data 엑셀 -> (월별 price/earnings/cape, 진단 문자열). 못 읽으면 (None, 진단)."""
    sheets = _read_excel_sheets(raw)
    diag = []
    for name, sh in sheets.items():
        rows = []
        for r in range(len(sh)):
            d = pd.to_numeric(sh.iat[r, 0], errors="coerce")
            if pd.isna(d):
                continue
            year = int(d + 1e-6)
            month = int(round((d - year) * 100))   # 2026.1 -> 10월, 2026.01 -> 1월
            if 1871 <= year <= 2100 and 1 <= month <= 12:
                rows.append((r, pd.Timestamp(year, month, 1)))
        diag.append(f"sheet '{name}': shape={sh.shape}, date rows={len(rows)}")
        if len(rows) < 1500:
            continue
        if ref is None:
            diag.append("기준(미러) 데이터가 없어 열을 검증할 수 없음")
            return None, "; ".join(diag)
        cols, rels = {}, {}
        used = set()
        for key, tol in (("cape", 0.03), ("price", 0.02), ("earnings", 0.03)):
            c, rel = _best_column(sh, rows, ref[key], tol, used)
            rels[key] = round(rel, 4) if np.isfinite(rel) else None
            if c is not None:
                cols[key] = c
                used.add(c)
        diag.append(f"matched columns={cols}, median diff vs mirror={rels}")
        if "cape" not in cols or "price" not in cols:
            return None, "; ".join(diag)
        df = pd.DataFrame({k: _col_values(sh, rows, c) for k, c in cols.items()})
        for k in ("price", "earnings", "cape"):
            if k not in df:
                df[k] = np.nan
        df["cape"] = df["cape"].where((df["cape"] > 3) & (df["cape"] < 80))
        df["price"] = df["price"].where(df["price"] > 0)
        df["earnings"] = df["earnings"].where(df["earnings"] > 0)
        lv = df["cape"].last_valid_index()
        diag.append(f"rows={len(df)}, cape valid={int(df['cape'].notna().sum())}, "
                    f"last cape month={lv:%Y-%m}" if lv is not None else f"rows={len(df)}, cape valid=0")
        return (df[["price", "earnings", "cape"]], "; ".join(diag)) if lv is not None else (None, "; ".join(diag))
    return None, "; ".join(diag) or "시트를 찾지 못함"


def fetch_shiller_official(refresh: bool = False, ref: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Shiller 본인 엑셀. 기존 미러와 값이 맞는 열을 찾았을 때만 사용하고, 진단 내용을 로그로 남긴다."""
    for url in SHILLER_XLS_URLS:
        try:
            raw = _cached("shiller_ie_data.xls", url, refresh, max_age_days=7)
            df, diag = _parse_shiller_xls(raw, ref)
            print(f"Shiller 엑셀 진단 ({url}, {len(raw) / 1024:.0f} KB): {diag}")
            if df is not None:
                return df
        except Exception as e:  # noqa: BLE001
            print(f"Shiller 엑셀 다운로드/해석 실패({url}): {e}")
    return None


def fetch_shiller(refresh: bool = False) -> pd.DataFrame:
    """Shiller 데이터: GitHub 미러를 기본으로 쓰고, 미러에 빈 곳이 있으면 검증된 Shiller 엑셀로 채운다."""
    global CAPE_SOURCE
    raw = _cached("shiller_sp500.csv", SHILLER_CSV, refresh, max_age_days=7)
    df = pd.read_csv(io.BytesIO(raw), parse_dates=["Date"]).set_index("Date")
    df.index = df.index.to_period("M").to_timestamp()
    df = df.rename(columns={"SP500": "price", "Earnings": "earnings", "PE10": "cape"})
    for c in ("earnings", "cape"):  # 미발표 구간은 0으로 채워져 있음 -> NaN 처리
        df.loc[df[c] <= 0, c] = np.nan
    df = df[["price", "earnings", "cape"]]
    mirror_last = df["cape"].last_valid_index()
    official = fetch_shiller_official(refresh, ref=df)
    CAPE_SOURCE = f"GitHub mirror (through {mirror_last:%Y-%m})" if mirror_last is not None else "none"
    if official is not None:
        filled = df.combine_first(official[["price", "earnings", "cape"]])   # 미러 값 우선, 빈 곳만 엑셀로 채움
        added = int(filled["cape"].notna().sum() - df["cape"].notna().sum())
        added_e = int(filled["earnings"].notna().sum() - df["earnings"].notna().sum())
        if added > 0 or added_e > 0:
            df = filled
            CAPE_SOURCE = f"Shiller ie_data.xls gap-fill (through {df['cape'].last_valid_index():%Y-%m})"
    print("CAPE 출처:", CAPE_SOURCE)
    return df


def fetch_prices(start: str = "1985-01-01") -> pd.DataFrame | None:
    """S&P 500(^GSPC), 나스닥100(^NDX) 월말 종가. yfinance 필요. 티커별로 따로, 재시도하며 받는다."""
    try:
        import yfinance as yf
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"yfinance 불러오기 실패: {e}")
        return None
    try:
        yf.set_tz_cache_location("/tmp/yf_cache_mfi")  # 캐시 DB 잠금(database is locked) 방지
    except Exception:  # noqa: BLE001
        pass
    frames = {}
    for ticker, name in (("^GSPC", "spx"), ("^NDX", "ndx")):
        for attempt in range(3):
            try:
                d = yf.download(ticker, start=start, interval="1d", auto_adjust=False,
                                progress=False, threads=False)["Close"]
                if isinstance(d, pd.DataFrame):
                    d = d.iloc[:, 0]
                d = d.dropna()
                if len(d) > 100:
                    frames[name] = d
                    break
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"{ticker} 다운로드 실패({attempt + 1}/3): {e}")
            time.sleep(3 * (attempt + 1))
    if not frames:
        warnings.warn("yfinance 실패 -> S&P는 Shiller 월평균으로 대체, 나스닥100은 표시 불가")
        return None
    df = pd.DataFrame(frames)
    return df.resample("MS").last().dropna(how="all")


def fetch_margin(path: str | None) -> pd.Series | None:
    """FINRA Margin Statistics(선택). CSV: 첫 열=날짜, 둘째 열=Debit balances in margin accounts ($ millions)."""
    if not path:
        return None
    df = pd.read_csv(path)
    s = pd.to_numeric(df.iloc[:, 1].astype(str).str.replace(",", ""), errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna().resample("MS").last().rename("margin")


# ----------------------------------------------------------------------------
# 유틸
# ----------------------------------------------------------------------------
def to_monthly(s: pd.Series, lag: int = 0, ffill_limit: int = 6, end=None) -> pd.Series:
    m = s.resample("MS").last()
    if end is not None:  # 마지막 관측 이후 달까지 인덱스를 늘려야 ffill/shift가 최신 달에 닿음
        m = m.reindex(pd.date_range(m.index[0], max(m.index[-1], pd.Timestamp(end)), freq="MS"))
    return m.ffill(limit=ffill_limit).shift(lag)


def expanding_pct(s: pd.Series, min_periods: int = 120) -> pd.Series:
    """각 시점에서 '그때까지의 과거' 대비 백분위(0~100). 미래 정보 미사용."""
    v = s.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if np.isnan(v[i]):
            continue
        h = v[: i + 1]
        h = h[~np.isnan(h)]
        if len(h) >= min_periods:
            out[i] = (h <= v[i]).mean() * 100.0
    return pd.Series(out, index=s.index)


def mean_rank(parts: dict[str, pd.Series], weights: dict[str, float] | None = None) -> pd.Series:
    df = pd.DataFrame(parts)
    if df.empty:
        return pd.Series(dtype=float)
    w = pd.Series({c: (weights or {}).get(c, 1.0) for c in df.columns})
    num = (df * w).sum(axis=1, min_count=1)
    den = (df.notna() * w).sum(axis=1)
    return (num / den).where(den > 0)


def _fix_scale(ratio: pd.Series) -> pd.Series:
    """Z.1(백만 달러)과 GDP(10억 달러) 단위 혼동 방지: %GDP는 보통 30~400 범위."""
    med = ratio.median()
    if med > 1000:
        return ratio / 1000.0
    if med < 0.5:
        return ratio * 1000.0
    return ratio


# ----------------------------------------------------------------------------
# 5개 영역
# ----------------------------------------------------------------------------
def comp_credit(m: dict, idx) -> pd.Series:
    """① 신용 팽창: 민간부채/GDP 수준, 5년 변화폭(pp), 신용 증가율(YoY)."""
    if any(k not in m for k in ("corp_debt", "hh_debt", "gdp")):
        return pd.Series(np.nan, index=idx)
    debt = m["corp_debt"] + m["hh_debt"]
    ratio = _fix_scale(debt / 1000.0 / m["gdp"] * 100.0)
    growth = debt.pct_change(12) * 100.0
    return mean_rank({
        "level": expanding_pct(ratio),
        "chg5y": expanding_pct(ratio.diff(60)),
        "growth": expanding_pct(growth),
    })


def comp_leverage(m: dict, margin: pd.Series | None, idx) -> pd.Series:
    """② 레버리지: 기업부채/GDP, 금융부문부채/GDP(있으면), Margin Debt/GDP(있으면)."""
    parts = {}
    if "corp_debt" in m and "gdp" in m:
        parts["corp"] = expanding_pct(_fix_scale(m["corp_debt"] / 1000.0 / m["gdp"] * 100.0))
    if "fin_debt" in m and "gdp" in m:
        parts["fin"] = expanding_pct(_fix_scale(m["fin_debt"] / 1000.0 / m["gdp"] * 100.0))
    global MARGIN_USED
    MARGIN_USED = margin is not None
    if margin is not None and "gdp" in m:
        parts["margin"] = expanding_pct(margin.reindex(idx).ffill(limit=2) / 1000.0 / m["gdp"] * 100.0)
    return mean_rank(parts) if parts else pd.Series(np.nan, index=idx)


def comp_valuation(sh: pd.DataFrame, prices: pd.DataFrame | None, idx,
                   extend_cape: bool = True) -> pd.Series:
    """③ 자산가격 과열: CAPE, 5년 주가-이익 괴리, 나스닥/S&P 상대강도 이탈(나스닥 밸류에이션 대용)."""
    cape = sh["cape"].reindex(idx)
    if extend_cape and prices is not None and "spx" in prices:
        last = cape.last_valid_index()
        if last is not None and last < idx[-1]:
            # 공식 CAPE가 없는 구간: 마지막 CAPE를 주가 변화율로만 외삽(이익 성장 무시 -> 다소 높게 나옴)
            spx = prices["spx"].reindex(idx).ffill()
            est = cape.loc[last] * spx / spx.loc[last]
            cape = cape.fillna(est.where(est.index > last))
            global CAPE_EST_FROM
            CAPE_EST_FROM = last
            warnings.warn(f"CAPE 공식값이 {last:%Y-%m}까지만 있어 이후는 주가 비례 외삽(근사)입니다. "
                          "정확하게 하려면 Shiller ie_data.xls 값으로 교체하세요.")
    parts = {"cape": expanding_pct(cape)}
    price, earn = sh["price"].reindex(idx), sh["earnings"].reindex(idx)
    # 이익 급락(침체) 직후 괴리가 인위적으로 튀는 것을 막기 위해 5년 평균 이익의 증가율과 비교
    e60 = earn.rolling(60, min_periods=36).mean()
    gap = np.log(price / price.shift(60)) - np.log(e60 / e60.shift(60))
    parts["gap"] = expanding_pct(gap)
    if prices is not None and {"spx", "ndx"} <= set(prices.columns):
        ratio = (prices["ndx"] / prices["spx"]).reindex(idx)
        dev = np.log(ratio) - np.log(ratio).rolling(120, min_periods=60).mean()
        parts["ndx_rel"] = expanding_pct(dev)
    return mean_rank(parts)


def comp_liquidity(m: dict, spread_mode: str, idx) -> pd.Series:
    """④ 금융 유동성 취약성: HY 스프레드(+과거 연장), TED(단기자금 스트레스).

    spread_mode='complacency'(기본): 스프레드가 '좁을수록' 취약(위험 과소평가 = 선행 성격)
    spread_mode='stress'          : 스프레드가 '넓을수록' 위험(위기 동행 성격)
    """
    parts, w = {}, {}
    # 신용 스프레드: 전 기간이 같은 방식인 Moody's Baa-10Y를 사용(1986~). ICE HY OAS는
    # FRED가 최근 약 3년만 제공해 과거와 이어 붙이면 값이 어긋나므로 쓰지 않음(Baa-10Y가 없을 때만 대체).
    global SPREAD_SRC
    hy = m.get("baa10")
    SPREAD_SRC = "Moody's Baa-10Y"
    if hy is None and m.get("hy_oas") is not None:
        hy = m.get("hy_oas")
        SPREAD_SRC = "ICE HY OAS (short history)"
    elif hy is None:
        SPREAD_SRC = None
    if hy is not None:
        r = expanding_pct(hy.reindex(idx), min_periods=60)
        parts["hy"] = (100.0 - r) if spread_mode == "complacency" else r
        w["hy"] = 0.7
    if m.get("ted") is not None:
        parts["ted"] = expanding_pct(m["ted"].reindex(idx), min_periods=60)
        w["ted"] = 0.3
    return mean_rank(parts, w) if parts else pd.Series(np.nan, index=idx)


def comp_speculative(m: dict, idx) -> pd.Series:
    """⑤ 투기적 금융: 기업부채/세후이익, (부채×Baa 금리)/세후이익 = 이자부담(이자보상능력의 역수)."""
    if any(k not in m for k in ("corp_debt", "profits")):
        return pd.Series(np.nan, index=idx)
    debt_b = m["corp_debt"] / 1000.0                 # 10억 달러
    prof = m["profits"].where(m["profits"] > 0)
    parts = {"debt_cf": expanding_pct(_fix_scale(debt_b / prof * 100.0))}
    if "baa_yield" in m:
        burden = debt_b * m["baa_yield"] / 100.0 / prof * 100.0
        parts["int_burden"] = expanding_pct(burden)
    return mean_rank(parts)


# ----------------------------------------------------------------------------
# 합성 / 분석
# ----------------------------------------------------------------------------
def build_index(start: str, end: str, margin_csv: str | None, refresh: bool,
                spread_mode: str, extend_cape: bool = True):
    idx = pd.date_range("1950-01-01", pd.Timestamp(end), freq="MS")

    m = {}
    for key in FRED_IDS:
        s = fetch_fred(key, refresh)
        if s is not None:
            m[key] = to_monthly(s, PUB_LAG_MONTHS.get(key, 0), end=idx[-1]).reindex(idx)
    sh = fetch_shiller(refresh)
    prices = fetch_prices()
    has_ndx = prices is not None and "ndx" in prices.columns and prices["ndx"].dropna().shape[0] >= 120
    if not has_ndx and not os.environ.get("ALLOW_NO_NDX"):
        # 나스닥100이 없으면 ③ 자산가격 과열의 계산 항목이 달라져 점수가 몇 포인트 바뀐다.
        # 자동 실행에서는 정의가 다른 숫자를 게시하지 않도록 중단(기존 결과물 유지).
        sys.exit("오류: 나스닥100 데이터를 받지 못했습니다. 점수 정의가 달라지므로 이번 실행은 게시하지 않습니다. "
                 "(로컬에서 그래도 실행하려면 환경변수 ALLOW_NO_NDX=1)")
    if prices is None:
        prices = pd.DataFrame({"spx": sh["price"]})
    margin = fetch_margin(margin_csv)

    comps = pd.DataFrame({
        "credit": comp_credit(m, idx),
        "leverage": comp_leverage(m, margin, idx),
        "valuation": comp_valuation(sh, prices, idx, extend_cape),
        "liquidity": comp_liquidity(m, spread_mode, idx),
        "speculative": comp_speculative(m, idx),
    })
    w = pd.Series(WEIGHTS)
    num = (comps * w).sum(axis=1, min_count=1)
    den = (comps.notna() * w).sum(axis=1)
    mfi = (num / den).where(den >= 0.5)  # 가중치 50% 이상이 살아 있을 때만 산출

    out = comps.copy()
    out["MFI"] = mfi
    px = prices["spx"].dropna() if "spx" in prices else pd.Series(dtype=float)
    if len(px):   # 아직 거래 데이터가 없는 새 달(예: 서버의 UTC 날짜만 넘어간 경우)은 결과에서 뺀다
        out = out.loc[: px.index.max()]
    out = out.loc[pd.Timestamp(start):]
    cov = comps.loc[pd.Timestamp(start):].notna().mean().round(2).to_dict()
    print("영역별 데이터 커버리지:", cov)
    missing = [k for k, v in cov.items() if v < 0.5]
    if missing:
        print("주의: 커버리지 부족 영역 ->", missing, "(가중치 재정규화됨)")
    return out, prices, sh


def forward_drawdown(price: pd.Series, horizon: int = 24) -> pd.Series:
    """t 시점 이후 horizon개월 내 최대 낙폭."""
    v = price.to_numpy(dtype=float)
    res = np.full(len(v), np.nan)
    for i in range(len(v) - 1):
        j = min(len(v), i + horizon + 1)
        w = v[i + 1: j]
        if len(w) == horizon and not np.isnan(v[i]):
            res[i] = np.nanmin(w / v[i] - 1.0)
    return pd.Series(res, index=price.index)


def regime_table(mfi: pd.Series, price: pd.Series, name: str, horizon: int = 24) -> pd.DataFrame:
    fd = forward_drawdown(price.reindex(mfi.index), horizon)
    df = pd.DataFrame({"mfi": mfi, "fdd": fd}).dropna()
    bins = [0, 40, 60, 80, 100.01]
    labels = ["<40", "40-60", "60-80", ">=80"]
    df["bucket"] = pd.cut(df["mfi"], bins=bins, labels=labels, right=False)
    g = df.groupby("bucket", observed=True)["fdd"]
    tbl = pd.DataFrame({
        "months": g.size(),
        f"median_fwd{horizon}m_maxDD_{name}": g.median().round(3),
        "share_DD_below_-20pct": g.apply(lambda x: (x < -0.20).mean()).round(2),
    })
    return tbl


# ----------------------------------------------------------------------------
# 그래프
# ----------------------------------------------------------------------------
def setup_font() -> str:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    names = {f.name for f in fm.fontManager.ttflist}
    for n in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
              "Noto Sans KR", "UnDotum"]:
        if n in names:
            plt.rcParams["font.family"] = n
            plt.rcParams["axes.unicode_minus"] = False
            return "ko"
    return "en"


def plot(out: pd.DataFrame, prices: pd.DataFrame, sh: pd.DataFrame, path: str, lang: str):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    L = LABELS[lang]
    mfi = out["MFI"].dropna()
    t0 = mfi.index[0]

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2], "hspace": 0.08})
    for a, b, _ in CRISES:
        for x in (ax, ax2):
            x.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#999999", alpha=0.15, lw=0)

    # 주가(우측 축, 로그, 시작=100)
    axr = ax.twinx()
    spx = (prices["spx"] if "spx" in prices else sh["price"]).dropna()
    spx = spx.loc[spx.index >= t0]
    axr.plot(spx.index, spx / spx.iloc[0] * 100, color="#2b6cb0", lw=1.3, label=L["spx"])
    if "ndx" in prices:
        ndx = prices["ndx"].dropna()
        ndx = ndx.loc[ndx.index >= t0]
        if len(ndx) > 0:  # 나스닥 데이터가 없으면 선만 생략(차트 전체가 실패하지 않게)
            axr.plot(ndx.index, ndx / ndx.iloc[0] * 100, color="#dd6b20", lw=1.3, label=L["ndx"])
    axr.set_yscale("log")
    axr.set_ylabel("Price index (log)")

    # MFI(좌측 축)
    ax.plot(mfi.index, mfi, color="#c53030", lw=2.2, label=L["mfi"], zorder=5)
    ax.fill_between(mfi.index, 0, mfi, color="#c53030", alpha=0.08)
    for y, k in ((80, "high"), (60, "elev"), (40, "mod")):
        ax.axhline(y, color="#c53030", lw=0.7, ls="--", alpha=0.6)
        ax.text(mfi.index[0], y + 0.8, L[k], fontsize=8, color="#c53030", va="bottom")
    ax.set_ylim(0, 100)
    ax.set_ylabel("MFI")
    last_dt = mfi.index[-1]
    ax.set_title(f"{L['title']}  |  as of {last_dt:%b %Y}: MFI {mfi.iloc[-1]:.0f}", fontsize=14)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.9, fontsize=9)
    ax.set_zorder(axr.get_zorder() + 1)
    ax.patch.set_visible(False)

    # 영역별 기여도(누적)
    cols = ["credit", "leverage", "valuation", "liquidity", "speculative"]
    w = pd.Series(WEIGHTS)
    den = (out[cols].notna() * w).sum(axis=1)
    contrib = (out[cols] * w).div(den, axis=0).loc[mfi.index]
    ax2.stackplot(contrib.index, [contrib[c].fillna(0) for c in cols],
                  labels=[L[c] for c in cols], alpha=0.85)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel(L["comp"])
    ax2.legend(loc="upper left", ncol=5, frameon=False, fontsize=8)
    ax2.xaxis.set_major_locator(mdates.YearLocator(4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    zone_cols = ["credit", "leverage", "valuation", "liquidity", "speculative"]
    missing = [L[c] for c in zone_cols if pd.isna(out.loc[last_dt, c])]
    notes = []
    if CAPE_EST_FROM is not None and (last_dt.year - CAPE_EST_FROM.year) * 12 + (last_dt.month - CAPE_EST_FROM.month) > 2:
        notes.append(f"CAPE after {CAPE_EST_FROM:%b %Y} is a price-scaled estimate")
    if CAPE_SOURCE.startswith("Shiller"):
        notes.append(f"CAPE from {CAPE_SOURCE.replace('Shiller ie_data.xls', 'Shiller data').replace('through', 'through')}")
    if SPREAD_SRC:
        notes.append(f"zone 4 credit spread = {SPREAD_SRC}")
    if not MARGIN_USED:
        notes.append("FINRA margin debt not included")
    if missing:
        notes.append("zones with no data: " + ", ".join(missing) + " (weights re-normalized)")
    fig.text(0.01, 0.028, "Data notes: " + ("; ".join(notes) if notes else "none") + ".",
             fontsize=8, color="#444")
    fig.text(0.01, 0.005, "Research framework only, not investment advice. Scores are percentiles of each indicator vs. its own "
             "history since 1986. Grey bands = major drawdowns (not used in the index).",
             fontsize=8, color="#666")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print("그래프 저장:", path)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Minsky Fragility Index")
    ap.add_argument("--start", default="1986-01", help="그래프 시작월 (기본 1986-01, 약 40년)")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m"))
    ap.add_argument("--margin-csv", default=None, help="FINRA margin debt CSV (선택)")
    ap.add_argument("--spread-mode", choices=["complacency", "stress"], default="complacency")
    ap.add_argument("--no-extend-cape", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="캐시 무시하고 재다운로드")
    ap.add_argument("--out", default="mfi.png")
    ap.add_argument("--csv", default="mfi.csv")
    ap.add_argument("--lang", choices=["auto", "ko", "en"], default="auto")
    args = ap.parse_args()

    lang = setup_font() if args.lang == "auto" else args.lang
    out, prices, sh = build_index(args.start, args.end, args.margin_csv, args.refresh,
                                  args.spread_mode, not args.no_extend_cape)
    valid = out["MFI"].dropna()
    if valid.empty:
        sys.exit("오류: 계산 가능한 MFI가 없습니다(데이터 수집 실패). 기존 결과물은 그대로 유지합니다.")
    last = valid.index[-1]
    zone_cols = ["credit", "leverage", "valuation", "liquidity", "speculative"]
    n_zones = int(out.loc[last, zone_cols].notna().sum())
    months_old = (pd.Timestamp(args.end + "-01").year - last.year) * 12 + (pd.Timestamp(args.end + "-01").month - last.month)
    if n_zones < 3 or months_old > 2:
        sys.exit(f"오류: 최신 MFI({last:%Y-%m})의 영역 {n_zones}/5개, {months_old}개월 전 값 -> 게시하기에 부족합니다. "
                 "기존 결과물은 그대로 유지합니다.")
    out.to_csv(args.csv, float_format="%.2f")
    print("CSV 저장:", args.csv)
    print("\n현재 MFI:", round(valid.iloc[-1], 1), f"({last:%Y-%m}, 영역 {n_zones}/5)")

    mfi = out["MFI"].dropna()
    for name, col in (("SPX", "spx"), ("NDX", "ndx")):
        if col in prices:
            print(f"\n[{name}] MFI 구간별 향후 24개월 최대 낙폭")
            print(regime_table(mfi, prices[col], name).to_string())
    plot(out, prices, sh, args.out, lang)


if __name__ == "__main__":
    main()
