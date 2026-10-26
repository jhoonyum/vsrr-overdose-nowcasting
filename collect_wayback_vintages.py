"""
VSRR 과다복용 사망 잠정 집계 - Wayback Machine 스냅샷으로 과거 버전 수집

하는 일
1) Wayback CDX API로 CDC CSV 다운로드 주소의 모든 스냅샷 목록을 받는다
2) 내용이 같은 스냅샷(digest 동일)은 하나만 남기고, 한 달에 최대 1개만 고른다
3) 원본 그대로(id_) 내려받아 vintages_wb/ 에 저장한다 (이미 받은 건 건너뜀)
4) 버전별 행 수·컬럼 변화를 요약하고, 일리노이 2022년 12월 값이
   버전이 바뀌면서 어떻게 수정됐는지(수정 곡선)를 보여준다

실행: pip install pandas requests  →  python collect_wayback_vintages.py
"""
import io
import re
import time
import pathlib

import pandas as pd
import requests

CDX = "https://web.archive.org/cdx/search/cdx"
TARGET = "data.cdc.gov/api/views/xkb8-kh2a/rows.csv*"
OUT = pathlib.Path("vintages_wb")
OUT.mkdir(exist_ok=True)
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "uchicago-mlops-class-project (educational use)"


def snake(cols):
    return [re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_") for c in cols]


def get(url, tries=4, timeout=300):
    for i in range(tries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200:
                return r
            print(f"   status {r.status_code}, 재시도 {i + 1}")
        except requests.RequestException as e:
            print(f"   오류 {str(e)[:60]}, 재시도 {i + 1}")
        time.sleep(5 * (i + 1))
    raise RuntimeError(f"다운로드 실패: {url}")


def list_snapshots():
    params = {"url": TARGET, "output": "json", "filter": "statuscode:200",
              "fl": "timestamp,original,digest,length"}
    rows = get(CDX + "?" + "&".join(f"{k}={v}" for k, v in params.items())).json()
    snaps = pd.DataFrame(rows[1:], columns=rows[0])
    snaps["ts"] = pd.to_datetime(snaps["timestamp"], format="%Y%m%d%H%M%S")
    snaps = snaps.sort_values("ts")
    print(f"전체 스냅샷: {len(snaps)}개")
    snaps = snaps.drop_duplicates("digest")                     # 같은 내용 제거
    print(f"내용이 다른 스냅샷: {len(snaps)}개")
    snaps["ym"] = snaps["ts"].dt.to_period("M")
    snaps = snaps.groupby("ym", as_index=False).first()          # 한 달에 1개
    print(f"월별로 고른 스냅샷: {len(snaps)}개")
    print(snaps.groupby(snaps["ts"].dt.year).size().rename("연도별 개수").to_string())
    snaps.to_csv("wayback_index.csv", index=False)
    return snaps


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


def main():
    snaps = list_snapshots()

    frames, failed = [], []
    for _, s in snaps.iterrows():
        path = OUT / f"vsrr_{s['timestamp']}.csv"
        try:
            if not path.exists():
                raw = f"https://web.archive.org/web/{s['timestamp']}id_/{s['original']}"
                content = get(raw).content
                if content.lstrip()[:1] == b"<":
                    raise ValueError("HTML이 내려옴")
                df_new = pd.read_csv(io.BytesIO(content), low_memory=False)
                if df_new.empty:
                    raise ValueError("행 0개")
                df_new.to_csv(path, index=False)
                time.sleep(3)                                    # Wayback 배려
            df = pd.read_csv(path, low_memory=False)
            df.columns = snake(df.columns)
            df["vintage_date"] = s["ts"]
            frames.append(df)
            print(f"OK   {s['ts']:%Y-%m-%d}  rows={len(df):,}  cols={df.shape[1] - 1}")
        except Exception as e:
            failed.append((s["timestamp"], str(e)[:80]))
            print(f"FAIL {s['ts']:%Y-%m-%d}  {str(e)[:80]}")

    print(f"\n성공 {len(frames)}개 / 실패 {len(failed)}개")
    if not frames:
        return

    # 컬럼 변화
    print("\n[버전별 컬럼 변화]")
    prev = None
    for df in frames:
        cols = set(df.columns) - {"vintage_date"}
        if prev is not None and cols != prev:
            print(f"  {df['vintage_date'].iloc[0]:%Y-%m-%d}  추가={sorted(cols - prev)}  삭제={sorted(prev - cols)}")
        prev = cols

    panel = pd.concat(frames, ignore_index=True)
    panel.to_csv("vsrr_vintage_panel.csv.gz", index=False, compression="gzip")
    print(f"\n합친 파일: vsrr_vintage_panel.csv.gz ({len(panel):,}행)")

    # 일리노이 수정 곡선: 2022년 12월로 끝나는 12개월 사망 수가 버전마다 어떻게 보였나
    need = {"state", "year", "month", "indicator", "data_value"}
    if not need.issubset(panel.columns):
        print("수정 곡선에 필요한 컬럼이 없습니다:", sorted(panel.columns))
        return
    il = panel[(panel["state"].astype(str) == "IL")
               & (panel["indicator"].astype(str) == "Number of Drug Overdose Deaths")
               & (to_num(panel["year"]) == 2022)
               & (panel["month"].astype(str).str.lower() == "december")].copy()
    for c in ["data_value", "predicted_value", "percent_pending_investigation", "percent_complete"]:
        if c in il.columns:
            il[c] = to_num(il[c])
    keep = [c for c in ["vintage_date", "data_value", "predicted_value",
                        "percent_pending_investigation", "percent_complete"] if c in il.columns]
    il = il[keep].sort_values("vintage_date")
    il.to_csv("illinois_2022dec_revisions.csv", index=False)
    print("\n[일리노이, 2022년 12월로 끝나는 12개월 과다복용 사망 수 - 버전별]")
    print(il.to_string(index=False))


if __name__ == "__main__":
    main()
