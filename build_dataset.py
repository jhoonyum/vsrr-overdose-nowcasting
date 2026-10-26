#!/usr/bin/env python3
"""
Build clean, analysis-ready tables from the archived VSRR releases.

Data: CDC/NCHS VSRR Provisional Drug Overdose Death Counts (data.cdc.gov, dataset xkb8-kh2a).
CDC overwrites the file every month. Past releases were recovered from Internet Archive
(Wayback Machine) captures and saved as vsrr_<YYYYMMDDhhmmss>.csv (capture time, UTC).

Usage
    python build_dataset.py --raw-dir "<folder with vsrr_*.csv>" --out-dir processed \
        [--wayback-index wayback_index.csv] [--final-until 2024-12]

Outputs (written to --out-dir)
    vintage_catalog.csv    One row per raw file: provenance, format, cleaning status.
    panel_clean.csv.gz     All indicators, kept releases only.
                           Key: (vintage_id, state, indicator, period).
    modeling_table.csv.gz  "Number of Drug Overdose Deaths", jurisdictions only (US excluded).
                           Key: (vintage_id, state, period). Inputs, label, label timing, split.
    qa_report.txt          Validation checks and summary tables.

Cleaning rules
    1. Column names to snake_case, strings stripped, thousands separators removed
       (captures of the format=true URL store numbers as "1,234").
    2. Exact duplicate rows inside one file are dropped.
    3. If a key (state, year, month, indicator) still appears more than once in a file:
         - copies differ only because one is blank  -> keep one row, value set to blank,
                                                       flag_conflict = True
         - copies have two different non-blank values -> the file mixes two releases;
                                                       the whole file is quarantined
    4. A capture whose cleaned content equals an earlier capture is the same release archived
       twice. Only the earliest capture is kept.
    5. Label = reported count in the latest kept release, for periods up to --final-until
       (CDC: estimates for 2015-2024 are based on final data). Rows of that latest release are
       the label source (is_label_source = True) and must not be used to train or evaluate.

Requires Python 3.10+, pandas 2.x or later, numpy.
"""
import argparse
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

MAIN = "Number of Drug Overdose Deaths"
AUX = {"Number of Deaths": "all_cause_deaths",              # all-cause deaths received
       "Percent with drugs specified": "pct_drugs_specified"}
VALUE_COLS = ["data_value", "predicted_value", "percent_complete", "percent_pending_investigation"]
KEY = ["state", "year", "month", "indicator"]
RENAME = {"data_value": "reported", "predicted_value": "cdc_predicted",
          "percent_complete": "pct_complete", "percent_pending_investigation": "pct_pending"}
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}
# CDC shortened the publication lag from 6 to 4 months starting with the February 2022 release.
# No capture in this archive falls between 2021-11-17 and 2022-04-13, so this cutoff is exact here.
LAG_SWITCH = pd.Timestamp("2022-03-01")
# Proposed time split by capture year (handover plan). Later captures are "live".
SPLITS = [("train", 2023), ("val", 2024), ("test", 2025)]
SETTLED_MB = 12          # periods at least this far behind the newest are normally stable
SHIFT_ALERT_PCT = 1.0    # alert when such a period moves by this much between releases


def snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def month_index(ts: pd.Timestamp) -> int:
    return ts.year * 12 + ts.month - 1


def ym(idx: int) -> str:
    idx = int(idx)
    return f"{idx // 12}-{idx % 12 + 1:02d}"


# --------------------------------------------------------------------------- reading
def read_capture(path: Path):
    raw = path.read_bytes()
    ts = pd.to_datetime(re.search(r"vsrr_(\d{14})", path.name).group(1), format="%Y%m%d%H%M%S")
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    df.columns = [snake(c) for c in df.columns]
    info = {"file": path.name, "capture_ts": ts, "md5": hashlib.md5(raw).hexdigest(),
            "bytes": len(raw), "rows_raw": len(df),
            "schema": "12col" if "footnote_symbol" in df.columns else "10col"}
    for col in ("period", "footnote_symbol"):          # absent before July 2019
        if col not in df.columns:
            df[col] = ""
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    info["thousands_sep"] = bool(df["data_value"].str.contains(",", regex=False).any()
                                 or df["predicted_value"].str.contains(",", regex=False).any())
    unparsed = 0
    for col in VALUE_COLS:
        s = df[col].str.replace(",", "", regex=False)
        if col == "percent_complete":
            plus = s.str.endswith("+")                   # "99.5+" = top-coded, at least 99.5%
            df["pct_complete_topcoded"] = plus
            info["pct_complete_topcoded"] = int(plus.sum())
            s = s.str.rstrip("+")
        num = pd.to_numeric(s, errors="coerce")
        unparsed += int(((s != "") & num.isna()).sum())
        df[col] = num
    info["unparsed_values"] = unparsed
    df["year"] = pd.to_numeric(df["year"].str.replace(",", "", regex=False), errors="raise").astype(int)
    month = df["month"].map(MONTHS)
    if month.isna().any():
        raise ValueError(f"{path.name}: unknown month names {sorted(df.loc[month.isna(), 'month'].unique())}")
    df["month"] = month.astype(int)
    df["period_idx"] = df["year"] * 12 + df["month"] - 1
    cols = ["state", "state_name", "year", "month", "period_idx", "period", "indicator",
            *VALUE_COLS, "pct_complete_topcoded", "footnote", "footnote_symbol"]
    return df[cols].copy(), info


def resolve_duplicates(df: pd.DataFrame, info: dict) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates().copy()
    info["exact_dup_rows"] = n0 - len(df)
    df["flag_conflict"] = False
    info["soft_conflict_keys"] = info["hard_conflict_keys"] = 0
    dup = df.duplicated(KEY, keep=False)
    if not dup.any():
        return df
    agg = df[dup].groupby(KEY).agg(dv_n=("data_value", "nunique"), pv_n=("predicted_value", "nunique"),
                                   dv_blank=("data_value", lambda s: s.isna().any()))
    hard = (agg["dv_n"] > 1) | (agg["pv_n"] > 1)
    info["hard_conflict_keys"] = int(hard.sum())
    info["soft_conflict_keys"] = int((~hard).sum())
    if hard.any():
        return df                                        # caller quarantines the file
    d = df[dup].sort_values("data_value", na_position="first").drop_duplicates(KEY).copy()
    blank_keys = agg.index[agg["dv_blank"]]
    to_blank = pd.MultiIndex.from_frame(d[KEY]).isin(blank_keys)
    d.loc[to_blank, ["data_value", "predicted_value"]] = np.nan
    d.loc[to_blank, "flag_conflict"] = True
    return pd.concat([df[~dup], d], ignore_index=True)


def content_hash(df: pd.DataFrame) -> str:
    cols = KEY + ["period", "state_name", *VALUE_COLS, "pct_complete_topcoded", "footnote", "footnote_symbol"]
    text = df[cols].sort_values(KEY).to_csv(index=False)
    return hashlib.sha1(text.encode()).hexdigest()


# --------------------------------------------------------------------------- build
def build(raw_dir: Path, out_dir: Path, wayback_index: Path | None, final_until: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fu_ts = pd.Timestamp(final_until + "-01")
    fu_idx = month_index(fu_ts)
    files = sorted(raw_dir.glob("vsrr_*.csv"))
    if not files:
        raise SystemExit(f"no vsrr_*.csv files in {raw_dir}")

    infos, kept, first_seen = [], {}, {}
    for path in files:
        df, info = read_capture(path)
        df = resolve_duplicates(df, info)
        info["duplicate_of"] = ""
        if info["hard_conflict_keys"]:
            info["status"] = "quarantined"
            info["note"] = (f"{info['hard_conflict_keys']} keys have two different non-blank values: "
                            "the file mixes two releases")
        else:
            h = content_hash(df)
            info["content_hash"] = h[:16]
            if h in first_seen:
                info["status"] = "duplicate"
                info["duplicate_of"] = first_seen[h].strftime("%Y-%m-%d %H:%M:%S")
                info["note"] = "same content as an earlier capture (same release archived twice)"
            else:
                first_seen[h] = info["capture_ts"]
                info["status"] = "kept"
                kept[info["capture_ts"]] = df
                notes = []
                if info["exact_dup_rows"]:
                    notes.append(f"{info['exact_dup_rows']} exact duplicate rows dropped")
                if info["soft_conflict_keys"]:
                    notes.append(f"{info['soft_conflict_keys']} keys blank in one copy: set to blank")
                info["note"] = "; ".join(notes)
        infos.append(info)
    bad = [i["file"] for i in infos if i["unparsed_values"]]
    if bad:
        raise SystemExit(f"non-numeric values in value columns of {bad}; inspect before continuing")

    kept_ts = sorted(kept)
    vid = {ts: i + 1 for i, ts in enumerate(kept_ts)}
    last_vid = len(kept_ts)
    frames, vstats = [], {}
    prev = None
    for ts in kept_ts:
        d = kept[ts]
        latest = int(d["period_idx"].max())
        d["vintage_id"] = vid[ts]
        d["capture_date"] = ts.strftime("%Y-%m-%d")
        d["months_behind"] = latest - d["period_idx"]
        st = {"vintage_id": vid[ts], "rows_clean": len(d), "n_jurisdictions": d["state"].nunique(),
              "n_indicators": d["indicator"].nunique(), "latest_period": ym(latest),
              "capture_lag_m": month_index(ts) - latest,
              "lag_regime": "6m" if ts < LAG_SWITCH else "4m",
              "keys_added_vs_prev": None, "keys_removed_vs_prev": None, "removed_by_state": "",
              "settled_shift_alerts": ""}
        k = d[["state", "indicator", "period_idx"]]
        if prev is not None:
            pk, pmain = prev
            mg = pk.merge(k, how="outer", indicator=True)
            st["keys_added_vs_prev"] = int((mg["_merge"] == "right_only").sum())
            st["keys_removed_vs_prev"] = int((mg["_merge"] == "left_only").sum())
            rem = mg[mg["_merge"] == "left_only"]["state"].value_counts()
            st["removed_by_state"] = " ".join(f"{s}:{n}" for s, n in rem.items())
            cur = d[(d["indicator"] == MAIN) & (d["months_behind"] >= SETTLED_MB)][["state", "period_idx", "data_value"]]
            sh = cur.merge(pmain, on=["state", "period_idx"], suffixes=("", "_prev")).dropna()
            sh = sh[sh["data_value_prev"] > 0]
            sh["pct"] = (sh["data_value"] / sh["data_value_prev"] - 1) * 100
            alerts = []
            for s, g in sh.groupby("state"):
                i = g["pct"].abs().idxmax()
                if abs(g.at[i, "pct"]) >= SHIFT_ALERT_PCT:
                    alerts.append(f"{s}({g.at[i, 'pct']:+.1f}% at {ym(g.at[i, 'period_idx'])})")
            st["settled_shift_alerts"] = " ".join(alerts)
        prev = (k, d[d["indicator"] == MAIN][["state", "period_idx", "data_value"]])
        vstats[ts] = st
        frames.append(d)

    # ---- catalog
    cat = pd.DataFrame(infos)
    stats = pd.DataFrame([{"capture_ts": ts, **s} for ts, s in vstats.items()])
    cat = cat.merge(stats, on="capture_ts", how="left")
    if wayback_index is not None and wayback_index.exists():
        wi = pd.read_csv(wayback_index, dtype=str)
        wi = wi.rename(columns={"original": "wayback_url", "digest": "wayback_digest"})
        cat["timestamp"] = cat["capture_ts"].dt.strftime("%Y%m%d%H%M%S")
        cat = cat.merge(wi[["timestamp", "wayback_url", "wayback_digest"]], on="timestamp", how="left")
        cat = cat.drop(columns="timestamp")
    cat["capture_ts"] = cat["capture_ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in ["vintage_id", "capture_lag_m", "rows_clean", "n_jurisdictions", "n_indicators",
                "keys_added_vs_prev", "keys_removed_vs_prev"]:
        cat[col] = cat[col].astype("Int64")       # integers with blanks for non-kept files
    first = ["file", "capture_ts", "status", "vintage_id", "duplicate_of", "note", "latest_period",
             "capture_lag_m", "lag_regime", "rows_raw", "rows_clean", "n_jurisdictions", "n_indicators"]
    cat = cat[first + [c for c in cat.columns if c not in first]]
    cat.to_csv(out_dir / "vintage_catalog.csv", index=False)

    # ---- panel (all indicators)
    panel = pd.concat(frames, ignore_index=True)
    panel["period"] = panel["year"].astype(str) + "-" + panel["month"].astype(str).str.zfill(2)
    fn = panel["footnote"]
    panel["flag_underreported"] = fn.str.contains("Underreported", regex=False)
    panel["flag_low_quality"] = fn.str.contains("low data quality", regex=False)
    panel["flag_suppressed_lt10"] = fn.str.contains("suppressed (<10)", regex=False)
    panel = panel.rename(columns=RENAME)
    pcols = ["vintage_id", "capture_date", "state", "state_name", "indicator", "period", "months_behind",
             "reported", "cdc_predicted", "pct_complete", "pct_complete_topcoded", "pct_pending",
             "flag_underreported", "flag_low_quality", "flag_suppressed_lt10", "flag_conflict",
             "footnote", "footnote_symbol"]
    panel = panel.sort_values(["vintage_id", "state", "indicator", "period_idx"]).reset_index(drop=True)
    panel[pcols].to_csv(out_dir / "panel_clean.csv.gz", index=False, compression="gzip")

    # ---- modeling table (main indicator, jurisdictions)
    m = panel[(panel["indicator"] == MAIN) & (panel["state"] != "US")].copy()
    n_blank = int(m["reported"].isna().sum())
    m = m[m["reported"].notna()]
    aux = (panel[panel["indicator"].isin(list(AUX))]
           .pivot(index=["vintage_id", "state", "period_idx"], columns="indicator", values="reported")
           .rename(columns=AUX).reset_index())
    aux.columns.name = None
    m = m.merge(aux, on=["vintage_id", "state", "period_idx"], how="left")
    final = (m[(m["vintage_id"] == last_vid) & (m["period_idx"] <= fu_idx)]
             [["state", "period_idx", "reported"]].rename(columns={"reported": "final_value"}))
    m = m.merge(final, on=["state", "period_idx"], how="left")
    m["has_label"] = m["final_value"].notna()
    m["is_label_source"] = m["vintage_id"] == last_vid
    m["revision_pct"] = (m["final_value"] / m["reported"] - 1) * 100

    # label timing: first kept release from which the reported value equals the final value
    # and never changes again (an upper bound: releases between archived captures are unseen)
    lab = m[m["has_label"]]
    piv = lab.pivot(index=["state", "period_idx"], columns="vintage_id", values="reported")
    fin = lab.drop_duplicates(["state", "period_idx"]).set_index(["state", "period_idx"])["final_value"]
    eq = piv.to_numpy() == fin.reindex(piv.index).to_numpy()[:, None]
    suffix_all = np.flip(np.logical_and.accumulate(np.flip(eq, axis=1), axis=1), axis=1)
    settle_vid = piv.columns.to_numpy()[suffix_all.argmax(axis=1)]
    vdate = {v: ts for ts, v in vid.items()}
    settle = pd.DataFrame({"state": piv.index.get_level_values(0), "period_idx": piv.index.get_level_values(1),
                           "settle_vintage_id": settle_vid})
    settle["settle_date"] = [vdate[v].strftime("%Y-%m-%d") for v in settle["settle_vintage_id"]]
    settle["months_to_settle"] = [month_index(vdate[v]) for v in settle["settle_vintage_id"]] - settle["period_idx"]
    m = m.merge(settle, on=["state", "period_idx"], how="left")
    m["settle_vintage_id"] = m["settle_vintage_id"].astype("Int64")
    m["months_to_settle"] = m["months_to_settle"].astype("Int64")

    cap = pd.to_datetime(m["capture_date"])
    m["split"] = "live"
    for name, last_year in reversed(SPLITS):
        m.loc[cap.dt.year <= last_year, "split"] = name
    vs = pd.DataFrame(vstats.values()).set_index("vintage_id")
    m["latest_period"] = m["vintage_id"].map(vs["latest_period"])
    m["capture_lag_m"] = m["vintage_id"].map(vs["capture_lag_m"])
    m["lag_regime"] = m["vintage_id"].map(vs["lag_regime"])
    m["lag_capture_m"] = (cap.dt.year * 12 + cap.dt.month - 1) - m["period_idx"]
    m["cdc_factor"] = m["cdc_predicted"] / m["reported"]
    mcols = ["vintage_id", "capture_date", "split", "lag_regime", "latest_period", "months_behind",
             "capture_lag_m", "lag_capture_m", "state", "state_name", "period",
             "reported", "cdc_predicted", "cdc_factor", "pct_pending", "pct_complete",
             "pct_complete_topcoded", "flag_underreported",
             "all_cause_deaths", "pct_drugs_specified",
             "has_label", "is_label_source", "final_value", "revision_pct",
             "settle_vintage_id", "settle_date", "months_to_settle"]
    m = m.sort_values(["vintage_id", "state", "period_idx"]).reset_index(drop=True)
    m[mcols].to_csv(out_dir / "modeling_table.csv.gz", index=False, compression="gzip")

    qa(out_dir, cat, panel, m, n_blank, last_vid, fu_idx, final_until)


# --------------------------------------------------------------------------- QA
def qa(out_dir, cat, panel, m, n_blank, last_vid, fu_idx, final_until):
    L = []
    say = L.append
    say("QA report: build_dataset.py\n")
    say("== Files")
    say(cat["status"].value_counts().to_string())
    for _, r in cat[cat["status"] != "kept"].iterrows():
        say(f"  {r['capture_ts']}  {r['status']:<11} {r['duplicate_of']} {r['note']}")
    for _, r in cat[(cat["status"] == "kept") & (cat["note"].fillna("") != "")].iterrows():
        say(f"  {r['capture_ts']}  kept        {r['note']}")
    say(f"  thousands separators in {int(cat['thousands_sep'].sum())} files; "
        f"'99.5+' top-coded percent_complete values: {int(cat['pct_complete_topcoded'].sum())} "
        f"in {int((cat['pct_complete_topcoded'] > 0).sum())} files; unparsed values: {int(cat['unparsed_values'].sum())}")

    say("\n== Key uniqueness")
    d1 = int(panel.duplicated(["vintage_id", "state", "indicator", "period"]).sum())
    d2 = int(m.duplicated(["vintage_id", "state", "period"]).sum())
    say(f"  panel duplicate keys: {d1}   modeling duplicate keys: {d2}")
    assert d1 == 0 and d2 == 0

    say("\n== Main indicator grid (every jurisdiction x every period, each release)")
    main = panel[panel["indicator"] == MAIN]
    g = main.groupby("vintage_id").agg(rows=("state", "size"), j=("state", "nunique"), p=("period", "nunique"))
    bad = g[g["rows"] != g["j"] * g["p"]]
    say(f"  releases with holes: {len(bad)}" + ("" if bad.empty else "\n" + bad.to_string()))

    say("\n== US total = sum of 52 jurisdictions (50 states + DC + NYC; PR excluded), main indicator")
    us = main[main["state"] == "US"].set_index(["vintage_id", "period"])["reported"]
    sm = main[~main["state"].isin(["US", "PR"])].groupby(["vintage_id", "period"])["reported"].sum(min_count=1)
    diff = (us - sm.reindex(us.index)).abs()
    mis = diff[diff > 0]
    say(f"  mismatched (release, period): {len(mis)} of {len(diff)}")
    if len(mis):
        say(mis.groupby(level=0).agg(["size", "max"]).to_string())

    say(f"\n== Label stability (periods <= {final_until}): values differing from the label source")
    labeled = m[m["has_label"]]
    for v in range(max(1, last_vid - 4), last_vid + 1):
        x = labeled[labeled["vintage_id"] == v]
        say(f"  vintage {v:>2} ({x['capture_date'].iloc[0] if len(x) else '-'}): "
            f"{int((x['reported'] != x['final_value']).sum())} of {len(x)} differ")

    say(f"\n== Modeling table rows dropped because the reported value is blank: {n_blank}")

    say("\n== Revision by months_behind (captures since 2022-04, labeled, label source excluded)")
    t = labeled[(~labeled["is_label_source"]) & (labeled["capture_date"] >= "2022-04-01")].copy()
    t["err_naive"] = (t["reported"] - t["final_value"]).abs() / t["final_value"] * 100
    t["err_cdc"] = (t["cdc_predicted"] - t["final_value"]).abs() / t["final_value"] * 100
    t["mb"] = pd.cut(t["months_behind"], [-1, 0, 1, 2, 4, 8, 999], labels=["0", "1", "2", "3-4", "5-8", "9+"])
    say(t.groupby("mb", observed=True).agg(rows=("revision_pct", "size"),
                                            median_rev=("revision_pct", "median"),
                                            p90_rev=("revision_pct", lambda s: s.quantile(0.9)),
                                            mape_naive=("err_naive", "mean"),
                                            mape_cdc_raw=("err_cdc", "mean")).round(2).to_string())

    say("\n== Split (by capture year): releases and labeled rows")
    u = m[m["has_label"] & ~m["is_label_source"]]
    sp = u.groupby("split").agg(releases=("vintage_id", "nunique"), labeled_rows=("state", "size"),
                                rows_mb_le2=("months_behind", lambda s: int((s <= 2).sum())),
                                releases_mb_le2=("vintage_id", lambda s: s[u.loc[s.index, "months_behind"] <= 2].nunique()))
    say(sp.reindex([s for s in ["train", "val", "test", "live"] if s in sp.index]).to_string())

    say(f"\n== Settled-period shifts (months_behind >= {SETTLED_MB}, |change| >= {SHIFT_ALERT_PCT}% vs previous kept release)")
    al = cat[cat["settled_shift_alerts"].fillna("") != ""]
    for _, r in al.iterrows():
        say(f"  {r['capture_ts'][:10]}  {r['settled_shift_alerts']}")
    if al.empty:
        say("  none")

    say("\n== Rows removed vs previous kept release (indicator rows dropped for a jurisdiction)")
    rm = cat[cat["removed_by_state"].fillna("") != ""]
    for _, r in rm.iterrows():
        say(f"  {r['capture_ts'][:10]}  removed {r['keys_removed_vs_prev']}  ({r['removed_by_state']})")

    text = "\n".join(L)
    (out_dir / "qa_report.txt").write_text(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--out-dir", default=Path("processed"), type=Path)
    ap.add_argument("--wayback-index", default=None, type=Path)
    ap.add_argument("--final-until", default="2024-12", help="last period (YYYY-MM) treated as final")
    a = ap.parse_args()
    build(a.raw_dir, a.out_dir, a.wayback_index, a.final_until)


if __name__ == "__main__":
    main()
