"""Pick the best SMD fault for the live demo and cut a small replayable slice of it.

Run from the repo root (needs data/scores_ae/source=smd from src/detection/autoencoder.py):
    python tools/demo_select.py rank [--top 10]       # rank every labelled fault, save data/demo/candidates.json
    python tools/demo_select.py slice [--pick 1]      # build the warm-up and live slices of candidate N

Ranking. Each labelled segment of data/reference/smd_interpretation is scored with the offline autoencoder
scores. A segment can be a demo only if the autoencoder flags it, its top-3 metrics contain at least one labelled
metric, it lasts 10..120 minutes and the machine raised no false alarm in the LEAD_HOURS before it (so the audience
sees a quiet machine turn red, not a noisy one). Among those the best `clarity` comes first:
2 x (share of the segment's windows that are flagged, so the red band covers the fault)
+ (share of the predicted top-3 metrics that are labelled ones, so the explanation is right)
+ min(log10(peak score / median normal score), 4) / 4 (how far the line rises, capped).

Slice. data/demo/warmup and data/demo/live are two repo-shaped roots (data/raw/source=smd/<machine>.parquet) for
src/producer/replay.py --root. The fleet is the chosen machine plus --fleet quiet machines (no flagged window in the
whole period), all on the same event-time axis (row i = 2026-01-01T00:00:00Z + i minutes).
  warmup: LEAD_HOURS before the live part, replayed at full speed so the stream has its history
          (the autoencoder recentres on the last 24 windows and uses the last 288 scores).
  live:   LIVE_LEAD_MIN before the fault, the fault, TAIL_MIN after it, replayed at --speedup.
data/demo/pick.json records the choice, the replay lengths and the speed-up to use.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from contracts import schemas as S  # noqa: E402
from src.incidents import attribution_eval as A  # noqa: E402

SOURCE = "smd"
LEAD_HOURS = 24
LIVE_LEAD_MIN = 120
TAIL_MIN = 90
MIN_SEGMENT_MIN, MAX_SEGMENT_MIN = 10, 120
DEFAULT_SPEEDUP = 150
DEFAULT_FLEET = 4
DEMO_DIR = ROOT / "data" / "demo"


def _ts(us: int) -> pd.Timestamp:
    return pd.Timestamp(us, unit="us", tz="UTC")


def rank_segments(scores: pd.DataFrame, segments: list[dict], n_train: dict[str, int]) -> pd.DataFrame:
    """One row per segment with its demo metrics and `eligible`; sorted best first (ineligible last).

    scores: entity_id, window_start, window_end (UTC timestamps), ae_score, ae_flag, top_metrics.
    segments / n_train: as in src/incidents/attribution_eval.py (load_segments, train_row_counts)."""
    by_machine = {m: g.sort_values("window_start") for m, g in scores.groupby("entity_id")}
    lead = pd.Timedelta(hours=LEAD_HOURS)
    rows = []
    for seg in segments:
        machine = seg["entity_id"]
        if machine not in by_machine:
            continue
        us0, us1 = A.segment_bounds_us(n_train[machine], seg["start_idx"], seg["end_idx"])
        start, end = _ts(us0), _ts(us1)
        g = by_machine[machine]
        inside = g[(g["window_end"] > start) & (g["window_start"] < end)]
        before = g[(g["window_start"] >= start - lead) & (g["window_start"] < start)]
        flagged = inside[inside["ae_flag"]]
        predicted = {m for top in flagged["top_metrics"] for m in list(top)[:A.TOP_K]}
        found = sorted(seg["metrics"] & predicted)
        base = before["ae_score"].median() if len(before) else float("nan")
        peak = inside["ae_score"].max() if len(inside) else float("nan")
        minutes = (end - start) / pd.Timedelta(minutes=1)
        lead_false = int(before["ae_flag"].sum())
        row = {"entity_id": machine, "start": start, "end": end, "minutes": minutes,
               "n_flagged": len(flagged), "n_windows": len(inside), "peak_ratio": peak / base if base else float("nan"),
               "found_metrics": found, "labelled_metrics": sorted(seg["metrics"]),
               "top_metrics": sorted(predicted), "lead_false_alarms": lead_false}
        row["eligible"] = bool(len(flagged) and found and lead_false == 0 and len(before) >= 24
                               and MIN_SEGMENT_MIN <= minutes <= MAX_SEGMENT_MIN and row["peak_ratio"] == row["peak_ratio"])
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["n_found"] = out["found_metrics"].map(len)
    out["coverage"] = out["n_flagged"] / out["n_windows"].clip(lower=1)
    out["precision"] = out["n_found"] / out["top_metrics"].map(len).clip(lower=1)
    rise = np.log10(out["peak_ratio"].clip(lower=1)).clip(upper=4) / 4
    out["clarity"] = 2 * out["coverage"] + out["precision"] + rise.fillna(0)
    out = out.sort_values(["eligible", "clarity"], ascending=[False, False])
    return out.reset_index(drop=True)


def quiet_machines(scores: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, exclude: str, n: int) -> list[str]:
    """First n machine ids (sorted) with no flagged window in [start, end), not `exclude`."""
    period = scores[(scores["window_start"] >= start) & (scores["window_start"] < end)]
    noisy = set(period.loc[period["ae_flag"], "entity_id"])
    names = sorted(set(scores["entity_id"]) - noisy - {exclude}, key=_natural)
    return names[:n]


def _natural(name: str):
    return [int(p) if p.isdigit() else p for p in name.replace("-", " ").split()]


def slice_raw(raw_dir: Path, machines: list[str], t0: pd.Timestamp, t1: pd.Timestamp, out_root: Path) -> int:
    """Write the raw rows of each machine with t0 <= event_time < t1 under out_root/data/raw/source=smd."""
    out_dir = out_root / S.PATHS["raw"] / f"source={SOURCE}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    total = 0
    for machine in machines:
        table = pq.read_table(raw_dir / f"{machine}.parquet")
        t = table["event_time"]
        mask = pc.and_(pc.greater_equal(t, pd.Timestamp(t0).to_pydatetime()), pc.less(t, pd.Timestamp(t1).to_pydatetime()))
        part = table.filter(mask)
        pq.write_table(part, out_dir / f"{machine}.parquet")
        total += part.num_rows
    return total


def build_slices(row: dict, scores: pd.DataFrame, root: Path, fleet: int, speedup: float,
                 demo_dir: Path | None = None) -> dict:
    """Write the warm-up and live roots for one ranked segment; returns the pick.json content."""
    demo_dir = demo_dir or root / "data" / "demo"
    start, end = row["start"], row["end"]
    live_start = start - pd.Timedelta(minutes=LIVE_LEAD_MIN)
    live_end = end + pd.Timedelta(minutes=TAIL_MIN)
    warm_start = live_start - pd.Timedelta(hours=LEAD_HOURS)
    machines = [row["entity_id"]] + quiet_machines(scores, warm_start, live_end, row["entity_id"], fleet)
    raw_dir = root / S.PATHS["raw"] / f"source={SOURCE}"
    n_warm = slice_raw(raw_dir, machines, warm_start, live_start, demo_dir / "warmup")
    n_live = slice_raw(raw_dir, machines, live_start, live_end, demo_dir / "live")
    live_minutes = (live_end - live_start) / pd.Timedelta(minutes=1)
    pick = {
        "machine": row["entity_id"], "fleet": machines,
        "fault_start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "fault_end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fault_minutes": row["minutes"], "labelled_metrics": row["labelled_metrics"],
        "expected_top_metrics": row["top_metrics"], "peak_ratio": round(float(row["peak_ratio"]), 2),
        "warmup_records": n_warm, "live_records": n_live, "speedup": speedup,
        "live_seconds": round(live_minutes * 60 / speedup),
        "seconds_until_fault": round(LIVE_LEAD_MIN * 60 / speedup),
        "warmup_end": live_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "live_end": live_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    demo_dir.mkdir(parents=True, exist_ok=True)
    (demo_dir / "pick.json").write_text(json.dumps(pick, indent=2))
    return pick


def load_scores(path: Path) -> pd.DataFrame:
    files = sorted(p for p in path.glob("*.parquet") if p.name != "fake.parquet")
    if not files:
        raise FileNotFoundError(f"no Parquet files under {path}; run python src/detection/autoencoder.py first")
    cols = ["entity_id", "window_start", "window_end", "ae_score", "ae_flag", "top_metrics"]
    return pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files], ignore_index=True)


def load_inputs(root: Path, scores_dir: Path):
    scores = load_scores(scores_dir)
    segments = A.load_segments(root / S.PATHS["smd_interpretation"])
    n_train = A.train_row_counts(root / S.PATHS["raw"] / f"source={SOURCE}", sorted({s["entity_id"] for s in segments}))
    return scores, segments, n_train


def _candidates_to_json(df: pd.DataFrame) -> list[dict]:
    out = df.copy()
    for c in ("start", "end"):
        out[c] = out[c].map(lambda t: t.isoformat())
    return json.loads(out.to_json(orient="records"))


def _row_from_json(r: dict) -> dict:
    r = dict(r)
    r["start"], r["end"] = pd.Timestamp(r["start"]), pd.Timestamp(r["end"])
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["rank", "slice"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--scores", type=Path, default=None, help="default data/scores_ae/source=smd")
    ap.add_argument("--top", type=int, default=10, help="rank: rows to print")
    ap.add_argument("--pick", type=int, default=1, help="slice: candidate number from `rank` (1 = best)")
    ap.add_argument("--fleet", type=int, default=DEFAULT_FLEET, help="slice: quiet machines next to the faulty one")
    ap.add_argument("--speedup", type=float, default=DEFAULT_SPEEDUP, help="slice: replay speed-up of the live part")
    args = ap.parse_args(argv)

    root = args.root
    demo_dir = root / "data" / "demo"
    scores_dir = args.scores or root / "data" / "scores_ae" / f"source={SOURCE}"
    try:
        scores, segments, n_train = load_inputs(root, scores_dir)
    except FileNotFoundError as e:
        print(f"FAIL {e}", file=sys.stderr)
        return 1
    ranked = rank_segments(scores, segments, n_train)
    if args.command == "rank":
        view = ranked[ranked["eligible"]].head(args.top)
        print(f"{int(ranked['eligible'].sum())} of {len(ranked)} labelled faults are demo candidates; top {len(view)}:")
        for i, r in enumerate(view.itertuples(), 1):
            print(f"{i:>2}. {r.entity_id}  {r.start:%Y-%m-%d %H:%M}Z  {r.minutes:.0f} min  clarity {r.clarity:.2f}  "
                  f"flagged {r.n_flagged}/{r.n_windows}  top-3 {','.join(r.top_metrics)}  "
                  f"labelled hit {','.join(r.found_metrics)}  peak x{r.peak_ratio:.0f}")
        demo_dir.mkdir(parents=True, exist_ok=True)
        (demo_dir / "candidates.json").write_text(json.dumps(_candidates_to_json(ranked[ranked["eligible"]]), indent=1))
        print(f"saved data/demo/candidates.json; next: python tools/demo_select.py slice --pick 1")
        return 0
    path = demo_dir / "candidates.json"
    if not path.exists():
        print("FAIL run `rank` first", file=sys.stderr)
        return 1
    candidates = json.loads(path.read_text())
    if not 1 <= args.pick <= len(candidates):
        print(f"FAIL --pick must be 1..{len(candidates)}", file=sys.stderr)
        return 1
    pick = build_slices(_row_from_json(candidates[args.pick - 1]), scores, root, args.fleet, args.speedup)
    print(json.dumps(pick, indent=2))
    print("PASS demo slices written under data/demo/warmup and data/demo/live")
    return 0


if __name__ == "__main__":
    sys.exit(main())
