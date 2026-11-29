import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from contracts import schemas as S
from tools import demo_select as D

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(minute):
    return pd.Timestamp(BASE + timedelta(minutes=minute))


def make_scores(machine, minutes, flagged, top=("m00", "m09", "m10")):
    """5-minute windows for `minutes`; windows starting in `flagged` (a set of minutes) are flagged and score 10."""
    rows = []
    for m in range(0, minutes, 5):
        hot = m in flagged
        rows.append({"entity_id": machine, "window_start": at(m), "window_end": at(m + 5),
                     "ae_score": 10.0 if hot else 0.1, "ae_flag": hot, "top_metrics": list(top) if hot else []})
    return pd.DataFrame(rows)


def test_rank_prefers_clean_machine_and_finds_labelled_metric():
    fault = set(range(1800, 1830, 5))
    scores = pd.concat([make_scores("a", 2400, fault),
                        make_scores("b", 2400, fault | {600})])   # b raised a false alarm in the 24 h before
    segments = [{"entity_id": "a", "start_idx": 1800, "end_idx": 1829, "metrics": {"m00", "m01"}},
                {"entity_id": "b", "start_idx": 1800, "end_idx": 1829, "metrics": {"m00"}}]
    ranked = D.rank_segments(scores, segments, {"a": 0, "b": 0})
    assert list(ranked["entity_id"]) == ["a", "b"]
    assert list(ranked["eligible"]) == [True, False]
    top = ranked.iloc[0]
    assert top["found_metrics"] == ["m00"] and top["n_flagged"] == 6 and top["n_windows"] == 6
    assert top["peak_ratio"] == 100.0 and top["lead_false_alarms"] == 0


def make_raw(root, machine, minutes):
    rows = [{"entity_id": machine, "event_time": BASE + timedelta(minutes=i), "metrics": [("m00", float(i))],
             "attrs": [("split", "test")], "label": 0} for i in range(minutes)]
    path = root / S.PATHS["raw"] / "source=smd"
    path.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=S.arrow_schema("raw")), path / f"{machine}.parquet")


def test_build_slices_uses_quiet_machines_only(tmp_path):
    for m in ("a", "b", "c"):
        make_raw(tmp_path, m, 3000)
    fault = set(range(1800, 1830, 5))
    scores = pd.concat([make_scores("a", 3000, fault), make_scores("b", 3000, {1000}), make_scores("c", 3000, set())])
    row = {"entity_id": "a", "start": at(1800), "end": at(1830), "minutes": 30.0, "peak_ratio": 100.0,
           "labelled_metrics": ["m00"], "top_metrics": ["m00"]}
    pick = D.build_slices(row, scores, tmp_path, fleet=2, speedup=150)
    assert pick["fleet"] == ["a", "c"]                      # b flagged a window inside the period
    warm = pq.read_table(tmp_path / "data/demo/warmup/data/raw/source=smd/a.parquet")
    live = pq.read_table(tmp_path / "data/demo/live/data/raw/source=smd/a.parquet")
    assert warm.num_rows == 24 * 60 and live.num_rows == 120 + 30 + D.TAIL_MIN
    assert min(live["event_time"].to_pylist()) == at(1680).to_pydatetime()
    assert pick["seconds_until_fault"] == 48 and pick["live_seconds"] == round((120 + 30 + D.TAIL_MIN) * 60 / 150)
    assert json.loads((tmp_path / "data/demo/pick.json").read_text())["machine"] == "a"
