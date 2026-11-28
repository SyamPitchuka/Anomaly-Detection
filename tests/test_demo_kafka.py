import json

from tools import demo_kafka as K


def test_format_alert_line():
    value = json.dumps({"entity_id": "machine-1-5", "window_start": "2026-01-26T07:55:00.000Z",
                        "window_end": "2026-01-26T08:00:00.000Z", "ae_score": 12.34567,
                        "top_metrics": ["m00", "m01", "m02"], "is_anomaly": True})
    line = K.format_record("machine-1-5", value, color=False)
    assert line == ("ALERT machine-1-5   window 2026-01-26 07:55-08:00Z  ae_score 12.3457  "
                    "top metrics: m00 m01 m02")


def test_format_telemetry_line():
    value = json.dumps({"source": "smd", "entity_id": "machine-1-5", "event_time": "2026-01-26T07:55:00.000Z",
                        "metrics": {"m00": 0.5, "m01": 0.25}, "attrs": {"split": "test"}, "label": 0})
    line = K.format_record(None, value, color=False)
    assert line.startswith("machine-1-5   2026-01-26T07:55:00.000Z  2 metrics  m00=0.500 m01=0.250")
    assert line.endswith("split=test")


def test_format_incident_line():
    import pandas as pd

    row = {"incident_id": "machine-1-5_202601260750", "start_time": pd.Timestamp("2026-01-26T07:50:00Z"),
           "end_time": pd.Timestamp("2026-01-26T08:15:00Z"), "n_windows": 5, "max_score": 4260.02,
           "top_metrics": ["m01", "m00", "m03"]}
    assert K.format_incident(row) == ("INCIDENT machine-1-5_202601260750  07:50-08:15Z  5 windows  "
                                      "max_score 4260.0  top metrics: m01 m00 m03")


def test_scored_until(tmp_path):
    from datetime import datetime, timezone

    import pyarrow as pa
    import pyarrow.parquet as pq

    assert K.max_window_start(tmp_path) is None
    times = [datetime(2026, 1, 26, 5, m, tzinfo=timezone.utc) for m in (0, 25, 30)]
    pq.write_table(pa.table({"window_start": pa.array(times, pa.timestamp("us", tz="UTC"))}), tmp_path / "batch-1.parquet")
    assert K.scored_until(tmp_path, "2026-01-26T05:30:00Z")
    assert not K.scored_until(tmp_path, "2026-01-26T05:35:00Z")


def test_has_incidents_ignores_empty_files(tmp_path):
    import pyarrow.parquet as pq

    from contracts import schemas as S

    folder = tmp_path / S.PATHS["incidents"] / "source=smd"
    folder.mkdir(parents=True)
    pq.write_table(S.arrow_schema("incidents").empty_table(), folder / "part-0.parquet")
    assert not K.has_incidents(tmp_path)
