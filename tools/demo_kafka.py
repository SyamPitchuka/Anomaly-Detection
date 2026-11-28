"""Kafka helpers for the live demo: empty the topics, and print a topic as readable lines.

Run from the repo root (Kafka up):
    python tools/demo_kafka.py reset                    # delete and recreate telemetry.smd, telemetry.alibaba, anomalies
    python tools/demo_kafka.py tail anomalies           # one line per alert, until Ctrl+C
    python tools/demo_kafka.py tail telemetry.smd --from-now
    python tools/demo_kafka.py scored --until 2026-01-26T05:30:00Z   # exit 0 once the stream has scored up to that window
    python tools/demo_kafka.py incidents [--root DIR]   # print each new incident of data/incidents/source=smd (no Kafka)
    python tools/demo_kafka.py incidents --check        # exit 0 if the incidents layer has at least one incident

`tail` reads with its own consumer group and never commits, so it does not disturb the Spark jobs.
"""
import argparse
import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from contracts import schemas as S  # noqa: E402

RED, DIM, RESET = "\033[1;31m", "\033[2m", "\033[0m"


def _hhmm(iso: str) -> str:
    return iso[11:16] if iso and len(iso) >= 16 else "?"


def format_record(key: str | None, value: str, color: bool = True) -> str:
    """One readable line for a telemetry record or an anomalies record (the value is the contract JSON)."""
    doc = json.loads(value)
    entity = key or doc.get("entity_id", "?")
    if "ae_score" in doc:   # anomalies topic: a row of the scores layer
        top = " ".join(doc.get("top_metrics") or [])
        text = (f"ALERT {entity:<13} window {doc['window_start'][:10]} {_hhmm(doc['window_start'])}-"
                f"{_hhmm(doc['window_end'])}Z  ae_score {doc['ae_score']:.4f}  top metrics: {top}")
        return f"{RED}{text}{RESET}" if color else text
    metrics = doc.get("metrics") or {}
    shown = " ".join(f"{k}={v:.3f}" for k, v in list(metrics.items())[:4])
    text = (f"{entity:<13} {doc.get('event_time', '?')}  {len(metrics)} metrics  {shown} ...  "
            f"split={(doc.get('attrs') or {}).get('split', '?')}")
    return f"{DIM}{text}{RESET}" if color else text


def reset_topics(bootstrap: str = S.KAFKA_BOOTSTRAP, timeout: float = 60.0) -> None:
    """Delete the frozen topics and create them again, with the laptop partition counts of topics.yaml."""
    from confluent_kafka.admin import AdminClient, NewTopic

    cfg = yaml.safe_load((ROOT / "contracts" / "topics.yaml").read_text())
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=10).topics)
    doomed = [t for t in cfg["topics"] if t in existing]
    for fut in admin.delete_topics(doomed, operation_timeout=30).values():
        fut.result()
    deadline = time.time() + timeout
    while doomed and time.time() < deadline:   # deletion is asynchronous
        doomed = [t for t in doomed if t in admin.list_topics(timeout=10).topics]
        time.sleep(0.5)
    created = admin.create_topics([NewTopic(n, num_partitions=t["partitions_laptop"],
                                            replication_factor=t["replication_laptop"])
                                   for n, t in cfg["topics"].items()])
    for name, fut in created.items():
        fut.result()
        print(f"{name}: empty topic created", flush=True)


def tail(topic: str, from_now: bool, bootstrap: str = S.KAFKA_BOOTSTRAP) -> int:
    from confluent_kafka import Consumer

    consumer = Consumer({"bootstrap.servers": bootstrap, "group.id": f"demo-tail-{uuid.uuid4().hex[:8]}",
                         "auto.offset.reset": "latest" if from_now else "earliest", "enable.auto.commit": False})
    consumer.subscribe([topic])
    print(f"tailing {topic} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            msg = consumer.poll(0.5)
            if msg is None or msg.error():
                continue
            key = msg.key().decode("utf-8") if msg.key() else None
            print(f"{datetime.now():%H:%M:%S}  {format_record(key, msg.value().decode('utf-8'))}", flush=True)
    except KeyboardInterrupt:
        return 0
    finally:
        consumer.close()


def max_window_start(folder: Path):
    """Newest window_start in the Parquet files of folder (a UTC Timestamp), or None if there are none yet."""
    import pandas as pd
    import pyarrow.parquet as pq

    files = sorted(p for p in folder.glob("*.parquet") if p.stat().st_size > 0)
    if not files:
        return None
    newest = [pq.read_table(f, columns=["window_start"]).column(0).to_pandas().max() for f in files]
    return pd.Timestamp(max(newest))


def scored_until(folder: Path, until: str) -> bool:
    """True once the scores in folder reach the window starting at `until` (ISO UTC)."""
    import pandas as pd

    newest = max_window_start(folder)
    print(f"scored up to {newest}", flush=True)
    return newest is not None and newest >= pd.Timestamp(until)


def format_incident(row) -> str:
    """One readable line for a row of the incidents layer."""
    top = " ".join(row["top_metrics"] if row["top_metrics"] is not None else [])
    return (f"INCIDENT {row['incident_id']}  {row['start_time']:%H:%M}-{row['end_time']:%H:%M}Z  "
            f"{row['n_windows']} windows  max_score {row['max_score']:.1f}  top metrics: {top}")


def has_incidents(root: Path) -> bool:
    """True if the incidents layer under root has at least one row (empty Parquet files do not count)."""
    from src.dashboard.data import load_incidents

    return not load_incidents("smd", root).empty


def watch_incidents(root: Path, every: float = 2.0) -> int:
    """Print every incident of the incidents layer once, as soon as it appears."""
    from src.dashboard.data import load_incidents

    seen: set[str] = set()
    print(f"watching {root / S.PATHS['incidents']} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            inc = load_incidents("smd", root)
            for _, row in inc.sort_values("start_time").iterrows():
                if row["incident_id"] not in seen:
                    seen.add(row["incident_id"])
                    print(f"{datetime.now():%H:%M:%S}  {RED}{format_incident(row)}{RESET}", flush=True)
            time.sleep(every)
    except KeyboardInterrupt:
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("reset", help="empty all frozen topics")
    t = sub.add_parser("tail", help="print a topic as readable lines")
    t.add_argument("topic", choices=[S.TOPIC_ANOMALIES, "telemetry.smd", "telemetry.alibaba"])
    t.add_argument("--from-now", action="store_true", help="skip what is already in the topic")
    i = sub.add_parser("incidents", help="print new incidents of the incidents layer")
    i.add_argument("--root", type=Path, default=ROOT / "data" / "demo" / "view")
    i.add_argument("--check", action="store_true", help="exit 0 if there is at least one incident, else 1")
    sc = sub.add_parser("scored", help="exit 0 once data/scores_stream has windows up to --until")
    sc.add_argument("--until", required=True)
    sc.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    if args.command == "scored":
        return 0 if scored_until(args.root / "data" / "scores_stream" / "source=smd", args.until) else 1
    if args.command == "incidents":
        if args.check:
            return 0 if has_incidents(args.root) else 1
        return watch_incidents(args.root)
    if args.command == "reset":
        reset_topics()
        return 0
    return tail(args.topic, args.from_now)


if __name__ == "__main__":
    sys.exit(main())
