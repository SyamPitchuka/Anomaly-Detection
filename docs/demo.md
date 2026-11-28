# Live demo runbook

Goal: show the pipeline **working**, live or as a screen recording. No slides. One machine in a small fleet goes
wrong; the audience watches the telemetry flow through Kafka and Spark, the alert appear, the alerts grouped into one
incident, and the metrics named that explain it.

```
replay.py ──> Kafka telemetry.smd ──> Spark score_job ──> Kafka anomalies ──> (alerts)
 (producer)                          (windows + models)  └> data/scores ──> group.py ──> incidents ──> dashboard
```

## What is shown

Fault: **machine-1-5**, 26 Jan 2026 07:50 UTC (SMD test data), a labelled 22-minute anomaly. It was chosen by
`tools/demo_select.py rank` among all 327 labelled faults because (a) the autoencoder flags all 5 of its windows,
(b) the top-3 metrics it reports are labelled fault metrics (`m00 m01 m03`, the labelled set contains `m00`-`m03`),
(c) the machine raised no false alarm in the 24 h before. Fleet: machine-1-5 plus four machines with no alarm in the
whole period (`machine-1-3`, `machine-1-4`, `machine-1-8`, `machine-2-1`), so the audience sees one machine turn red
while the others stay quiet.

Everything is the real code path: `src/producer/replay.py`, `src/streaming/score_job.py` (autoencoder, KMeans, PCA and
Tier 1 scores, models loaded once), `src/incidents/group.py --stream`, `src/dashboard/app.py`. The data is a replayed
trace, not a live data center; say so at the start.

## Before the demo (once per laptop)

Needs Docker Desktop, the venv from `tools\setup_windows.ps1`, and `pip install -r requirements-ml.txt` (torch).

```powershell
powershell -ExecutionPolicy Bypass -File tools\demo.ps1 -Step prepare -Train   # trains the models if missing (~10 min), picks the fault, cuts the slices
```

`-Train` is only needed when `models\` is empty. `prepare` prints the ranked candidates (`data\demo\candidates.json`)
and writes `data\demo\warmup` and `data\demo\live` (a few thousand records). To use another fault, for example the
third candidate: `tools\demo.ps1 -Step prepare -Candidate 3`.

## Running it

```powershell
powershell -ExecutionPolicy Bypass -File tools\demo.ps1          # about 8 minutes end to end
powershell -ExecutionPolicy Bypass -File tools\demo.ps1 -Step stop
```

The script starts Kafka and empties the topics, starts the Spark job, replays 24 h of history at full speed
(**warm-up**: the models need the machine's last 24 windows and 288 scores; the warm-up output is set aside so it never
shows), opens a Windows Terminal with four panes and the dashboard at http://localhost:8501, counts down, and replays
the **live** part (2 h normal, the fault, 90 min after) at x150.

| Pane | Shows | What to say |
| --- | --- | --- |
| 1 PRODUCER (top left) | `replay.py` records/s | "A trace replayed into Kafka, 5 machines, 38 metrics each, one record per machine per minute." |
| 2 SPARK (top right) | one line per micro-batch: input rows, windows scored, anomalies | "Structured Streaming builds 5-minute windows per machine and scores them with the four detectors." |
| 3 ALERTS (bottom left) | the `anomalies` topic as a consumer sees it | "Every anomalous window is published to Kafka, with the 3 metrics that explain it." |
| 4 INCIDENTS (bottom right) | one line per incident | "Alerts of one machine closer than 10 minutes are one incident, so on-call gets one page, not five." |
| Dashboard (browser) | score lines per detector (log scale), red bands, incident table | "Same data for people: machine-1-5 turns red, the others stay quiet." |

Only machine-1-5's score is drawn; use the sidebar to flip to a quiet machine (`machine-1-3`) to show it stays flat.

## Talk track (live part)

| Time after "LIVE" (measured, i5 laptop, 2 runs) | What happens | Say |
| --- | --- | --- |
| 0 s | producer starts, panes fill | "Normal operation. Nothing red, all scores low." |
| 0-50 s | micro-batches in pane 2 (about 25-45 s each on this laptop) | "Spark scores in micro-batches: 5-minute windows per machine, four detectors, models loaded once." |
| fault data is sent at about +50 s; first alert at +98 s and +122 s | pane 3 prints `ALERT machine-1-5 ... top metrics: m01 m00 m03`, the dashboard band turns red | "The autoencoder's reconstruction error jumps by three orders of magnitude, and the metrics it blames are `m00`-`m03`, the ones the SMD authors labelled for this fault." |
| incident at +166 s (run 3) | pane 4 prints `INCIDENT machine-1-5_202601260750 ... 5 windows` | "Five alerts, one incident. It closes once no new alert arrives for 10 minutes of event time, so on-call gets one page, not five." |

The whole `tools\demo.ps1` run takes about 8 minutes: Docker/Kafka and Spark start (1-3 min), warm-up (about 70-90 s),
30 s for the incident job to start, then the live part (about 3 min). Cut everything before "LIVE" from the video.

Honest points to volunteer if asked: Tier 1 alone would have raised 215 false alarms per machine per day, which is why
the alarm is the autoencoder only (E1); on this Windows laptop each micro-batch pays a Python-worker start (see
`docs/results/e2e_latency_notes.md`), so the alert shows up 45-70 s after the fault's records are sent here, against 11.5 s p50 / 13.5 s p95 total at 100x on the
Linux VM (`docs/results/e2e_latency.md`); the scale-out and fault-tolerance numbers (E2, E3) were measured on the
cluster, not on this laptop.

## Recording the video

* Windows Game Bar (`Win+G`, record) or OBS, 1080p, record the whole screen, terminal font 16 pt or larger.
* Start recording, run `tools\demo.ps1`, **cut the set-up** (Docker, Spark start, warm-up take a few minutes) and keep
  from the moment the four panes and the dashboard are on screen.
* Add the title card and two or three captions in any editor: "replayed trace", "alert + explanation", "one incident".
* Keep one clean take as the fallback for a live presentation.

## If something goes wrong

| Symptom | Fix |
| --- | --- |
| `Kafka did not become ready` | Docker Desktop is still starting; wait for the whale icon to stop animating, run again. |
| Spark: winutils / HADOOP_HOME / "Python worker failed to connect" | `tools\setup_windows.ps1`; the script sets `PYSPARK_PYTHON` to the venv itself. |
| Dashboard shows no windows yet | The first scored windows appear after the first live micro-batch; it refreshes every 3 s. |
| Port 8501 busy | `tools\demo.ps1 -Step stop`, or close the old Streamlit. |
| Out of memory on a small laptop | the job uses `local[2]` and one shuffle partition on purpose; close other apps; do not raise `--master`. |
| Anything else | `tools\demo.ps1 -Step stop`, then run again; logs are in `data\demo\logs`. |

## Manual version (type the commands, one terminal each)

Use this if you want the audience to see the commands. Run each in its own PowerShell from the repo root, venv activated,
after `tools\demo.ps1 -Step prepare`. The warm-up has to go through before the live part:

```powershell
docker compose -f infra/docker-compose.yml up -d ; python tools/demo_kafka.py reset
python src/streaming/score_job.py --input kafka --reset --tier1 v1 --master "local[2]" --shuffle-partitions 1   # T1
python src/producer/replay.py --source smd --speedup 0 --root data/demo/warmup                                   # T2, warm-up
python tools/demo_kafka.py tail anomalies --from-now                                                             # T3
python src/incidents/group.py --source smd --stream --root data/demo/view                                        # T4
$env:SPARK_DATA_ROOT = "data/demo/view"; streamlit run src/dashboard/app.py                                      # T5
python src/producer/replay.py --source smd --speedup 150 --root data/demo/live                                   # T2, live
```

`data/demo/view/data/scores` must be a junction to `data/scores_stream` (the script creates it), and the warm-up files in
`data/scores_stream/source=smd` have to be moved away before starting the incident job; `tools\demo.ps1` does both.

## Files

| File | Role |
| --- | --- |
| `tools/demo.ps1` | one-command run, `-Step prepare / run / stop / status` |
| `tools/demo_select.py` | `rank` the labelled faults, `slice` the chosen one into `data/demo/warmup` and `live` |
| `tools/demo_kafka.py` | `reset` the topics, `tail` a topic as readable lines, `incidents` watcher |
| `src/dashboard/app.py`, `data.py` | optional demo settings: `SPARK_DATA_ROOT`, `SPARK_DEMO_MACHINE`, `SPARK_REFRESH_SECONDS` |
| `tests/test_demo_select.py`, `tests/test_demo_kafka.py` | fixtures for the two Python helpers |
