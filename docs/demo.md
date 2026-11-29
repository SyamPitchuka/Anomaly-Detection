# Live demo

The demo replays a recorded trace (SMD) through the real pipeline: replay -> Kafka -> Spark scoring -> alerts -> incidents -> dashboard.
One machine (`machine-1-5`, 26 Jan 2026 07:50 UTC) goes wrong in a fleet of five; you watch the alert, the incident and the
metrics that explain it appear.

## Run it

Needs Docker Desktop and the venv from `tools\setup_windows.ps1`. All commands run from the repo root in PowerShell.

**Once per laptop** (picks the fault and cuts the data slices; `-Train` trains the models if `models\` is empty, about 10 min):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-ml.txt
powershell -ExecutionPolicy Bypass -File tools\run_demo.ps1 -Step prepare -Train
```

**Each time:**

1. Warm up (about 3 to 5 min, before the audience arrives). It starts Kafka and Spark, primes the models with 24 h of history, and opens the four terminal panes and the dashboard at http://localhost:8501:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\run_demo.ps1 -Step warm
   ```

2. Go (about 2 min). It replays the fault and prints `PASS` when the alert and the incident have appeared:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\run_demo.ps1 -Step go
   ```

3. Stop everything when finished:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\run_demo.ps1 -Step stop
   ```

`powershell -ExecutionPolicy Bypass -File tools\run_demo.ps1` with no step does warm and go in one go (about 8 min).
If something fails, run `-Step stop` and start again; logs are in `data\demo\logs`.

## What the results mean

![The four terminal panes after a run](images/demo_terminal.png)

| Section | You see | It means |
| --- | --- | --- |
| **1 PRODUCER** (top left) | `13 records/s (total 976)` | `replay.py` sends the trace into Kafka topic `telemetry.smd`: five machines, one record per machine per minute, 38 metrics each. This is the only simulated part. |
| **2 SPARK** (top right) | `batch 4: input rows 380, windows scored 80 (test 80, anomalies 5), duration 24277 ms, state rows 5` | One micro-batch of the scoring job: records read, 5-minute windows scored, windows flagged as anomalous. `duration` is how long the batch took, which sets how late an alert is. `state rows 5` is one state per machine. |
| **3 ALERTS** (bottom left) | `ALERT machine-1-5 window 2026-01-26 07:55-08:00Z ae_score 4260.0231 top metrics: m01 m03 m00` | The autoencoder flagged this 5-minute window. `ae_score` is its reconstruction error (about 0.1 when normal). `top metrics` are the three metrics with the largest error, the likely culprits. One line per flagged window, from the `anomalies` topic. |
| **4 INCIDENTS** (bottom right) | `INCIDENT machine-1-5_202601260750 07:50-08:15Z 5 windows max_score 4260.0 top metrics: m00 m01 m03` | Alerts on one machine less than 10 minutes apart are grouped into one incident, so five alerts become one page. The id is the machine plus the start time. It appears once the machine has been quiet for 10 minutes of event time, so it comes after the last alert. |

![The dashboard for machine-1-5](images/demo_dashboard.png)

| Dashboard | It means |
| --- | --- |
| **Source, Machine** | The Machine dropdown has "All machines" (the whole fleet) or one machine. The counters, chart and incidents table follow it. |
| **Windows scored / Anomalous windows / Incidents** | `machine-1-5`: 41 / 5 / 1. All five machines: 205 / 5 / 1. Only the live part is counted; the warm-up is hidden. |
| **Score chart** | One machine: `tier1_score`, `tier2_score` and `ae_score` on a log-style axis, with a red band where the alarm is on. All three rise at the fault, but only the autoencoder raises the alarm. All machines: one `ae_score` line per machine, with red points at the anomalies. |
| **Incidents table** | The grouped incidents for the selected machine. |

The alarm is the autoencoder only (`is_anomaly = ae_flag`); the other two scores are shown as context.
