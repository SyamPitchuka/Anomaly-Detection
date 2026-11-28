<#
.SYNOPSIS
  One-command live demo of the SPARK pipeline: replay -> Kafka -> Spark scoring -> alerts -> incidents -> dashboard.

.DESCRIPTION
  Run from the repo root in PowerShell (Docker Desktop installed, models trained, see docs/demo.md):
    powershell -ExecutionPolicy Bypass -File tools\demo.ps1 -Step prepare   # once: pick the fault, cut the slices
    powershell -ExecutionPolicy Bypass -File tools\demo.ps1                 # the demo (same as -Step run)
    powershell -ExecutionPolicy Bypass -File tools\demo.ps1 -Step stop      # stop everything the demo started
    powershell -ExecutionPolicy Bypass -File tools\demo.ps1 -Step status    # what is running

  run: starts Kafka (Docker), empties the topics, starts the Spark scoring job, replays the 24 h warm-up at full
  speed (history for the models; its output is set aside), then opens a 4-pane Windows Terminal (producer, Spark,
  alerts topic, incidents) and the dashboard, and replays the live part (the fault) at -Speedup.
  Everything the demo starts is logged under data/demo/logs and recorded in data/demo/pids.json.
#>
param(
    [ValidateSet("run", "prepare", "stop", "status")][string]$Step = "run",
    [int]$Candidate = 1,
    [double]$Speedup = 150,
    [int]$Fleet = 4,
    [switch]$Train,
    [switch]$NoPanes,
    [switch]$NoBrowser,
    [string]$Pane = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Demo = Join-Path $Root "data\demo"
$Logs = Join-Path $Demo "logs"
$View = Join-Path $Demo "view"
$PidFile = Join-Path $Demo "pids.json"
$ScoreLog = Join-Path $Logs "score.log"
$ReplayLog = Join-Path $Logs "replay-live.log"
$Dash = "http://localhost:8501"

# Run a native command quietly and return its exit code (PowerShell 5.1 turns native stderr into errors otherwise).
function Run-Quiet([scriptblock]$Block) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $Block *> $null; return $LASTEXITCODE } finally { $ErrorActionPreference = $old }
}

function Say([string]$text, [string]$color = "Cyan") { Write-Host $text -ForegroundColor $color }
function Fail([string]$text) { Write-Host "FAIL $text" -ForegroundColor Red; exit 1 }

# ---- panes: each Windows Terminal pane runs this script with -Pane <name> and only shows one thing -------------
if ($Pane) {
    $titles = @{ producer = "1  PRODUCER  replay.py -> Kafka telemetry.smd"; spark = "2  SPARK  score_job micro-batches";
                 alerts = "3  KAFKA  topic anomalies"; incidents = "4  INCIDENTS  grouped alerts" }
    $Host.UI.RawUI.WindowTitle = $titles[$Pane]
    Say $titles[$Pane] "Yellow"
    switch ($Pane) {
        "producer"  { Get-Content $ReplayLog -Wait }
        "spark"     { Get-Content $ScoreLog -Wait | Where-Object { $_ -match "^batch|score_job started" } }
        "alerts"    { & $Py tools/demo_kafka.py tail anomalies --from-now }
        "incidents" { & $Py tools/demo_kafka.py incidents }
    }
    exit 0
}

# ---- environment shared by every process the demo starts --------------------------------------------------------
$env:PYSPARK_PYTHON = $Py
$env:PYSPARK_DRIVER_PYTHON = $Py
$env:HADOOP_HOME = Join-Path $env:USERPROFILE "hadoop"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONUNBUFFERED = "1"

function Stop-Demo {
    if (Test-Path $PidFile) {
        $pids = Get-Content $PidFile | ConvertFrom-Json
        foreach ($p in $pids.PSObject.Properties) {
            Run-Quiet { taskkill /T /F /PID $p.Value } | Out-Null
        }
        Remove-Item $PidFile -Force
        # the four terminal panes run this script with -Pane <name>; they are not in the pid file
        Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
            Where-Object { $_.CommandLine -match "demo\.ps1`"? -Pane \w+" -and $_.ProcessId -ne $PID } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Say "stopped the processes started by the demo" "Green"
    } else {
        Say "nothing recorded as running" "DarkGray"
    }
}

function Start-Bg([string]$name, [string]$exe, [string[]]$argList) {
    New-Item -ItemType Directory -Force $Logs | Out-Null
    $proc = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $Root -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Logs "$name.log") -RedirectStandardError (Join-Path $Logs "$name.err")
    $pids = @{}
    if (Test-Path $PidFile) { (Get-Content $PidFile | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $pids[$_.Name] = $_.Value } }
    $pids[$name] = $proc.Id
    $pids | ConvertTo-Json | Set-Content $PidFile
    return $proc
}

function Wait-Until([scriptblock]$Condition, [int]$TimeoutSec, [string]$What) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while (-not (& $Condition)) {
        if ((Get-Date) -gt $deadline) { Fail "timed out waiting for $What (see data\demo\logs)" }
        Start-Sleep -Milliseconds 500
    }
}

function Test-Models {
    $need = @("models\ae_smd\model.pt", "models\kmeans_smd", "models\pca_smd", "models\tier1_smd\baselines_v1.parquet")
    return -not ($need | Where-Object { -not (Test-Path (Join-Path $Root $_)) })
}

function Seconds-Since($t) { return [int]((Get-Date) - $t).TotalSeconds }

# ---- status / stop ---------------------------------------------------------------------------------------------
if ($Step -eq "stop") { Stop-Demo; exit 0 }
if ($Step -eq "status") {
    if (Test-Path $PidFile) { Get-Content $PidFile } else { Say "no demo processes recorded" "DarkGray" }
    if (Test-Path $ScoreLog) { Say "last score_job lines:"; Get-Content $ScoreLog -Tail 3 }
    exit 0
}

# ---- prepare ---------------------------------------------------------------------------------------------------
if (-not (Test-Path $Py)) { Fail "no .venv; run tools\setup_windows.ps1 first" }
if ((Run-Quiet { & $Py -c "import torch" }) -ne 0) { Fail "torch missing; run: .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt" }
if (-not (Test-Path $env:HADOOP_HOME)) { Fail "HADOOP_HOME $env:HADOOP_HOME missing; run tools\setup_windows.ps1" }

if ($Step -eq "prepare") {
    if (-not (Test-Models)) {
        if (-not $Train) {
            Fail "models missing under models\. Re-run with -Train (about 10 min) or run: python src/detection/autoencoder.py ; python src/detection/tier1_zscore.py ; python src/detection/baselines.py --recenter 24"
        }
        Say "training the models offline (autoencoder, Tier 1, KMeans + PCA) ..."
        & $Py src/detection/autoencoder.py; if ($LASTEXITCODE) { Fail "autoencoder training" }
        & $Py src/detection/tier1_zscore.py; if ($LASTEXITCODE) { Fail "tier1" }
        & $Py src/detection/baselines.py --recenter 24; if ($LASTEXITCODE) { Fail "baselines" }
    }
    & $Py tools/demo_select.py rank --top 10; if ($LASTEXITCODE) { Fail "rank" }
    & $Py tools/demo_select.py slice --pick $Candidate --fleet $Fleet --speedup $Speedup; if ($LASTEXITCODE) { Fail "slice" }
    Say "ready. Start the demo with: powershell -ExecutionPolicy Bypass -File tools\demo.ps1" "Green"
    exit 0
}

# ---- run -------------------------------------------------------------------------------------------------------
if (-not (Test-Models)) { Fail "models missing; run tools\demo.ps1 -Step prepare -Train" }
if (-not (Test-Path (Join-Path $Demo "pick.json"))) { Fail "no slices yet; run tools\demo.ps1 -Step prepare" }
$pick = Get-Content (Join-Path $Demo "pick.json") | ConvertFrom-Json
Say "DEMO: fault on $($pick.machine) at $($pick.fault_start) (fleet of $($pick.fleet.Count) machines), live replay x$($pick.speedup)" "Yellow"

Stop-Demo

# 1. Docker + Kafka, empty topics
if ((Run-Quiet { docker info }) -ne 0) {
    Say "starting Docker Desktop ..."
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    Wait-Until { (Run-Quiet { docker info }) -eq 0 } 240 "Docker engine"
}
Say "Kafka: starting the broker and emptying the topics"
Run-Quiet { docker compose -f infra/docker-compose.yml up -d } | Out-Null
$ok = $false
for ($i = 0; $i -lt 20 -and -not $ok; $i++) {
    if ((Run-Quiet { & $Py tools/demo_kafka.py reset }) -eq 0) { $ok = $true } else { Start-Sleep -Seconds 3 }
}
if (-not $ok) { Fail "Kafka did not become ready on localhost:9092" }

# 2. Clean output of earlier runs. The view root's scores folder is a junction onto the stream output.
if (Test-Path (Join-Path $View "data\scores")) { (Get-Item (Join-Path $View "data\scores")).Delete() }
foreach ($d in @($View, (Join-Path $Demo "warmup_out"), $Logs, "checkpoints\score", "data\scores_stream", "data\latency_stream")) {
    if (Test-Path $d) { Remove-Item $d -Recurse -Force }
}
New-Item -ItemType Directory -Force (Join-Path $Root "data\scores_stream\source=smd"), (Join-Path $View "data"), $Logs, (Join-Path $Demo "warmup_out") | Out-Null
New-Item -ItemType Junction -Path (Join-Path $View "data\scores") -Target (Join-Path $Root "data\scores_stream") | Out-Null
foreach ($f in @($ReplayLog, $ScoreLog)) { New-Item -ItemType File -Force $f | Out-Null }

# 3. Spark scoring job: one shuffle partition = one Python worker start per micro-batch on Windows
Say "Spark: starting score_job (loads the models once)"
Start-Bg "score" $Py @("src/streaming/score_job.py", "--input", "kafka", "--reset", "--tier1", "v1",
                       "--master", "local[2]", "--shuffle-partitions", "1") | Out-Null
Wait-Until { (Get-Content $ScoreLog -ErrorAction SilentlyContinue) -match "score_job started" } 300 "score_job to start"

# 4. Dashboard (reads the demo view root)
$env:SPARK_DATA_ROOT = $View
$env:SPARK_DEMO_MACHINE = $pick.machine
$env:SPARK_REFRESH_SECONDS = "3"
Start-Bg "dashboard" (Join-Path $Root ".venv\Scripts\streamlit.exe") @("run", "src/dashboard/app.py", "--server.headless", "true",
    "--server.port", "8501", "--browser.gatherUsageStats", "false") | Out-Null
Remove-Item Env:SPARK_DATA_ROOT, Env:SPARK_DEMO_MACHINE, Env:SPARK_REFRESH_SECONDS

# 5. Warm-up: 24 h of history at full speed so every machine has its window and score history
Say "Warm-up: replaying $($pick.warmup_records) records of history at full speed"
& $Py src/producer/replay.py --source smd --speedup 0 --root data/demo/warmup | Select-Object -Last 1
$warmStart = Get-Date
# The last complete warm-up window starts about 20 min before the end of the warm-up (10-minute watermark + 5-minute window).
$until = ([datetime]::Parse($pick.warmup_end, [Globalization.CultureInfo]::InvariantCulture, "AdjustToUniversal,AssumeUniversal")).AddMinutes(-20).ToString("yyyy-MM-ddTHH:mm:ssZ")
Wait-Until { (Run-Quiet { & $Py tools/demo_kafka.py scored --until $until }) -eq 0 } 600 "the warm-up to be scored"
Start-Sleep -Seconds 3   # let the batch finish writing before its files are moved
Say "Warm-up scored in $(Seconds-Since $warmStart) s; its output is set aside (the demo starts from the live part)"
Get-ChildItem (Join-Path $Root "data\scores_stream\source=smd\batch-*.parquet") | Move-Item -Destination (Join-Path $Demo "warmup_out")

# 6. Incident job (session windows over the scores), panes and browser
Start-Bg "incidents" $Py @("src/incidents/group.py", "--source", "smd", "--stream", "--root", "data/demo/view") | Out-Null
$incidentsUp = Get-Date
if (-not $NoPanes) {
    $self = "powershell -NoExit -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    $cmds = @{}
    foreach ($n in "producer", "spark", "alerts", "incidents") { $cmds[$n] = "$self -Pane $n" }
    if (Get-Command wt.exe -ErrorAction SilentlyContinue) {
        $layout = "-w new new-tab --title PRODUCER $($cmds.producer) ; split-pane -V --title SPARK $($cmds.spark) ; " +
                  "move-focus left ; split-pane -H --title ALERTS $($cmds.alerts) ; " +
                  "move-focus right ; split-pane -H --title INCIDENTS $($cmds.incidents)"
        Start-Process wt.exe -ArgumentList $layout
    } else {
        foreach ($n in "producer", "spark", "alerts", "incidents") { Start-Process powershell -ArgumentList "-NoExit -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Pane $n" }
    }
}
Wait-Until { (Invoke-WebRequest -Uri $Dash -UseBasicParsing -TimeoutSec 2 -ErrorAction SilentlyContinue).StatusCode -eq 200 } 90 "the dashboard"
if (-not $NoBrowser) { Start-Process $Dash }
Say "Waiting for the incident job to be ready ..."
Wait-Until { (Seconds-Since $incidentsUp) -ge 30 } 60 "the incident job"
foreach ($i in 5..1) { Write-Host -NoNewline "LIVE in $i  `r"; Start-Sleep -Seconds 1 }

# 7. Live part: the fault arrives about $pick.seconds_until_fault s after the start
$t0 = Get-Date
Say "LIVE: replaying $($pick.live_records) records at x$($pick.speedup); the fault starts at +$($pick.seconds_until_fault) s" "Yellow"
$rp = Start-Bg "replay-live" $Py @("src/producer/replay.py", "--source", "smd", "--speedup", "$($pick.speedup)", "--root", "data/demo/live")

function Alert-Batches { @(Get-Content $ScoreLog | Where-Object { $_ -match "anomalies ([1-9]\d*)\)" }).Count }
$alertsBefore = Alert-Batches   # the warm-up batch may contain alerts (start-up transients); count only new ones
$firstAlert = $false; $incident = $false
$deadline = (Get-Date).AddSeconds($pick.live_seconds + 400)
while ((Get-Date) -lt $deadline -and -not ($firstAlert -and $incident)) {
    Start-Sleep -Seconds 2
    if (-not $firstAlert -and (Alert-Batches) -gt $alertsBefore) {
        $firstAlert = $true; Say "[+$(Seconds-Since $t0) s] first alert on the anomalies topic" "Red"
    }
    if (-not $incident -and (Run-Quiet { & $Py tools/demo_kafka.py incidents --check }) -eq 0) {
        $incident = $true; Say "[+$(Seconds-Since $t0) s] incident written" "Red"
    }
}
if ($firstAlert -and $incident) { Say "PASS demo ran end to end: alert and incident for $($pick.machine)" "Green" }
else { Say "FAIL no alert/incident within the time limit; check data\demo\logs" "Red" }
Say "The dashboard keeps refreshing at $Dash. Stop everything with: powershell -ExecutionPolicy Bypass -File tools\demo.ps1 -Step stop"
