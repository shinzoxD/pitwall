# Race-day live run from F1's own timing feed (needs a valid FastF1 F1 TV token: sign in first).
#   powershell -ExecutionPolicy Bypass -File v4\live_race.ps1 -Year 2026 -Event "Abu Dhabi" -Tag abudhabi2026
# Starts: (1) the FastF1 recorder, (2) live_runner with the production model (models/v11_live, its own
# Task B timing), (3) live_runner with the previous default (models/v9e3, lap-start timing) for comparison.
# Every forecast is saved with the time it was made (prospective record, written before each lap is run).
# Stop with: Stop-Process on the PIDs in <tag>_pids.txt
param([int]$Year = 2026, [string]$Event = "Abu Dhabi", [string]$Tag = "abudhabi2026", [int]$Every = 20)
$v4 = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $v4
$work = Join-Path (Split-Path -Parent (Split-Path -Parent $root)) "work"
$ff = Join-Path $work "fastf1-venv\Scripts\python.exe"
$py = Join-Path $work "pitwall-venv\Scripts\python.exe"
$dir = Join-Path $v4 "live_fastf1"
New-Item -ItemType Directory -Force $dir | Out-Null
$rec = Join-Path $dir "$Tag`_race.txt"
$pids = @()
$r = Start-Process $ff -ArgumentList "-m","fastf1.livetiming","save","`"$rec`"","--timeout","900","--auth-method","password" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardError (Join-Path $dir "$Tag`_recorder_err.log") -RedirectStandardOutput (Join-Path $dir "$Tag`_recorder_out.log") -PassThru
$pids += $r.Id
Start-Sleep 20
foreach ($m in @(@{name = "v11live"; dir = "models\v11_live"}, @{name = "v9e3"; dir = "models\v9e3"})) {
  $md = Join-Path $v4 $m.dir
  if (-not (Test-Path (Join-Path $md "next_lap\predictor.json"))) { continue }
  $a = @((Join-Path $v4 "live_runner.py"), "--fastf1", "`"$rec`"", "--year", "$Year", "--event", "`"$Event`"", "--every", "$Every",
         "--model", $md, "--out", (Join-Path $dir "$Tag`_snapshot_$($m.name).json"),
         "--save-forecasts", (Join-Path $dir "$Tag`_forecasts_$($m.name).parquet"))
  $p = Start-Process $py -ArgumentList $a -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $dir "$Tag`_runner_$($m.name).log") -RedirectStandardError (Join-Path $dir "$Tag`_runner_$($m.name)_err.log") -PassThru
  $pids += $p.Id
}
$pids | Out-File (Join-Path $dir "$Tag`_pids.txt") -Encoding utf8
"started recorder + runners: $($pids -join ', ')"
