# acik_ortuk_karsilastirma v2b, detached from any editor session (on_kayit_karar_kurali.md §2):
# speed test -> 24 h training (short-run gate inside, as hibrit_v2_repa). Listening and measures are separate steps,
# started only after §3-§8 of the pre-registration are final.
# Console -> experiments/acik_ortuk_karsilastirma/konsol/<step>.log, progress -> experiments/acik_ortuk_karsilastirma/uretim.log.
# Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\acik_ortuk_karsilastirma\kod\calistir.ps1'
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\acik_ortuk_karsilastirma"
$ace = "tools\acestep_env\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-RunLog($text) { Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 }

function Invoke-Step($name, $python, [string[]]$stepArgs) {
    $log = "$exp\konsol\$name.log"
    $line = "`"$python`" " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -eq 3) {
        Write-RunLog "calistir: step $name stopped by the pre-registered short-run gate, see $log"
        exit 0
    }
    if ($LASTEXITCODE -ne 0) {
        Write-RunLog "calistir: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

Write-RunLog "calistir: start (v2b, MIDI-REPA recipe)"
if (-not (Test-Path "$exp\hiz_testi.json")) { Invoke-Step "hiz_testi" $ace @("$exp\kod\egit.py", "--hiz-testi") }
Invoke-Step "egit" $ace @("$exp\kod\egit.py", "--kapi-adimi", "16000", "--kapi-durdurmaz")  # on_kayit §9: gate at v2's step
Write-RunLog "calistir: training finished"
