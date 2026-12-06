# Hybrid pilot, detached from any editor session: latents (step 3) -> DiT training with the short-run gate (step 4).
# Finished steps are skipped (both scripts resume). Console of each step -> experiments/hibrit_gizil_pilotu/konsol/<step>.log,
# progress -> experiments/hibrit_gizil_pilotu/uretim.log. Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\hibrit_gizil_pilotu\kod\calistir.ps1'
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\hibrit_gizil_pilotu"
$ace = "tools\acestep_env\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-PilotLog($text) { Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 }

function Invoke-Step($name, [string[]]$stepArgs) {
    $log = "$exp\konsol\$name.log"
    $line = "`"$ace`" " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -eq 3) {
        Write-PilotLog "calistir: step $name stopped by the pre-registered short-run gate, see $log"
        exit 0
    }
    if ($LASTEXITCODE -ne 0) {
        Write-PilotLog "calistir: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

if (-not (Test-Path "data\cache\ace_vae_latents\istatistik.json")) { Invoke-Step "gizil_cikar" @("$exp\kod\gizil_cikar.py") }
Invoke-Step "egit" @("$exp\kod\egit.py")
Write-PilotLog "calistir: training finished; next: uret.py / olc.py / dinleme (step 5-6)"
