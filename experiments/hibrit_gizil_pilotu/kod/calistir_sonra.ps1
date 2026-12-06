# Hybrid pilot, steps 5-6 after training, detached: waits until calistir.ps1 writes "training finished" to
# uretim.log (stops if that chain failed or the short-run gate stopped it), then
#   uret.py --asama kontrol -> olc.py (§5 E1) -> [only if E1 allows the listening] uret.py --asama dinleme
#   -> sifirdan_uret.py -> dinleme_sayfasi.py
# Console of each step -> experiments/hibrit_gizil_pilotu/konsol/<step>.log. Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\hibrit_gizil_pilotu\kod\calistir_sonra.ps1'
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\hibrit_gizil_pilotu"
$ace = "tools\acestep_env\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-PilotLog($text) { Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 }

function Invoke-Step($name, $python, [string[]]$stepArgs) {
    $log = "$exp\konsol\$name.log"
    $line = "`"$python`" " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-PilotLog "calistir_sonra: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

Write-PilotLog "calistir_sonra: waiting for training to finish"
$start = (Get-Content "$exp\uretim.log" -Encoding utf8).Count  # only lines written after this start count
while ($true) {
    $text = (Get-Content "$exp\uretim.log" -Encoding utf8 | Select-Object -Skip $start) -join "`n"
    if ($text -match "calistir: training finished") { break }
    if ($text -match "calistir: step \S+ (FAILED|stopped by the pre-registered short-run gate)") {
        Write-PilotLog "calistir_sonra: training chain did not finish ($($Matches[0])); steps 5-6 not run"
        exit 0
    }
    Start-Sleep -Seconds 300
}

Invoke-Step "uret_kontrol" $ace @("$exp\kod\uret.py", "--asama", "kontrol")
Invoke-Step "olc" $ace @("$exp\kod\olc.py")
$check = Get-Content "$exp\olcumler\kontrol.json" -Raw -Encoding utf8 | ConvertFrom-Json
if (-not $check.listening) {
    Write-PilotLog "calistir_sonra: §5 decision '$($check.decision)', listening clips not made"
    exit 0
}
Invoke-Step "uret_dinleme" $ace @("$exp\kod\uret.py", "--asama", "dinleme")
Invoke-Step "sifirdan_uret" "python" @("$exp\kod\sifirdan_uret.py")
Invoke-Step "dinleme_sayfasi" "python" @("$exp\kod\dinleme_sayfasi.py")
Write-PilotLog "calistir_sonra: listening page ready: python src/eval/listening_server.py --page $exp\dinleme\sayfa --out $exp\dinleme\puanlar_zeynep.csv --port 8606"
