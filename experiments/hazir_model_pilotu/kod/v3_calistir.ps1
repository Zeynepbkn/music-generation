# LoRA v3 on every train track (v3/on_kayit_v3.md), detached from any editor session:
#   data chunks -> tensors -> training with early stopping -> v3 clips -> safety check -> listening page -> server (8605).
# Finished steps are skipped; stops at the first failing step. Each step's console goes to
# experiments/hazir_model_pilotu/konsol/v3_<step>.log, progress to v3/uretim_v3.log. Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\hazir_model_pilotu\kod\v3_calistir.ps1'
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\hazir_model_pilotu"
$v3 = "$exp\v3"
$ace = "tools\acestep_env\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-V3Log($text) { Add-Content "$v3\uretim_v3.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 }

function Invoke-Step($name, $exe, [string[]]$stepArgs) {
    $log = "$exp\konsol\v3_$name.log"
    $line = "`"$exe`" " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-V3Log "v3_calistir: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

Invoke-Step "veri" $ace @("$exp\kod\v3_veri.py")
if (-not (Test-Path "$v3\lora\erken_durdurma.json")) { Invoke-Step "egit" $ace @("$exp\kod\v3_egit.py") }
Invoke-Step "uret" $ace @("$exp\kod\v3_uret.py")
if (-not (Test-Path "$v3\olcumler\kontrol.json")) { Invoke-Step "olc" $ace @("$exp\kod\v3_olc.py") }
$safe = (Get-Content "$v3\olcumler\kontrol.json" -Raw | ConvertFrom-Json).safe
if (-not $safe) {
    Write-V3Log "v3_calistir: safety check failed, v3 bozulma, no listening (pre-registered); see v3/olcumler/kontrol.json"
    exit 0
}
Invoke-Step "dinleme_sayfasi" "python" @("$exp\kod\v3_dinleme_sayfasi.py")
Start-Process -FilePath python -WindowStyle Hidden -ArgumentList "src/eval/listening_server.py", "--page", "$v3/dinleme/sayfa", "--out", "$v3/dinleme/puanlar_zeynep.csv", "--port", "8605" -RedirectStandardOutput "$exp\konsol\v3_sunucu.log" -RedirectStandardError "$exp\konsol\v3_sunucu.err"
Write-V3Log "v3_calistir: all steps done; listening page ready at http://localhost:8605/"
