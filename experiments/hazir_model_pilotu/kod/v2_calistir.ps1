# LoRA v2 (v2/on_kayit_v2.md), detached from any editor session:
#   training with early stopping -> candidates on the ranking prompts -> automatic measures and choice ->
#   chosen candidates on the final prompts -> listening page -> listening server (port 8604).
# v2_hazirla.py must be done. Finished steps are skipped; stops at the first failing step. Each step's console goes to
# experiments/hazir_model_pilotu/konsol/v2_<step>.log, progress to v2/uretim_v2.log. Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\hazir_model_pilotu\kod\v2_calistir.ps1'
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\hazir_model_pilotu"
$v2 = "$exp\v2"
$ace = "tools\acestep_env\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-V2Log($text) { Add-Content "$v2\uretim_v2.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 }

function Invoke-Step($name, $exe, [string[]]$stepArgs) {
    $log = "$exp\konsol\v2_$name.log"
    $line = "`"$exe`" " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-V2Log "v2_calistir: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

$ErrorActionPreference = "Continue"
if (-not (Test-Path "$v2\lora\erken_durdurma.json")) { Invoke-Step "egit" $ace @("$exp\kod\v2_egit.py") }
Invoke-Step "aday_siralama" $ace @("$exp\kod\v2_aday_uret.py", "--asama", "siralama")
if (-not (Test-Path "$v2\olcumler\siralama.json")) { Invoke-Step "olc" $ace @("$exp\kod\v2_olc.py") }
$chosen = (Get-Content "$v2\olcumler\siralama.json" -Raw | ConvertFrom-Json).chosen
if (-not $chosen -or $chosen.Count -eq 0) {
    Write-V2Log "v2_calistir: no candidate chosen, no listening (pre-registered closure); see v2/olcumler/siralama.json"
    exit 0
}
Invoke-Step "aday_son" $ace @("$exp\kod\v2_aday_uret.py", "--asama", "son")
Invoke-Step "dinleme_sayfasi" "python" @("$exp\kod\v2_dinleme_sayfasi.py")
Start-Process -FilePath python -WindowStyle Hidden -ArgumentList "src/eval/listening_server.py", "--page", "$v2/dinleme/sayfa", "--out", "$v2/dinleme/puanlar_zeynep.csv", "--port", "8604" -RedirectStandardOutput "$exp\konsol\v2_sunucu.log" -RedirectStandardError "$exp\konsol\v2_sunucu.err"
Write-V2Log "v2_calistir: all steps done; listening page ready at http://localhost:8604/"
