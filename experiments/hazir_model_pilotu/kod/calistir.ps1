# Runs steps 3-7 of the pretrained-model pilot one after the other, detached from any editor session:
#   sifirdan generation -> LoRA preprocess + speed test + training -> ace_lora generation -> measures -> listening page.
# Steps 1 (hazirla.py) and 2 (ace_sifir) must be done. Stops at the first failing step; each step's console goes to
# experiments/hazir_model_pilotu/konsol/<step>.log, progress to uretim.log. Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\hazir_model_pilotu\kod\calistir.ps1'
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\hazir_model_pilotu"
$ace = "tools\acestep_env\Scripts\python.exe"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Invoke-Step($name, $exe, [string[]]$stepArgs) {
    $log = "$exp\konsol\$name.log"
    & $exe @stepArgs *> $log
    if ($LASTEXITCODE -ne 0) {
        Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') calistir: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

$ErrorActionPreference = "Continue"  # native stderr lines must not stop the chain; exit codes do
if (-not (Test-Path "$exp\kesitler\sifirdan\uretim.csv")) { Invoke-Step "sifirdan" "python" @("$exp\kod\sifirdan_uret.py") }
if (-not (Test-Path "$exp\lora\final")) { Invoke-Step "lora_egit" $ace @("$exp\kod\lora_egit.py") }
if (-not (Test-Path "$exp\kesitler\ace_lora\uretim.csv")) {
    Invoke-Step "ace_lora" $ace @("$exp\kod\acestep_uret.py", "--kosul", "ace_lora", "--lora", "$exp\lora\final")
}
Invoke-Step "olc" "python" @("$exp\kod\olc.py")
Invoke-Step "dinleme_sayfasi" "python" @("$exp\kod\dinleme_sayfasi.py")
Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') calistir: all steps done; listening page ready"
