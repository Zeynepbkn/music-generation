# hibrit_v2_repa, detached from any editor session (on_kayit_karar_kurali.md §2-§5):
# wait for the note targets -> training (gate inside) -> measurement set -> measures + E1 -> listening clips and page.
# Every step resumes / skips finished work, so the script can simply be started again after a stop.
# Console of each step -> experiments/hibrit_v2_repa/konsol/<step>.log, progress -> experiments/hibrit_v2_repa/uretim.log.
# Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\hibrit_v2_repa\kod\calistir.ps1'
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\hibrit_v2_repa"
$ace = "tools\acestep_env\Scripts\python.exe"
$proj = (Get-Command python).Source
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-PilotLog($text) { Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 }

function Invoke-Step($name, $python, [string[]]$stepArgs) {
    $log = "$exp\konsol\$name.log"
    $line = "`"$python`" " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -eq 3) {
        Write-PilotLog "calistir: step $name stopped by the pre-registered short-run gate (§3), see $log"
        exit 0
    }
    if ($LASTEXITCODE -ne 0) {
        Write-PilotLog "calistir: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

# note targets (nota_hedefi.py, 4 shards started separately): wait until every train/validation roll exists
$need = (Import-Csv "data\manifests\tracks.csv" | Where-Object { ($_.split -eq "train" -or $_.split -eq "validation") -and -not $_.exclude_reason }).Count
while ($true) {
    $have = (Get-ChildItem "data\cache\basic_pitch_roll_25fps" -Recurse -Filter "*.npy" | Where-Object { $_.Name -notlike "*.tmp.npy" }).Count
    if ($have -ge $need) { break }
    if (-not (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*nota_hedefi.py*" })) {
        Write-PilotLog "calistir: note targets incomplete ($have/$need) and no nota_hedefi.py is running -> stop"
        exit 1
    }
    Start-Sleep 60
}
Write-PilotLog "calistir: note targets ready ($have/$need)"

if (-not (Test-Path "$exp\hiz_testi.json")) { Invoke-Step "hiz_testi" $ace @("$exp\kod\egit.py", "--hiz-testi") }
Invoke-Step "egit" $ace @("$exp\kod\egit.py")
Write-PilotLog "calistir: training finished -> measurement set (§4)"

Invoke-Step "uret_olcum" $ace @("$exp\kod\uret.py", "--asama", "olcum")
Invoke-Step "sifirdan_olcum" $proj @("$exp\kod\sifirdan_uret.py", "--asama", "olcum")
Invoke-Step "olc" $ace @("$exp\kod\olc.py")
Invoke-Step "melodi_olc" $proj @("$exp\kod\melodi_olc.py")
Invoke-Step "olc_tablo" $ace @("$exp\kod\olc.py", "--tablo")

$check = Get-Content "$exp\olcumler\kontrol.json" -Raw | ConvertFrom-Json
if (-not $check.listening) {
    Write-PilotLog "calistir: §4 decision '$($check.decision)' -> no listening; measures in $exp\olcumler\olcum_tablosu.md"
    exit 0
}
Invoke-Step "uret_dinleme" $ace @("$exp\kod\uret.py", "--asama", "dinleme")
Invoke-Step "sifirdan_dinleme" $proj @("$exp\kod\sifirdan_uret.py", "--asama", "dinleme")
Invoke-Step "dinleme_sayfasi" $proj @("$exp\kod\dinleme_sayfasi.py")
Write-PilotLog "calistir: listening page ready: python src/eval/listening_server.py --page $exp\dinleme\sayfa --out $exp\dinleme\puanlar_zeynep.csv --port 8607"
