# asama1_seslestirici, detached from any editor session (on_kayit_karar_kurali.md §2-§6, PLAN.md §4):
# wait for the time-correct note rolls -> disk check -> speed test -> training (gate inside) -> measurement set ->
# measures -> listening clips and page. Every step resumes / skips finished work, so the script can simply be started
# again after a stop. Console of each step -> konsol/<step>.log, progress -> uretim.log. Start from the project root:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\iki_asamali_zincir\asama1_seslestirici\kod\calistir.ps1'
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")
Set-Location $root
$exp = "experiments\iki_asamali_zincir\asama1_seslestirici"
$ace = "tools\acestep_env\Scripts\python.exe"
$proj = (Get-Command python).Source
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-RunLog($text) {
    for ($i = 0; $i -lt 10; $i++) {
        try { Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 -ErrorAction Stop; return }
        catch { Start-Sleep 2 }
    }
}

function Invoke-Step($name, $python, [string[]]$stepArgs) {
    $log = "$exp\konsol\$name.log"
    $line = "`"$python`" -X utf8 " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -eq 3) {
        Write-RunLog "calistir: step $name stopped by the pre-registered short-run gate (§3), see $log"
        exit 0
    }
    if ($LASTEXITCODE -ne 0) {
        Write-RunLog "calistir: step $name FAILED (exit $LASTEXITCODE), see $log"
        exit 1
    }
}

# time-correct note rolls (nota_rulosu.py, 4 shards started separately): wait until every train/validation roll exists
$need = (Import-Csv "data\manifests\tracks.csv" | Where-Object { ($_.split -eq "train" -or $_.split -eq "validation") -and -not $_.exclude_reason }).Count
while ($true) {
    $have = (Get-ChildItem "data\cache\basic_pitch_roll_25fps_v2" -Recurse -Filter "*.npy" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "*.tmp.npy" }).Count
    if ($have -ge $need) { break }
    if (-not (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*nota_rulosu.py*" })) {
        Write-RunLog "calistir: note rolls incomplete ($have/$need) and no nota_rulosu.py is running -> stop"
        exit 1
    }
    Start-Sleep 60
}
Write-RunLog "calistir: note rolls ready ($have/$need)"

$free = (Get-PSDrive C).Free / 1GB
if ($free -lt 30) {
    Write-RunLog ("calistir: only {0:N1} GB free on C: (PLAN §6 needs >= 30) -> stop" -f $free)
    exit 1
}
Write-RunLog ("calistir: {0:N1} GB free on C:" -f $free)

if (-not (Test-Path "$exp\hiz_testi.json")) { Invoke-Step "hiz_testi" $ace @("$exp\kod\egit.py", "--hiz-testi") }
Invoke-Step "egit" $ace @("$exp\kod\egit.py")
Write-RunLog "calistir: training finished -> measurement set (§6)"

Invoke-Step "uret_olcum" $ace @("$exp\kod\uret.py", "--asama", "olcum")
Invoke-Step "olc" $ace @("$exp\kod\olc.py")
Invoke-Step "melodi_olc" $proj @("$exp\kod\melodi_olc.py")
Invoke-Step "olc_tablo" $ace @("$exp\kod\olc.py", "--tablo")

Invoke-Step "uret_dinleme" $ace @("$exp\kod\uret.py", "--asama", "dinleme")
Invoke-Step "sifirdan_dinleme" $proj @("$exp\kod\sifirdan_uret.py")
Invoke-Step "dinleme_sayfasi" $proj @("$exp\kod\dinleme_sayfasi.py")
Write-RunLog "calistir: listening page ready: python src/eval/listening_server.py --page $exp\dinleme\sayfa --out $exp\dinleme\puanlar_zeynep.csv --port 8608"
