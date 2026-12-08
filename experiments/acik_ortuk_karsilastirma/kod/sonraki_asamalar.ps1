# acik_ortuk_karsilastirma: the steps after the v2b training, detached (user decision, 7 Dec 2026: "otomatik devam et").
# Waits for "calistir: training finished" in uretim.log, then in order:
#   1. test_hazirla gizil (ACE env, GPU)   test-set latents  (on_kayit §3, read only)
#   2. test_hazirla rulo  (project env)    test-set Basic Pitch rolls
#   3. uret dinleme       (ACE env)        listening clips: gercek, seslestirici, zincir, v2b (30 groups)
#   4. sifirdan_uret dinleme (project env) listening clips: sifirdan
#   5. dinleme_sayfasi    (project env)    the two blind pages + answer key
#   6. uret olcum         (ACE env)        measurement clips, 297 test tracks
#   7. sifirdan_uret olcum (project env)
# Metrics (olc.py, nota_olc.py) are NOT run: on_kayit §6 computes them after the listening.
# Any failing step stops the chain. Console -> konsol/<step>.log, progress -> uretim.log.
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','experiments\acik_ortuk_karsilastirma\kod\sonraki_asamalar.ps1'
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $root
$exp = "experiments\acik_ortuk_karsilastirma"
$ace = "tools\acestep_env\Scripts\python.exe"
$py = "python"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force "$exp\konsol" | Out-Null

function Write-RunLog($text) { Add-Content "$exp\uretim.log" "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" -Encoding utf8 }

function Invoke-Step($name, $python, [string[]]$stepArgs) {
    $log = "$exp\konsol\$name.log"
    Write-RunLog "sonraki: $name start"
    $line = "`"$python`" " + (($stepArgs | ForEach-Object { "`"$_`"" }) -join " ")
    cmd /c "$line > `"$log`" 2>&1"
    if ($LASTEXITCODE -ne 0) {
        Write-RunLog "sonraki: step $name FAILED (exit $LASTEXITCODE), see $log; chain stopped"
        exit 1
    }
    Write-RunLog "sonraki: $name done"
}

Write-RunLog "sonraki: waiting for the v2b training to finish"
while (-not (Select-String -Path "$exp\uretim.log" -Pattern "calistir: training finished" -Quiet)) {
    $running = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'acik_ortuk_karsilastirma\\kod\\egit\.py' }
    if (-not $running) {
        Start-Sleep -Seconds 30  # calistir writes its last line after egit exits
        if (-not (Select-String -Path "$exp\uretim.log" -Pattern "calistir: training finished" -Quiet)) {
            Write-RunLog "sonraki: training process gone without 'training finished'; chain not started"
            exit 1
        }
        break
    }
    Start-Sleep -Seconds 60
}

Invoke-Step "test_gizil" $ace @("-X", "utf8", "$exp\kod\test_hazirla.py", "--asama", "gizil")
Invoke-Step "test_rulo" $py @("-X", "utf8", "$exp\kod\test_hazirla.py", "--asama", "rulo")
Invoke-Step "uret_dinleme" $ace @("-X", "utf8", "$exp\kod\uret.py", "--asama", "dinleme")
Invoke-Step "sifirdan_dinleme" $py @("-X", "utf8", "$exp\kod\sifirdan_uret.py", "--asama", "dinleme")
Invoke-Step "dinleme_sayfasi" $py @("-X", "utf8", "$exp\kod\dinleme_sayfasi.py")
Write-RunLog "sonraki: listening pages ready (dinleme/oturum1, oturum2)"
Invoke-Step "uret_olcum" $ace @("-X", "utf8", "$exp\kod\uret.py", "--asama", "olcum")
Invoke-Step "sifirdan_olcum" $py @("-X", "utf8", "$exp\kod\sifirdan_uret.py", "--asama", "olcum")
Write-RunLog "sonraki: all clips ready; metrics wait for the listening (on_kayit §6)"
