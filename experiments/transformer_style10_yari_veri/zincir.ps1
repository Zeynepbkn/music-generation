# Runs the whole chain unattended (started detached, survives the Claude session):
#   1. half-data training  2. its 40-prompt diagnostics  3. audio comparison with transformer_style10
#   4. decision (src/eval/learning_curve_decision.py)  5. if the gap is small: Ç9 (dropout 0.2) training + diagnostics
# Progress: experiments/transformer_style10_yari_veri/zincir.log ; each training also writes its own train.log.
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$log = "experiments/transformer_style10_yari_veri/zincir.log"

function Note($text) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $text" | Add-Content -Encoding utf8 $log }

function Run($name, $command, [int[]]$ok = @(0)) {
    Note "START $name"
    cmd /c "$command >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    if ($ok -notcontains $code) { Note "FAILED $name (exit $code); chain stopped"; exit 1 }
    Note "DONE $name (exit $code)"
    return $code
}

$half = "experiments/transformer_style10_yari_veri"
$drop = "experiments/transformer_style10_dropout02"
$full = "experiments/transformer_style10"
$audio = "sampling/cfg3_temp1_topk250/audio.csv"

Note "chain started"
Run "1 half-data training" "python src/train/train_transformer.py --config $half/config.yaml" | Out-Null
Run "2 half-data diagnostics" "python src/eval/transformer_diagnostics.py --checkpoint $half/checkpoints/best.pt --out-dir $half/diagnostics/kesit4" | Out-Null
Run "3 audio comparison" "python src/eval/compare_transformer_audio.py --a $full/diagnostics/kesit4/$audio --b $half/diagnostics/kesit4/$audio --names style10 yari_veri --out results/transformer_audio_kesit4_style10_vs_yari_veri.json" | Out-Null
$verdict = Run "4 decision" "python src/eval/learning_curve_decision.py --full $full --part $half --audio results/transformer_audio_kesit4_style10_vs_yari_veri.json --out $half/karar.json" @(0, 3)
if ($verdict -eq 3) { Note "VERDICT data_matters: more data is worth collecting; Ç9 not started"; exit 0 }

Note "VERDICT small_gap: starting Ç9 (dropout 0.2) on the current data"
Run "5 dropout 0.2 training" "python src/train/train_transformer.py --config $drop/config.yaml" | Out-Null
Run "6 dropout 0.2 diagnostics" "python src/eval/transformer_diagnostics.py --checkpoint $drop/checkpoints/best.pt --out-dir $drop/diagnostics/kesit4" | Out-Null
Run "7 audio comparison" "python src/eval/compare_transformer_audio.py --a $full/diagnostics/kesit4/$audio --b $drop/diagnostics/kesit4/$audio --names style10 dropout02 --out results/transformer_audio_kesit4_style10_vs_dropout02.json" | Out-Null
Note "chain finished"
