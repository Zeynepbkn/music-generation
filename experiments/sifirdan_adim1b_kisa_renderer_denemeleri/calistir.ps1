# Adım 1b: iki kısa VQ-VAE'nin token'ları, üç kısa renderer eğitimi, sonra kulak kontrolü kesitleri. Sırayla.
$here = "experiments/sifirdan_adim1b_kisa_renderer_denemeleri"
foreach ($vq in "vqvae_kisa_taban_veri2635", "vqvae_kisa_seviye_birakma_kroma") {
    python src/data/export_tokens.py --checkpoint experiments/$vq/checkpoints/best.pt --out-dir data/cache/tokens/$vq *> $here/token_cikarma_$vq.txt
}
foreach ($name in "renderer_kisa_taban_4seviye", "renderer_kisa_taban_0seviye", "renderer_kisa_aday_0seviye") {
    python src/train/train_renderer.py --config experiments/$name/config.yaml *> experiments/$name/konsol_cikti.txt
}
New-Item -ItemType Directory -Force $here/kulak_kontrolu | Out-Null
python src/eval/renderer_level_listening.py *> $here/kulak_kontrolu/konsol_cikti.txt
