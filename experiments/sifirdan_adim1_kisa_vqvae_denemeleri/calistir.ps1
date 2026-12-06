# Adım 1: üç kısa VQ-VAE eğitimi ve her birinin seviye merdiveni ölçümü, sırayla.
foreach ($name in "vqvae_kisa_taban_veri2635", "vqvae_kisa_seviye_birakma", "vqvae_kisa_seviye_birakma_kroma") {
    python src/train/train_vqvae.py --config experiments/$name/config.yaml *> experiments/$name/konsol_cikti.txt
    python src/eval/vqvae_level_ladder.py --checkpoint experiments/$name/checkpoints/best.pt *> experiments/$name/seviye_merdiveni_konsol.txt
}
