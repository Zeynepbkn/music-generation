# Evaluation metrics for the music-generation paper: literature verification (2026-12-08)

Every number below was read on a page opened on 2026-12-08: an arXiv HTML/ar5iv page, an ISMIR/Zenodo record,
an ITU page or PDF, or the Crossref API record for the DOI. Table and section numbers refer to the version that was
opened, which is usually the arXiv version. Check page/table numbers against the camera-ready before submitting.
"NOT verified" marks anything that was not confirmed.

Our values (from docs/makale_deneyler.md §4.22) are shown for comparison. Test set: 297 clips/system, 20 s.

---

## Part 1. Metric-by-metric paragraphs

### 1.1 FAD (Fréchet Audio Distance), VGGish embedding

- **Purpose / origin.** Kilgour et al. (Interspeech 2019) introduced FAD as a reference-free metric for *music
  enhancement*. It fits Gaussians to the embeddings of clean and evaluated audio and takes the Fréchet distance
  between them (Eq. 1). The embedding is VGGish (128-d, 1 s windows, 0.5 s hop). VGGish comes from Hershey et al.
  (ICASSP 2017), trained on YouTube data; the AudioSet ontology/data come from Gemmeke et al. (ICASSP 2017).
- **Human agreement in the original paper.** Kilgour §5.3: the correlation with human "worth" scores was FAD 0.52,
  SDR 0.39, cosine distance −0.15 and magnitude L2 −0.01. This came from 20 raters and about 69,300 pairwise
  comparisons on artificially distorted music (Magnatagatune, 16 kHz).
- **Sample size (relevant to our 297 clips).** Kilgour App. B: 100 clips are too few for a stable score. About
  300 clips (25 min) give "usable but less stable" results, and about 5,000 clips are ideal. Our 297 clips are at
  that "usable but less stable" level. Gui et al. (ICASSP 2024, §3.3) show that FAD is biased by sample size and
  propose FAD-∞ (extrapolation to N → ∞).
- **Who used it for the same purpose (generated vs real music):**
  - MusicGen (Copet et al., NeurIPS 2023), Table 1, MusicCaps: FAD_vgg 3.1 (300M), 3.4 (1.5B) and 3.8 (3.3B);
    Riffusion 14.8, Mousai 7.5, MusicLM 4.0, Noise2Music 2.1. In-domain test set, Table 5: 0.96 / 0.86 / 0.82.
  - MusicLDM (Chen et al., ICASSP 2024), Table 1, Audiostock (1,000 tracks, 16 kHz): FD_vgg 2.40 (MusicLDM),
    AudioLDM 3.08, Riffusion 10.77, MuBERT 19.04; best variant 1.68.
  - AudioLDM 2 (Liu et al., TASLP 2024), Table III, MusicCaps: FAD 3.13 (AudioLDM 2-Full), 4.47 (AudioLDM 2-MSD),
    4.89 (MusicGen-Medium reproduced). **GT-AudioMAE (ground truth passed through their own latent/codec) gives
    FAD 2.18.** This is the same idea as our "VAE ceiling".
  - Hawthorne et al. (ISMIR 2022), Table 1 (mean over datasets), note-conditioned synthesis: VGGish FAD
    1.00 (Base w/ Context), **Ground Truth Encoded 0.51**, Ground Truth Raw 0.00.
  - Kim et al. (ICASSP 2024), guitar synthesis, Table 1: VGGish FAD 4.27 (proposed, All) vs Ground Truth Raw 0.088.
  - Vinay & Lerch (ISMIR 2022), Table 1: DDSP 1.15, DiffWave 7.95, NSynth 4.06, low-pass anchor 1.50.
    Listeners, however, did not prefer DDSP over DiffWave (Wilcoxon p = 0.629).
- **Ours:** FAD-VGGish: v2b 1.336, synthesizer 2.274, chain 2.853, scratch 3.746, VAE ceiling 0.620, real
  half-vs-half floor 0.679.
- **Caveat for the paper.** VGGish FAD values depend on the reference set, N, clip length and sample rate. The
  numbers above come from MusicCaps, Audiostock, Slakh/MAESTRO, NSynth and other sets. They are **not** comparable
  to ours. Only the *pattern* is comparable: a codec/latent round-trip of real audio already has non-zero FAD
  (AudioLDM 2: 2.18; Hawthorne: 0.51; ours: 0.620).

### 1.2 FAD with LAION-CLAP (music_audioset_epoch_15_esc_90.14)

- **Embedding origin.** LAION-CLAP comes from Wu et al. (ICASSP 2023). The LAION-AI/CLAP README describes
  `music_audioset_epoch_15_esc_90.14.pt` as "trained on music + Audioset + LAION-Audio-630k", lists it "For music",
  and reports 90.14% ESC-50 / 71% GTZAN zero-shot. The loading example uses `amodel='HTSAT-base'`.
- **Why this checkpoint.**
  - Gui et al. (ICASSP 2024, Table 1, §4.4) tested VGGish, MS-CLAP, L-CLAP audio, **L-CLAP mus
    (= music_audioset_epoch_15_esc_90.14)**, MERT, CDPAM, EnCodec and DAC. The human ratings were 300 × 10 s
    excerpts (FMA-Pop, MusicCaps, Mubert, MusicLM, MusicGen), each rated for acoustic and musical quality on a
    5-point scale by 10 participants. Result: CLAP/L-CLAP embeddings agree best with both ratings, and VGGish
    "does not correlate well" with either. The PCC values appear only as boxplots (Fig. 5); no numbers are given
    in the text.
  - Grötschla et al. (ICASSP 2025, §V, Fig. 5) compared metrics with Bradley–Terry strengths from 15,600 pairwise
    judgements by more than 2,500 Prolific participants on 12 models. **FAD-CLAP-MA (this exact checkpoint) had the
    best Pearson and Spearman correlation with human music preference.** The coefficients appear only in Fig. 5.
  - Huang et al. (ISMIR 2025, Table 2) found the opposite on MusicPrefs (7 systems, 2,520 pairwise comparisons):
    Kendall τ with the overall human ranking was 0.14 (p = 0.77) for FAD-CLAP and 0.14 (p = 0.77) for FAD-VGGish.
    Their MAD (MAUVE on MERT) reached 0.62 (p = 0.07).
- **Other uses for the same purpose.**
  - MIDI-REPA (Yu, Tsai, Yang; arXiv 2610.20967, *preprint, submitted to ICASSP 2027*): on ATTM, FAD uses LAION-CLAP
    music audio embeddings (Table 4: baseline 0.757, MIDI-REPA 0.497).
  - In their SDD design study (Tables 1, 3), the best layer gives FAD 0.4947 vs baseline 0.5275 (−6.2%), and the
    L4 roll gives 0.5040 (−4.5%). The paper does not name the embedding used in the design study.
- **Ours:** FAD-CLAP: v2b 0.255, synthesizer 0.394, chain 0.464, scratch 0.642, VAE ceiling 0.127, real floor 0.100.

### 1.3 KAD (Kernel Audio Distance)

- **Origin.** Chung, Eu, Lee, Choi, Nam, Chon, "KAD: No More FAD!" It appeared at the *ICML 2025 Workshop on
  Machine Learning for Audio ("AI Heard That!")* as a poster/oral. It is **not** in the ICML main proceedings; its
  only archival version is arXiv 2502.15602.
  - Definition (§3, Eq. 5–6): KAD = α · unbiased MMD² with a Gaussian RBF kernel. The bandwidth is the median
    pairwise distance in the reference set; the default scaling is **α = 100**. The kadtk README confirms the
    median-distance bandwidth.
  - Because the estimate is unbiased, small negative values are possible. This explains our −0.6 for the VAE
    ceiling.
- **Evidence in the KAD paper.**
  - §4.1, Fig. 3: on DCASE 2023 Task 7 Foley sound (9 systems), KAD reached Spearman correlations with human
    ratings up to −0.93, against −0.80 for FAD's strongest. Music-trained embeddings (MERT, CLAP-laion-music)
    aligned more weakly. Note this is Foley sound, not music.
  - §4.2: FAD is biased at small N, while KAD stays near its asymptote.
- **Who used it for the same purpose:** Zhang et al. (IEEE MLSP 2025, §5) report KAD vs MusicCaps GT as a
  distance only, not correlated with humans: MusicGen-Large 7.65, JASCO 5.51. The embedding and scaling
  conventions may differ from ours.
- **Ours (kadtk scaling; state the embedding and α in the paper):** v2b 3.8, chain 16.5, synthesizer 18.9,
  scratch 96.6, VAE ceiling −0.6, real floor 0.5.

### 1.4 KL-PaSST

- **Origin of the classifier.** PaSST comes from Koutini et al. (Interspeech 2022), an AudioSet tagger. The
  passt_hear21 README shows 32 kHz input (`32000*seconds`, `sr=32000`) and 527 AudioSet logits.
- **Purpose.** KL divergence between the label distributions of generated and reference audio, i.e. semantic
  correspondence.
- **Who used it for the same purpose:**
  - MusicGen (NeurIPS 2023) Table 1, MusicCaps: KL 1.28 / 1.23 / 1.22 (300M / 1.5B / 3.3B), Riffusion 2.06,
    Mousai 1.59. In-domain set, Table 5: 0.52 / 0.50 / 0.50. The paper cites the classifier as Koutini et al.;
    the audiocraft METRICS.md confirms the PaSST classifier (`metrics.kld.model=passt`).
  - Stable Audio Open (ICASSP 2025), Song Describer instrumental, Table 2: KL_passt 0.55 (SAO), MusicGen-large-stereo
    0.52, Stable Audio 2.0 0.37. Full Song Describer, Table 6: 0.62 / 0.54 / 0.35. AudioCaps, Table 1: SAO 2.14.
  - AudioLDM 2 (TASLP 2024) Table III, MusicCaps: KL 1.20 (Full); GT-AudioMAE 0.27. PaSST is stated for
    text-to-audio; for music the paper says only "similar protocol".
  - JASCO (ISMIR 2024) Table 2, MusicCaps: KL 1.46 (text only) to 0.92 (audio condition). The classifier is cited
    as Koutini et al.
- **Ours:** v2b 0.42, synthesizer 0.50, chain 0.52, scratch 0.82, VAE ceiling 0.46, real floor 0.55.
- **Caveat.** Values depend on the dataset and pairing (paired vs unpaired). Our values are in the range reported
  for Song Describer, but they are not comparable.

### 1.5 Audiobox Aesthetics (PQ, CE, CU; also PC)

- **Origin.** Tjandra et al., "Meta Audiobox Aesthetics" (arXiv 2502.05139). It is a **preprint only**: the arXiv
  comments list no venue and there is one version (v1, 7 Feb 2025).
  - Each axis is scored 1–10 (§2.2). About 97k training samples with 3 ratings each; 158 qualified raters.
  - Music validation, utterance-level Pearson:
    - PAM-music (Table 4): PQ 0.587, PC 0.710, CE 0.661, CU 0.558.
    - Natural music (Table 7; MUSDB18-HQ + MusicCaps): PQ 0.887, PC 0.905, CE 0.750, CU 0.835.
  - The paper gives no real-vs-generated music split.
  - The axes were adopted for AudioMOS Challenge 2025 Track 2 (Huang et al., arXiv 2509.01336, listed as IEEE ASRU
    2025).
- **Agreement with human preference for generated music.** Zhang et al. (IEEE MLSP 2025):
  - Spearman with MusicPrefs preferences (Table 3): musicality CE 0.237, CU 0.258, PC −0.002, PQ 0.204; fidelity
    0.177 / 0.200 / −0.087 / 0.181.
  - Pairwise accuracy (Table 2, chance 0.50): CU 0.623 is the best.
- **Real vs generated (Zhang et al., Table 4, mean ± SD). Real MusicCaps GT scores *lower* than several
  generators:**
  - MusicCaps GT: PQ 6.93 ± 1.15, CE 6.21, CU 6.69.
  - JASCO: PQ 7.80, CE 7.33, CU 7.81.
  - YuE: PQ 7.77.
  - MusicGen-Large: PQ 7.46.
  - Stable Audio Open: PQ 7.01, CE 4.55.
  - Clip length is a confound: GT is 10 s, generators 10–95 s.
- **Ours:** PQ is real 7.75, VAE ceiling 7.81, synthesizer 7.79, v2b 7.57, chain 7.37, scratch 6.90. The
  synthesizer scoring above real music therefore has a published precedent: generated music scored above real
  music in Zhang et al. Table 4.

### 1.6 Transcription-based note following (note F1, frame F1)

- **Definitions.**
  - mir_eval (Raffel et al., ISMIR 2014) provides the standard transcription metrics.
  - Onsets and Frames (Hawthorne et al., ISMIR 2018, §2) uses mir_eval for note P/R/F1. Note onset: "within ±50 ms
    of ground truth but ignoring offsets". Note-with-offset adds a duration within 20% or 50 ms. Frame metrics
    follow Bay et al. 2009.
  - Table 1 (MAPS config 2): frame F1 78.30, note F1 82.29. This gives a sense of transcriber accuracy on *real*
    piano audio.
  - Basic Pitch is from Bittner et al. (ICASSP 2022).
- **Who used transcription F1 of generated audio against the conditioning notes:**
  - **Hawthorne et al. (ISMIR 2022)**, spectrogram diffusion, MT3 "Full" metric via mir_eval: onset ±50 ms,
    offset, *and* instrument must match. Table 1 means over all datasets:
    - Base w/ Context **0.36**, **Ground Truth Encoded 0.36**, Ground Truth Raw 0.63.
    - Slakh2100 (Table 5): 0.39 / 0.35 / 0.59. MAESTRO (Table 3): 0.30 / 0.27 / 0.80.
    - **The synthesizer reaches the codec ceiling, as in our study.** No listening test.
  - **Kim, Choi, Nam (ICASSP 2024)**, guitar synthesis, MT3 F1 "Flat" (instrument ignored). Table 1, All:
    - proposed 0.531, **Ground Truth Encoded 0.569**, Ground Truth Raw 0.781, Hawthorne demo 0.530.
    - Listening test (Table 2): 17 crowdsourced listeners, 5-point Likert. Note accuracy: 3.46 / 3.61 (comp /
      solo) vs GT 4.81 / 4.83.
  - **Maman et al. (ICASSP 2024**; arXiv 2309.12283), §4.3 note F1 = pitch + onset within 50 ms. Table 2:
    - T5 62% (w/o perf. cond.) and 63% (w/); U-Net 63% and 62%.
    - Note+instrument F1: 38→47% (T5) and 47→46% (U-Net).
    - The transcriber was trained on the same data. There is no real-audio row and no listening test. The authors
      state that the metrics "cannot replace listening".
    - The extended journal version is Maman et al., TASLP 33 (2025), with a different title (see bib).
  - Chroma/pitch-class melody adherence (a different but related metric):
    - MusicGen Table 2: chroma cosine similarity 0.66 with Text+Chroma vs 0.10 text only.
    - Music ControlNet (TASLP 2024) melody accuracy = frame-wise pitch-class match over *all* frames. Table V,
      MusicCaps, extracted melody: 47.1% vs MusicGen 41.3%; created melody 82.6% vs 55.2%.
    - JASCO Table 1: Mel Acc. 49.1 (JASCO), 47.1 (Music ControlNet), 44.0 (MusicGen 300M). JASCO Table 2 also
      reports onset F1 (50 ms) for rhythm adherence.
- **Ours (Basic Pitch, onset 50 ms + pitch, mir_eval):**
  - Note F1: synthesizer 0.510, VAE ceiling 0.507, chain 0.466 (vs composer notes), real 0.900 (the measurement's
    own ceiling).
  - Frame F1: 0.742 / 0.745 / 0.707 / 0.952.
- **What can be claimed.** The pattern "synthesizer ≈ codec ceiling, well below raw audio" was reported by Hawthorne
  2022 (0.36 = 0.36 vs 0.63) and Kim 2024 (0.531 vs 0.569 vs 0.781). The absolute values are not comparable:
  the transcriber (MT3 vs Basic Pitch), the instrument/offset criteria and the references (real MIDI vs notes
  transcribed from real audio) all differ.

### 1.7 Overlap of note-statistic distributions (Yang & Lerch 2020)

- **Origin.** Yang & Lerch, Neural Computing and Applications 32 (2020) 4773–4784, published online 2018. It
  introduced the "mgeval" toolbox:
  - intra-set and inter-set distance distributions, smoothed with KDE;
  - compared by KL divergence and overlapped area (OA);
  - features include pitch count, pitch range, pitch-class histogram, note count and IOI.
- **Who used it:**
  - Lehmkuhl et al. 2025 (arXiv 2511.07268; "AI for Music" workshop, *not archival peer-reviewed*), Table 4,
    piano transformers vs MAESTRO:
    - OA for note count 22–31%, pitch count 72–86%, IOI 77–83%.
    - Best average OA 71.60% (439M model).
  - Mittal et al. (ISMIR 2021), Table 1, uses a related framewise OA. It is inspired by Choi et al., not mgeval
    itself, and normalized to training data = 1.00. Test data: pitch consistency 1.00, variance 0.96; diffusion
    0.99 / 0.90; TransformerMDN 0.93 / 0.68.
- **Ours:** mean OA, real half-vs-half 0.917, VAE ceiling 0.791, v2b 0.771, scratch 0.752, synthesizer 0.708,
  chain 0.688. Scratch scores above the synthesizer even though it ranks lowest in listening. This fits the
  survey's caution that statistical similarity is not quality (Lerch et al. 2025, §3.2.3).

### 1.8 Memorization check (CLAP nearest-neighbour similarity to training set)

- **MusicLDM (ICASSP 2024)**, Table 2, uses CLAP audio-audio cosine similarity to the training set. SIM_AA@90 /
  @95 is the fraction of generations whose nearest training neighbour exceeds 0.90 / 0.95:
  - MusicLDM 0.430 / 0.047;
  - with BLM 0.401 / 0.020;
  - MuBERT 0.107 / 0.
- **Stable Audio Open (ICASSP 2025)**, §5.3: training and generated audio embedded with LAION-CLAP. The 50
  generations closest to training data were listened to. They found "no memorization" beyond generic sounds.
- **Ours:** number of clips (of 297) whose max CLAP similarity to training windows exceeds the 99th percentile of
  validation tracks: v2b 9, real 9, synthesizer 1, chain 2, scratch 55. Our threshold is calibrated on held-out
  real data, whereas MusicLDM uses fixed thresholds of 0.9/0.95. State this difference.

### 1.9 Statistics and pre-registration

- **Wilcoxon** signed-rank test: Wilcoxon, Biometrics Bulletin 1(6):80–83, 1945. Crossref gives first page 80;
  the 80–83 range is the commonly cited span and was not shown by Crossref.
- **Holm** correction: Scand. J. Statist. 6(2):65–70, 1979, JSTOR 4615733. Confirmed via Wikipedia/secondary
  records; the JSTOR page did not load and there is no Crossref DOI.
- **Bootstrap:** Efron, Ann. Statist. 7(1):1–26, 1979.
- **Pre-registration:** Nosek et al., PNAS 115(11):2600–2606, 2018.
- **Same tests used in audio-generation evaluation:**
  - Vinay & Lerch (ISMIR 2022): Wilcoxon tests between systems (DDSP vs DiffWave p = 0.629; others p = 8×10⁻⁶).
    Krippendorff's α = 0.66.
  - MuPT (arXiv 2404.06393) used a Wilcoxon signed-rank test on A/B preference, N = 150. It is a preprint, so do
    not cite it as peer-reviewed.

### 1.10 Listening-test standards and practice

- **ITU standards:**
  - **ITU-R BS.1534-3 (10/2015) MUSHRA:** 0–100 scale, hidden reference and anchors. §4.2: "data from no more than
    20 assessors are often sufficient" under tight control. §10.3: report the number of assessors, means with 95%
    CIs, and the statistical method.
  - **ITU-R BS.1116-3 (02/2015)**, small impairments. §3.3: "data from 20 subjects is often sufficient".
  - **ITU-T P.800 (08/1996):** ACR/MOS.
  - **ITU-R BS.1770-5 (11/2023)**, in force: loudness measurement. We normalised to −20 LUFS. MusicGen and JASCO
    normalised to −14 LUFS.
- **Practice in music-generation papers (all verified):**

| Paper | Raters | Scale / design |
|---|---|---|
| MusicGen (NeurIPS 2023) | MTurk, ≥5 raters per sample, total not reported | 1–100, CrowdMOS filtering; 40 samples |
| JASCO (ISMIR 2024) | MTurk, ≥5 per sample | 0–100; reference row Q = 92.7 |
| AudioLDM 2 (TASLP 2024) | MTurk, ≥10 per clip | 1–5 Likert OVL/REL; GroundTruth OVL 3.82 |
| MusicLDM (ICASSP 2024) | 15 participants | 6 groups × 4 clips; quality/relevance/musicality |
| Kim et al. (ICASSP 2024) | 17 crowdsourced | 5-point; GT 4.77–4.84 |
| Vinay & Lerch (ISMIR 2022) | 77 recruited, 24 retained | MUSHRA, 240 responses |
| Kilgour (Interspeech 2019) | 20 raters | ~69,300 pairwise comparisons |
| Gui (ICASSP 2024) | 10 participants | 5-point |
| Grötschla (ICASSP 2025) | >2,500 participants | 15,600 pairwise |
| Huang (ISMIR 2025) | annotator count not stated | 2,520 pairwise; 99-annotator pilot pool |

  - Hawthorne 2022, Maman ICASSP 2024, Music ControlNet (arXiv version), Stable Audio Open and MIDI-REPA report
    **no formal listening test**.
- **Survey framing.** Lerch et al., ACM Computing Surveys 58(4), 2025:
  - §3.1.2: there are no standardized subjective tests, and designs "differ widely".
  - MUSHRA needs fewer participants than MOS.
  - §3.1.1: Turing-test logic may fail in "small-scale, ad-hoc experiments".
  - §3.2.3: FAD's perceptual relevance has been questioned (Vinay & Lerch 2022; Huang et al. 2025).
- **Single-listener limitation.** Our test (1 listener, 30 groups × 5 clips) is far below the ≈20 assessors of
  BS.1116/BS.1534. Results generalise only to this listener; inter-rater agreement cannot be estimated. The
  pre-registration, blinding and Holm correction reduce analytic flexibility but do not replace a listener panel.

---

## Part 2. Comparable-numbers table

This table is not for direct comparison: datasets, N, clip lengths, transcribers and embeddings all differ. Use it
for patterns only.

| Metric | Source (table) | Dataset | Generated system(s) | Ceiling / real reference | Ours |
|---|---|---|---|---|---|
| Note/transcr. F1 | Hawthorne 2022 ISMIR, T1 (mean) | 6 sets, MT3 Full (instr.+offset) | Base w/ Ctx 0.36 | GT encoded 0.36; GT raw 0.63 | synth 0.510; VAE ceil. 0.507; real 0.900 |
| Note/transcr. F1 | Hawthorne 2022, T5 | Slakh2100 | 0.39 | 0.35 / 0.59 | — |
| Note F1 (Flat) | Kim 2024 ICASSP, T1 | guitar, MT3 | 0.531 | GT enc. 0.569; raw 0.781 | — |
| Note F1 (onset 50 ms + pitch) | Maman 2024 ICASSP, T2 | classical, 5.2 h | 62–63% | not reported | chain 0.466 |
| Frame F1 | Onsets & Frames 2018, T1 | MAPS (real piano, transcriber accuracy) | — | 78.30 | 0.742 synth / 0.952 real |
| Melody acc. (pitch-class) | Music ControlNet TASLP 2024, T V | MusicCaps | 47.1% (MusicGen 41.3%) | — | dominant-pitch agreement 0.837 (different definition) |
| Chroma cos. sim. | MusicGen 2023, T2 | in-domain | 0.66 | — | pitch-class corr. 0.944 (different definition) |
| FAD-VGGish | MusicGen T1 | MusicCaps | 3.1–3.8 | — | v2b 1.336 … scratch 3.746 |
| FAD-VGGish | MusicLDM T1 | Audiostock | 2.40 (best 1.68) | — | |
| FAD | AudioLDM 2 T III | MusicCaps | 3.13 | GT-AudioMAE 2.18 | VAE ceiling 0.620 |
| FAD-VGGish | Hawthorne 2022 T1 | mean | 1.00 | GT enc. 0.51 | |
| FAD-CLAP (music) | MIDI-REPA T4 (preprint) | ATTM | 0.497 (baseline 0.757) | — | v2b 0.255; real floor 0.100 |
| KAD | Zhang 2025 MLSP §5 | MusicCaps | MusicGen-L 7.65; JASCO 5.51 | — | v2b 3.8 … scratch 96.6 |
| KL-PaSST | MusicGen T1 / T5 | MusicCaps / in-domain | 1.22–1.28 / 0.50–0.52 | — | v2b 0.42 … scratch 0.82 |
| KL-PaSST | Stable Audio Open T2 | Song Describer instr. | 0.55 (SAO), 0.37 (SA 2.0) | — | |
| KL | AudioLDM 2 T III | MusicCaps | 1.20 | GT-AudioMAE 0.27 | VAE ceiling 0.46 |
| Audiobox PQ | Zhang 2025 T4 | MusicCaps | JASCO 7.80, YuE 7.77, MusicGen-L 7.46, SAO 7.01 | **GT 6.93** (lower than generators) | synth 7.79 > real 7.75 |
| Audiobox CE / CU | Zhang 2025 T4 | MusicCaps | JASCO 7.33 / 7.81 | GT 6.21 / 6.69 | real 7.27 / 7.67 |
| Audiobox vs humans (Spearman) | Zhang 2025 T3 | MusicPrefs | PQ 0.204, CE 0.237, CU 0.258, PC −0.002 | — | same rank as listening for 4 systems |
| FAD vs humans (Kendall τ) | Huang 2025 T2 | 7 systems | FAD-VGG 0.14 (p 0.77); FAD-CLAP 0.14 (p 0.77); MAD 0.62 (p 0.07) | — | 5 systems, rank comparison only |
| FAD vs humans (corr.) | Kilgour 2019 §5.3 | distorted music | FAD 0.52, SDR 0.39 | — | |
| KAD vs humans (Spearman) | Chung 2025 §4.1 | DCASE23 Foley | KAD up to −0.93; FAD −0.80 | — | |
| Metric vs listener rank | Vinay & Lerch 2022 T1 | NSynth | DDSP best on 7/8 metrics (FAD 1.15 vs 7.95) but not preferred | ref ≈92, DDSP ≈53, DiffWave ≈53 | same phenomenon: synth ranked below v2b by all four distribution metrics but above it by the listener |
| Memorization (CLAP NN) | MusicLDM T2 | Audiostock | SIM_AA@90 0.430 (MusicLDM), 0.107 (MuBERT) | — | flagged clips: v2b 9/297, real 9/297, scratch 55/297 |
| Note-stat OA | Lehmkuhl 2025 T4 (workshop) | MAESTRO | avg OA 71.60% (best) | — | v2b 0.771; real 0.917 |

---

## Part 3. BibTeX-free IEEE-style \bibitem entries (LaTeX accents)

All entries were checked on 2026-12-08. The verification source is in the comment line.

```latex
% VERIFIED: Crossref https://api.crossref.org/works/10.21437/Interspeech.2019-2219 ; arXiv 1812.08466
\bibitem{kilgour2019fad}
K.~Kilgour, M.~Zuluaga, D.~Roblek, and M.~Sharifi, ``Fr\'{e}chet audio distance: A reference-free metric for evaluating music enhancement algorithms,'' in \emph{Proc. Interspeech}, 2019, pp.~2350--2354, doi: 10.21437/Interspeech.2019-2219.

% VERIFIED: Crossref 10.1109/ICASSP.2017.7952132
\bibitem{hershey2017cnn}
S.~Hershey, S.~Chaudhuri, D.~P.~W. Ellis, J.~F. Gemmeke, A.~Jansen, R.~C. Moore, M.~Plakal, D.~Platt, R.~A. Saurous, B.~Seybold, M.~Slaney, R.~J. Weiss, and K.~Wilson, ``{CNN} architectures for large-scale audio classification,'' in \emph{Proc. IEEE ICASSP}, 2017, pp.~131--135, doi: 10.1109/ICASSP.2017.7952132.

% VERIFIED: Crossref 10.1109/ICASSP.2017.7952261
\bibitem{gemmeke2017audioset}
J.~F. Gemmeke, D.~P.~W. Ellis, D.~Freedman, A.~Jansen, W.~Lawrence, R.~C. Moore, M.~Plakal, and M.~Ritter, ``Audio {Set}: An ontology and human-labeled dataset for audio events,'' in \emph{Proc. IEEE ICASSP}, 2017, pp.~776--780, doi: 10.1109/ICASSP.2017.7952261.

% VERIFIED: Crossref 10.1109/ICASSP49357.2023.10095969 ; checkpoint description: https://github.com/LAION-AI/CLAP
\bibitem{wu2023clap}
Y.~Wu, K.~Chen, T.~Zhang, Y.~Hui, T.~Berg-Kirkpatrick, and S.~Dubnov, ``Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation,'' in \emph{Proc. IEEE ICASSP}, 2023, pp.~1--5, doi: 10.1109/ICASSP49357.2023.10095969.

% VERIFIED: https://icml.cc/virtual/2025/52889 (ICML 2025 Workshop "AI Heard That!") ; arXiv 2502.15602v2 ; code https://github.com/YoonjinXD/kadtk
\bibitem{chung2025kad}
Y.~Chung, P.~Eu, J.~Lee, K.~Choi, J.~Nam, and B.~S. Chon, ``{KAD}: No more {FAD}! {An} effective and efficient evaluation metric for audio generation,'' presented at the ICML 2025 Workshop on Machine Learning for Audio, 2025. [Online]. Available: arXiv:2502.15602.

% VERIFIED: Crossref 10.21437/Interspeech.2022-227 ; 32 kHz / 527 logits: https://github.com/kkoutini/passt_hear21
\bibitem{koutini2022passt}
K.~Koutini, J.~Schl\"{u}ter, H.~Eghbal-zadeh, and G.~Widmer, ``Efficient training of audio transformers with patchout,'' in \emph{Proc. Interspeech}, 2022, pp.~2753--2757, doi: 10.21437/Interspeech.2022-227.

% VERIFIED: Crossref 10.52202/075280-2066 ; numbers: arXiv 2306.05284 HTML Tables 1,2,5 ; KL=PaSST: audiocraft docs/METRICS.md
\bibitem{copet2023musicgen}
J.~Copet, F.~Kreuk, I.~Gat, T.~Remez, D.~Kant, G.~Synnaeve, Y.~Adi, and A.~D\'{e}fossez, ``Simple and controllable music generation,'' in \emph{Advances in Neural Information Processing Systems 36 (NeurIPS)}, 2023, pp.~47704--47720, doi: 10.52202/075280-2066.

% VERIFIED: Crossref 10.1109/ICASSP49660.2025.10888461 ; numbers: arXiv 2407.14358 HTML Tables 1,2,6, Sec. 5.3
\bibitem{evans2025sao}
Z.~Evans, J.~D. Parker, C.~J. Carr, Z.~Zukowski, J.~Taylor, and J.~Pons, ``Stable {Audio} {Open},'' in \emph{Proc. IEEE ICASSP}, 2025, pp.~1--5, doi: 10.1109/ICASSP49660.2025.10888461.

% VERIFIED: Crossref 10.1109/TASLP.2024.3399607 ; numbers: arXiv 2308.05734 HTML Table III
\bibitem{liu2024audioldm2}
H.~Liu, Y.~Yuan, X.~Liu, X.~Mei, Q.~Kong, Q.~Tian, Y.~Wang, W.~Wang, Y.~Wang, and M.~D. Plumbley, ``{AudioLDM} 2: Learning holistic audio generation with self-supervised pretraining,'' \emph{IEEE/ACM Trans. Audio, Speech, Lang. Process.}, vol.~32, pp.~2871--2883, 2024, doi: 10.1109/TASLP.2024.3399607.

% VERIFIED: Crossref 10.1109/ICASSP48485.2024.10447265 ; numbers: arXiv 2308.01546 HTML Tables 1,2
\bibitem{chen2024musicldm}
K.~Chen, Y.~Wu, H.~Liu, M.~Nezhurina, T.~Berg-Kirkpatrick, and S.~Dubnov, ``{MusicLDM}: Enhancing novelty in text-to-music generation using beat-synchronous mixup strategies,'' in \emph{Proc. IEEE ICASSP}, 2024, pp.~1206--1210, doi: 10.1109/ICASSP48485.2024.10447265.

% VERIFIED: https://arxiv.org/abs/2502.05139 (v1 only, no venue in comments) ; numbers: arXiv HTML Tables 2,4,7
\bibitem{tjandra2025audiobox}
A.~Tjandra, Y.-C. Wu, B.~Guo, J.~Hoffman, B.~Ellis, A.~Vyas, B.~Shi, S.~Chen, M.~Le, N.~Zacharov, C.~Wood, A.~Lee, and W.-N. Hsu, ``Meta {Audiobox} {Aesthetics}: Unified automatic quality assessment for speech, music, and sound,'' arXiv:2502.05139, 2025.

% VERIFIED: Zenodo https://zenodo.org/records/1416528 (DOI 10.5281/zenodo.1416528)
\bibitem{raffel2014mireval}
C.~Raffel, B.~McFee, E.~J. Humphrey, J.~Salamon, O.~Nieto, D.~Liang, and D.~P.~W. Ellis, ``mir\_eval: A transparent implementation of common {MIR} metrics,'' in \emph{Proc. 15th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Taipei, Taiwan, 2014, doi: 10.5281/zenodo.1416528.

% VERIFIED: Zenodo https://zenodo.org/records/1492341 (DOI 10.5281/zenodo.1492341) ; definitions: ar5iv 1710.11153 Sec. 2, Table 1
\bibitem{hawthorne2018onsets}
C.~Hawthorne, E.~Elsen, J.~Song, A.~Roberts, I.~Simon, C.~Raffel, J.~Engel, and S.~Oore, ``Onsets and frames: Dual-objective piano transcription,'' in \emph{Proc. 19th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Paris, France, 2018, doi: 10.5281/zenodo.1492341.

% VERIFIED: Crossref 10.1109/ICASSP43922.2022.9746549
\bibitem{bittner2022basicpitch}
R.~M. Bittner, J.~J. Bosch, D.~Rubinstein, G.~Meseguer-Brocal, and S.~Ewert, ``A lightweight instrument-agnostic model for polyphonic note transcription and multipitch estimation,'' in \emph{Proc. IEEE ICASSP}, 2022, pp.~781--785, doi: 10.1109/ICASSP43922.2022.9746549.

% VERIFIED: Zenodo https://zenodo.org/records/7316734 (DOI 10.5281/zenodo.7316734) ; numbers: ar5iv 2206.05408 Tables 1-7
\bibitem{hawthorne2022spectrogram}
C.~Hawthorne, I.~Simon, A.~Roberts, N.~Zeghidour, J.~Gardner, E.~Manilow, and J.~Engel, ``Multi-instrument music synthesis with spectrogram diffusion,'' in \emph{Proc. 23rd Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Bengaluru, India, 2022, doi: 10.5281/zenodo.7316734.

% VERIFIED: Crossref 10.1109/ICASSP48485.2024.10445979 ; numbers: arXiv 2309.12283 HTML Table 2
\bibitem{maman2024performance}
B.~Maman, J.~Zeitler, M.~M\"{u}ller, and A.~H. Bermano, ``Performance conditioning for diffusion-based multi-instrument music synthesis,'' in \emph{Proc. IEEE ICASSP}, 2024, pp.~5045--5049, doi: 10.1109/ICASSP48485.2024.10445979.

% VERIFIED: Crossref 10.1109/TASLP.2024.3507553 (content not opened; cite only as the extended version)
\bibitem{maman2025multiaspect}
B.~Maman, J.~Zeitler, M.~M\"{u}ller, and A.~H. Bermano, ``Multi-aspect conditioning for diffusion-based music synthesis: Enhancing realism and acoustic control,'' \emph{IEEE Trans. Audio, Speech, Lang. Process.}, vol.~33, pp.~68--81, 2025, doi: 10.1109/TASLP.2024.3507553.

% VERIFIED: Crossref 10.1109/ICASSP48485.2024.10446678 ; numbers: arXiv 2401.13498 HTML Tables 1,2
\bibitem{kim2024guitar}
H.~Kim, S.~Choi, and J.~Nam, ``Expressive acoustic guitar sound synthesis with an instrument-specific input representation and diffusion outpainting,'' in \emph{Proc. IEEE ICASSP}, 2024, pp.~7620--7624, doi: 10.1109/ICASSP48485.2024.10446678.

% VERIFIED: Crossref 10.1109/TASLP.2024.3399026 ; numbers: arXiv 2311.07069 HTML Tables I, II, V
\bibitem{wu2024musiccontrolnet}
S.-L. Wu, C.~Donahue, S.~Watanabe, and N.~J. Bryan, ``Music {ControlNet}: Multiple time-varying controls for music generation,'' \emph{IEEE/ACM Trans. Audio, Speech, Lang. Process.}, vol.~32, pp.~2692--2703, 2024, doi: 10.1109/TASLP.2024.3399026.

% VERIFIED: Zenodo https://zenodo.org/records/14877032 (DOI 10.5281/zenodo.14877032) ; numbers: arXiv 2406.10970 HTML Tables 1-3
\bibitem{tal2024jasco}
O.~Tal, A.~Ziv, I.~Gat, F.~Kreuk, and Y.~Adi, ``Joint audio and symbolic conditioning for temporally controlled text-to-music generation,'' in \emph{Proc. 25th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, San Francisco, CA, USA, 2024, doi: 10.5281/zenodo.14877032.

% VERIFIED: https://arxiv.org/abs/2112.09312 (comments: "Accepted by ICLR 2022"); OpenReview page blocked by bot check
\bibitem{wu2022mididdsp}
Y.~Wu, E.~Manilow, Y.~Deng, R.~Swavely, K.~Kastner, T.~Cooijmans, A.~Courville, C.-Z.~A. Huang, and J.~Engel, ``{MIDI-DDSP}: Detailed control of musical performance via hierarchical modeling,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2022.

% VERIFIED: https://arxiv.org/abs/2610.20967 (preprint; "Submitted to ICASSP 2027") ; numbers: HTML Tables 1,3,4,5
\bibitem{yu2026midirepa}
S.-Z. Yu, F.-D. Tsai, and Y.-H. Yang, ``{MIDI-REPA}: Improving text-to-music generation with symbolic representation alignment,'' arXiv:2610.20967, 2026.

% VERIFIED: Crossref 10.1007/s00521-018-3849-7 (vol 32, issue 9, pp. 4773-4784; online 2018)
\bibitem{yang2020evaluation}
L.-C. Yang and A.~Lerch, ``On the evaluation of generative models in music,'' \emph{Neural Comput. Appl.}, vol.~32, no.~9, pp.~4773--4784, 2020, doi: 10.1007/s00521-018-3849-7.

% VERIFIED: Zenodo DOI 10.5281/zenodo.5624363 ; numbers: ar5iv 2103.16091 Table 1
\bibitem{mittal2021symbolic}
G.~Mittal, J.~Engel, C.~Hawthorne, and I.~Simon, ``Symbolic music generation with diffusion models,'' in \emph{Proc. 22nd Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, 2021, doi: 10.5281/zenodo.5624363.

% VERIFIED: https://arxiv.org/html/2511.07268v2 (workshop, NOT archival peer-reviewed proceedings) -- use only with this caveat
\bibitem{lehmkuhl2025piano}
J.~Lehmkuhl, \'{A}.~Ily\'{e}s-Kun, N.~Bremes, C.~K. \"{O}zaltan, F.~Muthers, and J.~Yuan, ``Generating piano music with transformers: A comparative study of scale, data, and metrics,'' arXiv:2511.07268, 2025.

% VERIFIED: Zenodo https://zenodo.org/records/17811347 (ISMIR 2025, pp. 174-181) ; numbers: arXiv 2503.16669v1 HTML Table 2, Sec. 4.2
\bibitem{huang2025aligning}
Y.~Huang, Z.~Novack, K.~Saito, J.~Shi, S.~Watanabe, Y.~Mitsufuji, J.~Thickstun, and C.~Donahue, ``Aligning text-to-music evaluation with human preferences,'' in \emph{Proc. 26th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Daejeon, South Korea, 2025, pp.~174--181, doi: 10.5281/zenodo.17811347.

% VERIFIED: Crossref 10.1109/ICASSP48485.2024.10446663 ; content: arXiv 2311.01616 HTML Sec. 3.2-4.4
\bibitem{gui2024adapting}
A.~Gui, H.~Gamper, S.~Braun, and D.~Emmanouilidou, ``Adapting {Fr\'{e}chet} audio distance for generative music evaluation,'' in \emph{Proc. IEEE ICASSP}, 2024, pp.~1331--1335, doi: 10.1109/ICASSP48485.2024.10446663.

% VERIFIED: Crossref 10.1109/ICASSP49660.2025.10887745 ; content: arXiv 2506.19085 HTML Sec. IV-V
\bibitem{grotschla2025benchmarking}
F.~Gr\"{o}tschla, A.~Solak, L.~A. Lanzend\"{o}rfer, and R.~Wattenhofer, ``Benchmarking music generation models and metrics via human preference studies,'' in \emph{Proc. IEEE ICASSP}, 2025, pp.~1--5, doi: 10.1109/ICASSP49660.2025.10887745.

% VERIFIED: Crossref 10.1109/MLSP62443.2025.11204254 ; numbers: arXiv 2504.21815v1 HTML Tables 2-4, Sec. 5
\bibitem{zhang2025aesthetics}
H.~Zhang, J.~Liang, H.~Phan, W.~Wang, and E.~Benetos, ``From aesthetics to human preferences: Comparative perspectives of evaluating text-to-music systems,'' in \emph{Proc. IEEE Int. Workshop Mach. Learn. Signal Process. (MLSP)}, 2025, pp.~1--6, doi: 10.1109/MLSP62443.2025.11204254.

% VERIFIED: Zenodo https://zenodo.org/records/7343083 (DOI 10.5281/zenodo.7343083) ; numbers: ar5iv 2209.00130 Table 1, listening-study section
\bibitem{vinay2022evaluating}
A.~Vinay and A.~Lerch, ``Evaluating generative audio systems and their metrics,'' in \emph{Proc. 23rd Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Bengaluru, India, 2022, doi: 10.5281/zenodo.7343083.

% VERIFIED: Crossref 10.1145/3769106 (vol 58, issue 4, pp. 1-36) ; content: arXiv 2506.05104 HTML Sec. 3.1-3.2.3
\bibitem{lerch2025survey}
A.~Lerch, C.~Arthur, N.~Bryan-Kinns, C.~Ford, Q.~Sun, and A.~Vinay, ``Survey on the evaluation of generative models in music,'' \emph{ACM Comput. Surv.}, vol.~58, no.~4, pp.~1--36, 2025, doi: 10.1145/3769106.

% VERIFIED: https://arxiv.org/abs/2509.01336 (comments: IEEE ASRU 2025) -- optional
\bibitem{huang2025audiomos}
W.-C. Huang, H.~Wang, C.~Liu, Y.-C. Wu, A.~Tjandra, W.-N. Hsu, E.~Cooper, Y.~Qin, and T.~Toda, ``The {AudioMOS} {Challenge} 2025,'' in \emph{Proc. IEEE Autom. Speech Recognit. Understanding Workshop (ASRU)}, 2025. [Online]. Available: arXiv:2509.01336.

% VERIFIED: Crossref 10.2307/3001968 (vol 1, no 6, first page 80; end page 83 not shown by Crossref)
\bibitem{wilcoxon1945}
F.~Wilcoxon, ``Individual comparisons by ranking methods,'' \emph{Biometrics Bull.}, vol.~1, no.~6, pp.~80--83, 1945, doi: 10.2307/3001968.

% VERIFIED (secondary): https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method reference list (JSTOR 4615733, MR 0538597); JSTOR page itself did not load
\bibitem{holm1979}
S.~Holm, ``A simple sequentially rejective multiple test procedure,'' \emph{Scand. J. Statist.}, vol.~6, no.~2, pp.~65--70, 1979.

% VERIFIED: Crossref 10.1214/aos/1176344552
\bibitem{efron1979}
B.~Efron, ``Bootstrap methods: Another look at the jackknife,'' \emph{Ann. Statist.}, vol.~7, no.~1, pp.~1--26, 1979, doi: 10.1214/aos/1176344552.

% VERIFIED: Crossref 10.1073/pnas.1708274114
\bibitem{nosek2018prereg}
B.~A. Nosek, C.~R. Ebersole, A.~C. DeHaven, and D.~T. Mellor, ``The preregistration revolution,'' \emph{Proc. Natl. Acad. Sci. USA}, vol.~115, no.~11, pp.~2600--2606, 2018, doi: 10.1073/pnas.1708274114.

% VERIFIED: https://www.itu.int/rec/R-REC-BS.1534 (BS.1534-3, 10/2015) ; PDF Sec. 4.2, 10.3
\bibitem{itu1534}
\emph{Method for the Subjective Assessment of Intermediate Quality Level of Audio Systems}, ITU-R Recommendation BS.1534-3, Oct. 2015.

% VERIFIED: https://www.itu.int/rec/R-REC-BS.1116 (BS.1116-3, 02/2015) ; PDF Sec. 3.3
\bibitem{itu1116}
\emph{Methods for the Subjective Assessment of Small Impairments in Audio Systems}, ITU-R Recommendation BS.1116-3, Feb. 2015.

% VERIFIED: https://www.itu.int/rec/T-REC-P.800 (08/96, in force)
\bibitem{itup800}
\emph{Methods for Subjective Determination of Transmission Quality}, ITU-T Recommendation P.800, Aug. 1996.

% VERIFIED: https://www.itu.int/rec/R-REC-BS.1770 (BS.1770-5, 11/2023, in force)
\bibitem{itu1770}
\emph{Algorithms to Measure Audio Programme Loudness and True-Peak Audio Level}, ITU-R Recommendation BS.1770-5, Nov. 2023.
```

### Corrections to docs/literatur_olcumler_2026-12-08.md

1. **Huang et al. 2025 is peer-reviewed:** ISMIR 2025, pp. 174–181, DOI 10.5281/zenodo.17811347. The doc lists it as
   a preprint.
2. **Maman et al. 2023 is peer-reviewed:** ICASSP 2024, DOI 10.1109/ICASSP48485.2024.10445979. The doc lists it as
   a preprint.
   - The TASLP 2025 extension has a different title: "Multi-Aspect Conditioning for Diffusion-Based Music
     Synthesis: Enhancing Realism and Acoustic Control".
   - Maman's transcriber was trained on the same data; it was not Basic Pitch.
3. **Hawthorne 2022 nota F1 description.** The doc says referansları gerçek MIDI ("the references are real MIDI"),
   which is correct. The doc does not mention that Hawthorne's **Ground Truth Encoded** row is 0.36 and equals the
   Base model's 0.36. That row is the closest published analogue of our VAE ceiling and should be cited.
4. **KAD venue:** ICML 2025 *workshop* (AI Heard That!), not ICML main conference. Default α = 100, with a
   median-distance bandwidth.
5. **Audiobox Aesthetics:** no peer-reviewed venue; arXiv only.
6. **Zhang et al. 2025, Spearman ≈ 0.2:** confirmed (Table 3: CE 0.237, CU 0.258, PQ 0.204, PC −0.002 for
   musicality). Their Table 4 also shows real MusicCaps PQ (6.93) *below* generated systems. This is a direct
   precedent for our "synthesizer above real" Audiobox finding.
7. **MIDI-REPA "~6%":** confirmed for the best design-study layer (L2: 0.4947 vs 0.5275 = −6.2%). For L4 the gain
   is −4.5%. The paper does not name the embedding used in the design study; LAION-CLAP music is stated only for
   the ATTM benchmark.


---

## Correction (2026-12-08, terminology audit)

The AudioLDM 2 "GT-AudioMAE" row (FAD 2.18, KL 0.27) is **not** real audio passed through the autoencoder.
AudioLDM 2 defines it as directly feeding the ground-truth "Language of Audio" to the second-stage generator, i.e. the
upper bound of their system (https://arxiv.org/html/2308.05734). It corresponds to our synthesizer with real notes, not
to our VAE reconstruction. The correct counterpart of the VAE reconstruction is Hawthorne et al. 2022 "Ground Truth
Encoded" (FAD-VGGish 0.51, transcription F1 0.36). The AudioLDM 2 comparison was removed from the paper.
