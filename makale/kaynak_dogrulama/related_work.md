# Related Work: verified literature (search date 2026-12-08)

## How the entries were checked

- **Metadata.** Every entry was checked against a page or API record opened during this search. Sources were the Crossref API (`api.crossref.org`), the DataCite and Zenodo APIs for ISMIR papers, the arXiv API (`export.arxiv.org`), Semantic Scholar, ACL Anthology, PMLR, JMLR, NeurIPS proceedings, proceedings.iclr.cc and iclr.cc virtual pages, and the ISCA archive.
- **DOIs.** Every DOI below was sent to `https://doi.org/<doi>` and returned HTTP 302 to the right publisher page (IEEE Xplore, ACM DL, ACL Anthology, ISCA, Zenodo, proceedings.com).
- **Numbers.** Numbers in the summaries come from the abstract or the paper text, read through the arXiv API, arXiv HTML or ar5iv. Where a paper gives no number, none is invented.
- **OpenReview.** openreview.net blocked automated access (bot challenge). For ICLR 2019–2023 papers, the OpenReview forum IDs were taken from the official iclr.cc virtual-conference pages, which link to them. Those IDs are marked as "via iclr.cc".
- **arXiv-only entries** are marked **[arXiv-only]**. Use them only where noted as central.
- **ISMIR DOIs.** These are Zenodo *version* DOIs; each record's metadata says "International Society for Music Information Retrieval Conference". The concept DOI is also given.

---

## A. Explicit symbolic→audio chains, note/MIDI-conditioned synthesis, cascades

### A1. Wave2Midi2Wave / MAESTRO — VERIFIED
```latex
\bibitem{hawthorne2019maestro}
C.~Hawthorne, A.~Stasyuk, A.~Roberts, I.~Simon, C.-Z.~A. Huang, S.~Dieleman, E.~Elsen, J.~Engel, and D.~Eck, ``Enabling factorized piano music modeling and generation with the {MAESTRO} dataset,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2019. [Online]. Available: https://openreview.net/forum?id=r1lYRjC9F7
```
- URL: https://openreview.net/forum?id=r1lYRjC9F7 (via iclr.cc/virtual/2019/poster/672); arXiv:1810.12247. No DOI (ICLR).
- **What they did.** Used notes as the intermediate representation for a transcribe→compose→synthesize chain (Onsets-and-Frames transcription, then Music Transformer, then a MIDI-conditioned WaveNet). They also released MAESTRO: 172 h of piano with about 3 ms note–audio alignment.
- **What they found.** Transcription reached note F1 = 95.32 on the MAESTRO test split (onsets only). In a pairwise listening test (640 ratings), WaveNet conditioned on ground-truth or transcribed MIDI was not significantly different from real recordings (Wilcoxon with Bonferroni correction). The full chain with Transformer-composed notes was not tested directly against real recordings.
- **Relevance.** This is the original "explicit chain" with transcribed notes as the interface. It is the closest conceptual ancestor of the explicit path (composer→renderer). Note that it is piano-only with a large aligned corpus.

### A2. Spectrogram-diffusion multi-instrument MIDI synthesis — VERIFIED
```latex
\bibitem{hawthorne2022spectrogram}
C.~Hawthorne, I.~Simon, A.~Roberts, N.~Zeghidour, J.~Gardner, E.~Manilow, and J.~Engel, ``Multi-instrument music synthesis with spectrogram diffusion,'' in \emph{Proc. 23rd Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Bengaluru, India, 2022, pp. 598--607, doi: 10.5281/zenodo.7316734.
```
- DOI: 10.5281/zenodo.7316734 (concept DOI 10.5281/zenodo.7316733); arXiv:2206.05408. Pages 598–607 are from Semantic Scholar's record.
- **What they did.** Built a two-stage MIDI→spectrogram system: an encoder–decoder Transformer whose decoder is either autoregressive or a DDPM, followed by a GAN spectrogram inverter. It was trained on paired datasets (MAESTRO, Slakh2100, Cerberus4, GuitarSet, MusicNet, URMP).
- **What they found.** The DDPM decoder beat the autoregressive one. Mean results for the Base diffusion model: TRILL-FAD 0.27 and VGGish-FAD 1.00, against 0.39 and 1.03 for the small autoregressive model. When generated audio was re-transcribed with MT3, the Base model reached note F1 = 0.36. That equals the ceiling of inverter-encoded ground truth (0.36); raw audio scores 0.63.
- **Relevance.** This is the direct precedent for a note-conditioned diffusion renderer. Its re-transcription F1 matches the "note F1" metric used in this study.

### A3. Performance conditioning (Maman et al., ICASSP 2024) — VERIFIED
```latex
\bibitem{maman2024performance}
B.~Maman, J.~Zeitler, M.~M\"{u}ller, and A.~H. Bermano, ``Performance conditioning for diffusion-based multi-instrument music synthesis,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2024, pp. 5045--5049, doi: 10.1109/ICASSP48485.2024.10445979.
```
- DOI: 10.1109/ICASSP48485.2024.10445979 (resolves to IEEE Xplore 10445979); arXiv:2309.12283.
- **What they did.** Extended diffusion-based MIDI→audio synthesis with a "performance" token. The token tells the model to synthesize with the timbre, style and recording environment of a specific performance.
- **What they found.** On uncurated multi-instrument performances the model reached state-of-the-art FAD realism (the abstract gives no number) and gained timbre and style control.
- **Relevance.** This is a note-conditioned diffusion renderer that trains on real audio with automatically aligned or transcribed notes, which matches the renderer side of the explicit chain.

### A4. Multi-aspect conditioning (Maman et al., TASLP 2025) — VERIFIED
```latex
\bibitem{maman2025multiaspect}
B.~Maman, J.~Zeitler, M.~M\"{u}ller, and A.~H. Bermano, ``Multi-aspect conditioning for diffusion-based music synthesis: Enhancing realism and acoustic control,'' \emph{IEEE Trans. Audio, Speech, Lang. Process.}, vol.~33, pp. 68--81, 2025, doi: 10.1109/TASLP.2024.3507553.
```
- DOI: 10.1109/TASLP.2024.3507553 (IEEE Xplore 10771710; open access, CC BY).
- **What they did.** Built a diffusion symbolic→audio synthesizer trained on authentic audio. The note targets come from MIDI-aligned scores and from automatic multi-instrument transcription. The model is conditioned on notes, instrumentation, performance and acoustics.
- **What they found.** Training on transcription-derived targets for real recordings improved realism. Listening tests and FAD-based version similarity confirmed acoustic control (the abstract gives no number).
- **Relevance.** This is the strongest peer-reviewed precedent for training a note-conditioned renderer on *transcribed* notes from real audio, which is the study's Basic Pitch setting.

### A5. DDSP (ICLR 2020) — VERIFIED
```latex
\bibitem{engel2020ddsp}
J.~Engel, L.~Hantrakul, C.~Gu, and A.~Roberts, ``{DDSP}: Differentiable digital signal processing,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2020. [Online]. Available: https://openreview.net/forum?id=B1x1ma4tDr
```
- URL: https://openreview.net/forum?id=B1x1ma4tDr (via iclr.cc/virtual_2020/poster_B1x1ma4tDr.html); arXiv:2001.04643. Caution: mlanthology lists a different ID (wRx3STgZ6ybW). Use the ID from the official iclr.cc page.
- **What they did.** Built differentiable oscillators, filters and reverb that are driven by neural networks.
- **What they found.** High-fidelity synthesis without large autoregressive models or adversarial losses. It also gives independent pitch and loudness control and extrapolates to pitches not seen in training.
- **Relevance.** Background for interpretable, pitch-controlled rendering, and the base of MIDI-DDSP.

### A6. MIDI-DDSP (ICLR 2022) — VERIFIED
```latex
\bibitem{wu2022mididdsp}
Y.~Wu, E.~Manilow, Y.~Deng, R.~Swavely, K.~Kastner, T.~Cooijmans, A.~Courville, C.-Z.~A. Huang, and J.~Engel, ``{MIDI-DDSP}: Detailed control of musical performance via hierarchical modeling,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2022. [Online]. Available: https://openreview.net/forum?id=UseMOjWENv
```
- URL: https://openreview.net/forum?id=UseMOjWENv (via iclr.cc/virtual/2022/oral/6967, an ICLR 2022 oral); arXiv:2112.09312.
- **What they did.** Built a three-level hierarchy: notes → performance attributes (vibrato, dynamics, articulation) → DDSP synthesis parameters. It uses learned priors at each level.
- **What they found.** Listening tests and quantitative experiments show it reconstructs audio with high fidelity and generates realistic audio from *novel note sequences*. That is a full notes→audio chain.
- **Relevance.** An explicit note-to-audio hierarchy. It works for monophonic instruments only, which contrasts with the study's polyphonic, multi-style setting.

### A7. Deep Performer (ICASSP 2022) — VERIFIED
```latex
\bibitem{dong2022deepperformer}
H.-W. Dong, C.~Zhou, T.~Berg-Kirkpatrick, and J.~McAuley, ``Deep {Performer}: Score-to-audio music performance synthesis,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2022, pp. 951--955, doi: 10.1109/ICASSP43922.2022.9747217.
```
- DOI: 10.1109/ICASSP43922.2022.9747217; arXiv:2202.06034.
- **What they did.** Built a TTS-style Transformer encoder–decoder for score→mel synthesis with polyphony handling and fine-grained note conditioning. They also released a violin dataset with estimated score–audio alignments.
- **What they found.** In a listening test on violin it was competitive with the baseline on pitch accuracy, timbre and noise. On piano it significantly outperformed the baseline in overall quality.
- **Relevance.** A score-to-audio renderer that relies on *estimated* alignments, i.e. imperfect note labels.

### A8. TTS knowledge for MIDI-to-audio (ICASSP 2023) — VERIFIED
```latex
\bibitem{shi2023miditoaudio}
X.~Shi, E.~Cooper, X.~Wang, J.~Yamagishi, and S.~Narayanan, ``Can knowledge of end-to-end text-to-speech models improve neural {MIDI}-to-audio synthesis systems?'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2023, pp. 1--5, doi: 10.1109/ICASSP49357.2023.10095848.
```
- DOI: 10.1109/ICASSP49357.2023.10095848; arXiv:2211.13868.
- **What they did.** Analysed and improved a TTS-based MIDI→mel→vocoder pipeline: feature computation, model choice, and joint training of the acoustic model and vocoder.
- **What they found.** Gains in naturalness in listening tests, plus pitch measurements. Mismatch between the separately trained stages was a key problem.
- **Relevance.** Evidence of a stage-mismatch problem inside a symbolic→audio chain.

### A9. MIDI-VALLE (ISMIR 2025) — VERIFIED
```latex
\bibitem{tang2025midivalle}
J.~Tang, X.~Wang, Z.~Zhang, J.~Yamagishi, G.~Wiggins, and G.~Fazekas, ``{MIDI-VALLE}: Improving expressive piano performance synthesis through neural codec language modelling,'' in \emph{Proc. 26th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, 2025, doi: 10.5281/zenodo.17706538.
```
- DOI: 10.5281/zenodo.17706538 (concept DOI; versions are 10.5281/zenodo.17706539 and 10.5281/zenodo.17811447); arXiv:2507.08530.
- **What they did.** A codec language model for performance-MIDI→audio, conditioned on a reference audio and its MIDI.
- **What they found.** Over 75% lower FAD than a state-of-the-art baseline on ATEPP and MAESTRO. In the listening test it received 202 votes against 58 for the baseline. The authors note that synthesizers in two-stage pipelines "struggle to generalise across diverse MIDI sources".
- **Relevance.** Shows renderer brittleness to out-of-distribution MIDI. This is what happens when the renderer receives *composer-generated* rather than transcribed rolls.

### A10. Music ControlNet (TASLP 2024) — VERIFIED
```latex
\bibitem{wu2024musiccontrolnet}
S.-L. Wu, C.~Donahue, S.~Watanabe, and N.~J. Bryan, ``Music {ControlNet}: Multiple time-varying controls for music generation,'' \emph{IEEE/ACM Trans. Audio, Speech, Lang. Process.}, vol.~32, pp. 2692--2703, 2024, doi: 10.1109/TASLP.2024.3399026.
```
- DOI: 10.1109/TASLP.2024.3399026; arXiv:2311.07069.
- **What they did.** Applied ControlNet-style fine-tuning of a spectrogram diffusion model on melody, dynamics and rhythm controls extracted from training audio. It supports controls that are only partially specified in time.
- **What they found.** 49% more faithful to input melodies than MusicGen, with 35× fewer parameters and 11× less training data.
- **Relevance.** Time-varying, MIR-extracted conditioning of an audio diffusion model. It is an explicit-conditioning alternative that needs controls at inference.

### A11. MusicGen with melody conditioning (NeurIPS 2023) — VERIFIED
```latex
\bibitem{copet2023musicgen}
J.~Copet, F.~Kreuk, I.~Gat, T.~Remez, D.~Kant, G.~Synnaeve, Y.~Adi, and A.~D\'{e}fossez, ``Simple and controllable music generation,'' in \emph{Advances in Neural Information Processing Systems 36 (NeurIPS)}, 2023, pp. 47704--47720, doi: 10.52202/075280-2066.
```
- DOI: 10.52202/075280-2066 (Crossref: *Advances in Neural Information Processing Systems 36*, pp. 47704–47720). Page: https://proceedings.neurips.cc/paper_files/paper/2023/hash/94b472a1842cd7c56dcb125fb2765fbd-Abstract-Conference.html
- **What they did.** A single-stage LM over interleaved EnCodec tokens, trained on 20K h of licensed music, with optional chromagram (melody) conditioning.
- **What they found.** On MusicCaps, MusicGen-1.5B reached FAD_vgg 3.4 and OVL 80.74, with all sizes rated above the baselines in human tests. Melody conditioning raised chroma cosine similarity from 0.10 to 0.66 (1.5B model). The abstract explicitly avoids "cascading several models".
- **Relevance.** The standard example of explicit melody conditioning at inference, and of single-stage generation versus cascades. It also shows the data scale (20K h) that this study does not have.

### A12. JASCO (ISMIR 2024) — VERIFIED
```latex
\bibitem{tal2024jasco}
O.~Tal, A.~Ziv, I.~Gat, F.~Kreuk, and Y.~Adi, ``Joint audio and symbolic conditioning for temporally controlled text-to-music generation,'' in \emph{Proc. 25th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, San Francisco, CA, USA, 2024, doi: 10.5281/zenodo.14877325.
```
- DOI: 10.5281/zenodo.14877325 (concept 10.5281/zenodo.14877324); arXiv:2406.10970.
- **What they did.** Flow-matching text-to-music with local symbolic controls (chords, melody) and audio controls (drum stems). It uses information-bottleneck layers and temporal blurring.
- **What they found.** Generation quality comparable to the baselines, with significantly better and more versatile control. Shown with objective metrics and human studies.
- **Relevance.** Symbolic conditioning of a flow-matching audio generator. This is the "explicit at inference" design point.

### A13. JukeDrummer (ISMIR 2022) — VERIFIED
```latex
\bibitem{wu2022jukedrummer}
Y.-K. Wu, C.-Y. Chiu, and Y.-H. Yang, ``{JukeDrummer}: Conditional beat-aware audio-domain drum accompaniment generation via {Transformer} {VQ-VAE},'' in \emph{Proc. 23rd Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Bengaluru, India, 2022, doi: 10.5281/zenodo.7316628.
```
- DOI: 10.5281/zenodo.7316628 (concept 10.5281/zenodo.7316627); arXiv:2210.06007.
- **What they did.** A Transformer over VQ-VAE codes generates an audio drum track for drumless input. Beat-tracking features (MIR-extracted structure) are injected as embeddings.
- **What they found.** Adding beat information gave rhythmically and stylistically more consistent drums in objective and subjective tests.
- **Relevance.** An early example of injecting MIR-derived structure into an audio-domain generator.

### A14. Mustango (NAACL 2024) — VERIFIED
```latex
\bibitem{melechovsky2024mustango}
J.~Melechovsky, Z.~Guo, D.~Ghosal, N.~Majumder, D.~Herremans, and S.~Poria, ``Mustango: Toward controllable text-to-music generation,'' in \emph{Proc. 2024 Conf. North Amer. Chapter Assoc. Comput. Linguistics: Human Lang. Technol. (NAACL-HLT), Vol. 1 (Long Papers)}, 2024, pp. 8293--8316, doi: 10.18653/v1/2024.naacl-long.459.
```
- DOI: 10.18653/v1/2024.naacl-long.459; arXiv:2311.08355.
- **What they did.** A latent diffusion text-to-music model with "MuNet", which steers generation with chord, beat, tempo and key conditions predicted from text. They also built MusicBench (52K items) through MIR-based augmentation.
- **What they found.** State-of-the-art quality, with controllability through music-specific prompts that "greatly outperforms" MusicGen and AudioLDM2.
- **Relevance.** Shows explicit music-theory conditions inside a diffusion generator, and MIR-derived labels as supervision.

### A15. U-MusT: cascade vs direct cross-modal generation (TASLP 2026) — VERIFIED
```latex
\bibitem{jung2026umust}
J.~Jung, D.~Kim, S.~Lee, S.~Cho, H.~Soh, I.~Bukey, C.~Donahue, and D.~Jeong, ``{U-MusT}: A unified framework for cross-modal translation of score images, symbolic music, and performance audio,'' \emph{IEEE Trans. Audio, Speech, Lang. Process.}, vol.~34, pp. 1876--1891, 2026, doi: 10.1109/TASLPRO.2025.3648794.
```
- DOI: 10.1109/TASLPRO.2025.3648794 (IEEE Xplore 11316398); arXiv:2505.12863, where the title is "Unified cross-modal translation of score images, symbolic music, and performance audio". Use the published title above.
- **What they did.** A single tokenized encoder–decoder for score-image/MIDI/audio translation, trained on 1,300+ h of paired data. They compared a multi-stage cascade (image→MusicXML→MIDI→audio) with direct image→audio generation.
- **What they found.** On BPSD the cascade had *higher* onset F1 (50.91 / 70.40 / 79.96 at 50 / 100 / 200 ms, against 48.36 / 64.63 / 74.92) but *worse* FAD (0.137 against 0.081). The authors attribute the cascade's dissonant, "off-sounding" passages to errors from the upstream stage.
- **Relevance.** This is the most direct published evidence of the explicit/implicit trade-off seen in this study: the cascade wins on note accuracy and loses on perceived audio quality, because errors propagate.

### A16. Cascaded diffusion and compounding error (JMLR 2022) — VERIFIED
```latex
\bibitem{ho2022cascaded}
J.~Ho, C.~Saharia, W.~Chan, D.~J. Fleet, M.~Norouzi, and T.~Salimans, ``Cascaded diffusion models for high fidelity image generation,'' \emph{J. Mach. Learn. Res.}, vol.~23, no.~47, pp. 1--33, 2022. [Online]. Available: https://jmlr.org/papers/v23/21-0635.html
```
- URL: https://jmlr.org/papers/v23/21-0635.html (no DOI; JMLR). arXiv:2106.15282.
- **What they did.** Chained a base diffusion model with super-resolution diffusion models.
- **What they found.** Sample quality "relies crucially on conditioning augmentation", i.e. corrupting the conditioning inputs during training, which "prevents compounding error during sampling". FIDs were 1.48 / 3.52 / 4.88 at 64 / 128 / 256 px.
- **Relevance.** The standard citation for train/test mismatch and compounding error in cascades. In this study, the renderer is trained on Basic Pitch rolls but tested on composer rolls. Conditioning augmentation is the textbook fix.

### A17. Compose & Embellish (ICASSP 2023) — VERIFIED
```latex
\bibitem{wu2023compose}
S.-L. Wu and Y.-H. Yang, ``Compose \& {Embellish}: Well-structured piano performance generation via a two-stage approach,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2023, pp. 1--5, doi: 10.1109/ICASSP49357.2023.10095098.
```
- DOI: 10.1109/ICASSP49357.2023.10095098; arXiv:2209.08212.
- **What they did.** A two-stage symbolic model: compose a lead sheet first, then embellish it with accompaniment and expression. The factorization allows pretraining on non-piano data.
- **What they found.** Halved the structureness gap between the previous state of the art and real performances.
- **Relevance.** A positive case for staged generation in the symbolic domain, as a counterpoint to A15/A16.

### A18. MuseCoco [arXiv-only] — VERIFIED
```latex
\bibitem{lu2023musecoco}
P.~Lu, X.~Xu, C.~Kang, B.~Yu, C.~Xing, X.~Tan, and J.~Bian, ``{MuseCoco}: Generating symbolic music from text,'' arXiv:2306.00110, 2023.
```
- URL: https://arxiv.org/abs/2306.00110 (no published version found; the arXiv record has no journal reference).
- **What they did.** Two-stage text→attributes→symbolic music.
- **What they found.** Musicality, controllability and overall score at least 1.27, 1.08 and 1.32 above baselines, and about 20% better objective control accuracy.
- **Relevance.** Optional: an example of a text-driven symbolic composer stage. Cite only if needed.

### A19. Basic Pitch (note source of the study) — VERIFIED
```latex
\bibitem{bittner2022basicpitch}
R.~M. Bittner, J.~J. Bosch, D.~Rubinstein, G.~Meseguer-Brocal, and S.~Ewert, ``A lightweight instrument-agnostic model for polyphonic note transcription and multipitch estimation,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2022, pp. 781--785, doi: 10.1109/ICASSP43922.2022.9746549.
```
- DOI: 10.1109/ICASSP43922.2022.9746549; arXiv:2203.09893.
- **What they did.** A lightweight, instrument-agnostic polyphonic transcriber that jointly predicts onsets, multipitch and note activations.
- **What they found.** Note estimation substantially better than a comparable baseline. Frame-level accuracy was only marginally below specialized state-of-the-art AMT systems.
- **Relevance.** Must cite: it is the transcription source of all note rolls in this study.

---

## B. Symbolic composer side (piano-roll / event models)

### B1. Symbolic music diffusion (ISMIR 2021) — VERIFIED
```latex
\bibitem{mittal2021symbolic}
G.~Mittal, J.~Engel, C.~Hawthorne, and I.~Simon, ``Symbolic music generation with diffusion models,'' in \emph{Proc. 22nd Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, 2021, doi: 10.5281/zenodo.5624363.
```
- DOI: 10.5281/zenodo.5624363 (concept 10.5281/zenodo.5624362); arXiv:2103.16091.
- **What they did.** Diffusion in the continuous latent space of a pretrained MusicVAE, applied to discrete note sequences.
- **What they found.** Strong unconditional generation and post-hoc infilling compared with autoregressive LMs on the same embeddings, and parallel non-autoregressive sampling.
- **Relevance.** The first diffusion composer for symbolic music.

### B2. Polyffusion (ISMIR 2023) — VERIFIED
```latex
\bibitem{min2023polyffusion}
L.~Min, J.~Jiang, G.~Xia, and J.~Zhao, ``Polyffusion: A diffusion model for polyphonic score generation with internal and external controls,'' in \emph{Proc. 24th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Milan, Italy, 2023, doi: 10.5281/zenodo.10265265.
```
- DOI: 10.5281/zenodo.10265265 (concept 10.5281/zenodo.10265264); arXiv:2307.10304.
- **What they did.** Image-like piano-roll diffusion with inpainting ("internal") and chord/texture cross-attention ("external") controls.
- **What they found.** Significantly outperformed Transformer and sampling-based baselines. Pretrained disentangled representations made more effective conditions.
- **Relevance.** The closest analogue to a piano-roll diffusion composer.

### B3. Music Transformer (ICLR 2019) — VERIFIED
```latex
\bibitem{huang2019musictransformer}
C.-Z.~A. Huang, A.~Vaswani, J.~Uszkoreit, I.~Simon, C.~Hawthorne, N.~Shazeer, A.~M. Dai, M.~D. Hoffman, M.~Dinculescu, and D.~Eck, ``Music {Transformer}: Generating music with long-term structure,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2019. [Online]. Available: https://openreview.net/forum?id=rJe4ShAcF7
```
- URL: https://openreview.net/forum?id=rJe4ShAcF7 (from mlanthology.org/iclr/2019/huang2019iclr-music; the iclr.cc/virtual/2019/poster/1008 page also links this forum but shows inconsistent page text). arXiv:1809.04281.
- **What they did.** Relative self-attention with memory linear in sequence length.
- **What they found.** Minute-long coherent compositions and state-of-the-art results on Piano-e-Competition.
- **Relevance.** The canonical Transformer composer.

### B4. Pop Music Transformer (ACM MM 2020) — VERIFIED
```latex
\bibitem{huang2020popmusic}
Y.-S. Huang and Y.-H. Yang, ``Pop music transformer: Beat-based modeling and generation of expressive pop piano compositions,'' in \emph{Proc. 28th ACM Int. Conf. Multimedia (MM)}, 2020, pp. 1180--1188, doi: 10.1145/3394171.3413671.
```
- DOI: 10.1145/3394171.3413671 (Crossref title: "Pop Music Transformer"; the full title was confirmed from Semantic Scholar's record, which also supplied the abstract).
- **What they did.** Imposed a metrical (beat–bar) structure on the Transformer input representation, while keeping local tempo changes.
- **What they found.** The resulting Pop Music Transformer composes pop piano with better rhythmic structure than existing Transformer models.
- **Relevance.** Standard symbolic-generation reference.

### B5. Multitrack Music Transformer (ICASSP 2023) — VERIFIED
```latex
\bibitem{dong2023mmt}
H.-W. Dong, K.~Chen, S.~Dubnov, J.~McAuley, and T.~Berg-Kirkpatrick, ``Multitrack music transformer,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2023, pp. 1--5, doi: 10.1109/ICASSP49357.2023.10094628.
```
- DOI: 10.1109/ICASSP49357.2023.10094628; arXiv:2207.06983.
- **What they did.** A compact multitrack event representation for Transformer generation.
- **What they found.** In the listening test it landed between two state-of-the-art systems, with large speed and memory savings. Its attention favours consonant intervals and notes 4N beats away.
- **Relevance.** A multi-instrument composer reference.

---

## C. Representation alignment and implicit symbolic/MIR supervision

### C1. REPA (ICLR 2025) — VERIFIED
```latex
\bibitem{yu2025repa}
S.~Yu, S.~Kwak, H.~Jang, J.~Jeong, J.~Huang, J.~Shin, and S.~Xie, ``Representation alignment for generation: Training diffusion transformers is easier than you think,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2025. [Online]. Available: https://proceedings.iclr.cc/paper_files/paper/2025/hash/d9e42b4d7163931f3689d6d6fbaa11d0-Abstract-Conference.html
```
- URL: the proceedings.iclr.cc link above (opened; ICLR 2025 oral). arXiv:2410.06940.
- **What they did.** Aligned projected noisy hidden states of a DiT or SiT with clean features from a frozen pretrained encoder (DINOv2), as a regularizer.
- **What they found.** SiT training was over 17.5× faster: it matched a 7M-step SiT-XL in under 400K steps. Final FID was 1.42 with CFG and guidance interval.
- **Relevance.** The method that the implicit path (MIDI-REPA) instantiates, with transcribed piano rolls as the "teacher".

### C2. MIDI-REPA [arXiv-only, central] — VERIFIED
```latex
\bibitem{yu2026midirepa}
S.-Z. Yu, F.-D. Tsai, and Y.-H. Yang, ``{MIDI-REPA}: Improving text-to-music generation with symbolic representation alignment,'' arXiv:2610.20967, 2026.
```
- URL: https://arxiv.org/abs/2610.20967 (v1, 2026-10-14; comment: "Submitted to ICASSP 2027"). The ID is correct and resolves to this title.
- **What they did.** Derived MIDI supervision with AMT on JamendoMIDI (49,034 training tracks, about 3,161 h). They aligned an intermediate layer of the 122M-parameter FluxAudio-S flow-matching DiT to the transcribed piano roll, using negative cosine loss with λ = 0.5 over the full timestep range. They studied what to align, where, and when.
- **What they found.** Best setup: a MuScriptor roll aligned at early block L2, giving SDD FAD 0.4947 and CLAP 0.2686, against 0.5275 and 0.2220 for the baseline. With **Basic Pitch** rolls, CLAP improved (0.2396) but FAD got *worse* than baseline (0.5363); the authors conclude that noisy symbolic targets can hurt quality. Early layers beat late ones. On the ATTM protocol the system went from FAD 0.757 to 0.497 and CLAP 0.088 to 0.315, using 14.2 against 25.8 GPU-hours on one RTX 3090.
- **Relevance.** The direct basis of the implicit path. Its Basic Pitch result is a key point of comparison, because this study also uses Basic Pitch.

### C3. MuseControlLite (ICML 2025) — VERIFIED
```latex
\bibitem{tsai2025musecontrollite}
F.-D. Tsai, S.-L. Wu, W.~Lee, S.-P. Yang, B.-R. Chen, H.-C. Cheng, and Y.-H. Yang, ``{MuseControlLite}: Multifunctional music generation with lightweight conditioners,'' in \emph{Proc. 42nd Int. Conf. Mach. Learn. (ICML)}, ser. PMLR, vol. 267, 2025, pp. 60266--60279. [Online]. Available: https://proceedings.mlr.press/v267/tsai25a.html
```
- URL: https://proceedings.mlr.press/v267/tsai25a.html (opened); arXiv:2506.18729.
- **What they did.** Lightweight decoupled cross-attention conditioners with rotary position embeddings, on top of the Stable Audio Open DiT. Controls were melody, rhythm and dynamics, plus inpainting and outpainting.
- **What they found.** Melody control accuracy rose from 56.6% to 61.1% with 6.75× fewer trainable parameters (85M), and controllability beat MusicGen-Large and Stable Audio Open ControlNet.
- **Relevance.** The explicit time-varying conditioning counterpart on a DiT. It needs controls at inference, unlike REPA.

### C4. Coco-Mulla (ISMIR 2024) — VERIFIED
```latex
\bibitem{lin2024cocomulla}
L.~Lin, G.~Xia, J.~Jiang, and Y.~Zhang, ``Content-based controls for music large language modeling,'' in \emph{Proc. 25th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, San Francisco, CA, USA, 2024, doi: 10.5281/zenodo.14877447.
```
- DOI: 10.5281/zenodo.14877447 (concept 10.5281/zenodo.14877446); arXiv:2310.17162.
- **What they did.** Parameter-efficient fine-tuning of MusicGen for chord, pitch and drum-track controls.
- **What they found.** High-quality controllable generation while tuning under 4% of parameters on fewer than 300 songs.
- **Relevance.** Symbolic content control under low data (also relevant to group E).

### C5. SongBloom (NeurIPS 2025) — VERIFIED
```latex
\bibitem{yang2025songbloom}
C.~Yang, S.~Wang, H.~Chen, W.~Tan, J.~Yu, and H.~Li, ``{SongBloom}: Coherent song generation via interleaved autoregressive sketching and diffusion refinement,'' in \emph{Advances in Neural Information Processing Systems 38 (NeurIPS)}, 2025, pp. 38500--38521, doi: 10.52202/085713-1150.
```
- DOI: 10.52202/085713-1150; arXiv:2506.07634.
- **What they did.** Interleaved autoregressive "sketch" generation with diffusion refinement for full songs.
- **What they found.** Beat existing methods on subjective and objective metrics and was comparable to commercial systems.
- **Relevance.** A modern sketch→render hybrid, i.e. a coarse plan followed by an acoustic renderer, trained end to end rather than as a symbolic chain.

### C6. ACE-Step: REPA with MERT/mHuBERT in a music DiT [arXiv-only tech report] — VERIFIED
```latex
\bibitem{gong2025acestep}
J.~Gong, S.~Zhao, S.~Wang, S.~Xu, and J.~Guo, ``{ACE-Step}: A step towards music generation foundation model,'' arXiv:2506.00045, 2025.
```
- URL: https://arxiv.org/abs/2506.00045
- **What they did.** A diffusion music foundation model (DCAE latent with a linear transformer) that uses REPA alignment to MERT and mHuBERT during training.
- **What they found.** REPA allowed "rapid convergence". The model generates up to 4 min of music in 20 s on an A100.
- **Relevance.** Shows REPA with *audio* SSL teachers in music. It is also the pretrained model used in this project's fine-tuning pilot.

### C7. AG-REPA [arXiv; accepted to ICML 2026 per the authors' comment] — VERIFIED
```latex
\bibitem{zhang2026agrepa}
P.~Zhang, T.~Xie, M.~Yang, and L.~Liu, ``{AG-REPA}: Causal layer selection for representation alignment in audio flow matching,'' arXiv:2603.01006, 2026 (accepted to ICML 2026).
```
- URL: https://arxiv.org/abs/2603.01006. No PMLR page was verified yet. Update to the PMLR v-number if it appears.
- **What they did.** Selected REPA layers by causal contribution (forward-only gate ablation) in audio flow matching on LibriSpeech and AudioSet.
- **What they found.** The layers that best store teacher information are not the ones that drive the velocity field ("store–contribute dissociation"). Aligning causally dominant layers beat standard REPA.
- **Relevance.** Supports the study's attention to *which* DiT layer is aligned.

### C8. Score-aware training with REPA under limited data [arXiv-only; ICME 2026 challenge] — VERIFIED
```latex
\bibitem{cheng2026scoreaware}
Y.-C. Cheng, T.-H. Huang, and C.-P. Tan, ``Making the most of limited data: Score-aware training for text-to-music generation,'' arXiv:2606.07387, 2026.
```
- URL: https://arxiv.org/abs/2606.07387
- **What they did.** A 450M FluxAudio system for the ICME 2026 Academic Text-to-Music (ATTM) challenge, trained from scratch on limited CC data. It uses CLAP-score-dependent noise schedules, filtering, and a REPA loss to CLAP and MuQ encoders.
- **What they found.** 2nd in both tracks on objective metrics, and 3rd in the Efficiency Track by MOS.
- **Relevance.** REPA as a data-efficiency tool in small-scale music training (also group E).

---

## D. Latent diffusion / DiT / flow backbones for music

### D1. Stable Audio (ICML 2024) — VERIFIED
```latex
\bibitem{evans2024fast}
Z.~Evans, C.~J. Carr, J.~Taylor, S.~H. Hawley, and J.~Pons, ``Fast timing-conditioned latent audio diffusion,'' in \emph{Proc. 41st Int. Conf. Mach. Learn. (ICML)}, ser. PMLR, vol. 235, 2024, pp. 12652--12665. [Online]. Available: https://proceedings.mlr.press/v235/evans24a.html
```
- URL: the PMLR link above (opened); arXiv:2402.04825.
- **What they did.** Latent diffusion over a fully convolutional VAE latent, with text and timing conditioning.
- **What they found.** Generates up to 95 s of 44.1 kHz stereo in 8 s on an A100, and was among the best on two public benchmarks.
- **Relevance.** The frozen-VAE latent-diffusion paradigm used by the renderer and the generator.

### D2. Stable Audio Open (ICASSP 2025) — VERIFIED
```latex
\bibitem{evans2025sao}
Z.~Evans, J.~D. Parker, C.~J. Carr, Z.~Zukowski, J.~Taylor, and J.~Pons, ``Stable {Audio} {Open},'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2025, pp. 1--5, doi: 10.1109/ICASSP49660.2025.10888461.
```
- DOI: 10.1109/ICASSP49660.2025.10888461; arXiv:2407.14358.
- **What they did.** An open-weights latent DiT text-to-audio model trained only on Creative Commons data.
- **What they found.** Competitive with the state of the art, with notably strong FD_openl3.
- **Relevance.** Open DiT backbone and VAE. It is also the base model for MuseControlLite.

### D3. Long-form music generation (ISMIR 2024) — VERIFIED
```latex
\bibitem{evans2024longform}
Z.~Evans, J.~D. Parker, C.~J. Carr, Z.~Zukowski, J.~Taylor, and J.~Pons, ``Long-form music generation with latent diffusion,'' in \emph{Proc. 25th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, San Francisco, CA, USA, 2024, doi: 10.5281/zenodo.14877365.
```
- DOI: 10.5281/zenodo.14877365 (concept 10.5281/zenodo.14877364); arXiv:2404.10301.
- **What they did.** A DiT on a highly downsampled continuous latent (21.5 Hz).
- **What they found.** Up to 4 min 45 s of music with coherent structure in subjective tests, and state-of-the-art quality and prompt-alignment metrics.
- **Relevance.** The DiT-on-VAE-latent design used in this study.

### D4. MusicLDM (ICASSP 2024) — VERIFIED
```latex
\bibitem{chen2024musicldm}
K.~Chen, Y.~Wu, H.~Liu, M.~Nezhurina, T.~Berg-Kirkpatrick, and S.~Dubnov, ``{MusicLDM}: Enhancing novelty in text-to-music generation using beat-synchronous mixup strategies,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2024, pp. 1206--1210, doi: 10.1109/ICASSP48485.2024.10447265.
```
- DOI: 10.1109/ICASSP48485.2024.10447265; arXiv:2308.01546.
- **What they did.** Adapted AudioLDM to music (retrained CLAP and HiFi-GAN). To address *limited music data* and plagiarism, they proposed beat-synchronous audio and latent mixup.
- **What they found.** Better quality and novelty, measured with new CLAP-based metrics.
- **Relevance.** Latent diffusion music under data scarcity (also group E).

### D5. AudioLDM 2 (TASLP 2024) — VERIFIED
```latex
\bibitem{liu2024audioldm2}
H.~Liu, Y.~Yuan, X.~Liu, X.~Mei, Q.~Kong, Q.~Tian, Y.~Wang, W.~Wang, Y.~Wang, and M.~D. Plumbley, ``{AudioLDM} 2: Learning holistic audio generation with self-supervised pretraining,'' \emph{IEEE/ACM Trans. Audio, Speech, Lang. Process.}, vol.~32, pp. 2871--2883, 2024, doi: 10.1109/TASLP.2024.3399607.
```
- DOI: 10.1109/TASLP.2024.3399607; arXiv:2308.05734.
- **What they did.** A "language of audio" built on AudioMAE features. A GPT-2 model maps conditions to it, and a latent diffusion model generates audio from it.
- **What they found.** State-of-the-art or competitive results on text-to-audio, text-to-music and text-to-speech.
- **Relevance.** Shows the benefit of SSL representations inside diffusion audio generation, a conceptual relative of REPA.

### D6. Moûsai (ACL 2024) — VERIFIED
```latex
\bibitem{schneider2024mousai}
F.~Schneider, O.~Kamal, Z.~Jin, and B.~Sch\"{o}lkopf, ``Mo\^{u}sai: Efficient text-to-music diffusion models,'' in \emph{Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (ACL), Vol. 1 (Long Papers)}, 2024, pp. 8050--8068, doi: 10.18653/v1/2024.acl-long.437.
```
- DOI: 10.18653/v1/2024.acl-long.437. The arXiv title (2301.11757) differs: "Moûsai: Text-to-music generation with long-context latent diffusion". Use the ACL title above.
- **What they did.** A cascaded two-stage latent diffusion model for 48 kHz stereo music.
- **What they found.** Multi-minute generation with real-time inference on a single consumer GPU.
- **Relevance.** A small-compute latent diffusion music backbone.

### D7. Noise2Music [arXiv-only] — VERIFIED
```latex
\bibitem{huang2023noise2music}
Q.~Huang, D.~S. Park, T.~Wang, T.~I. Denk, A.~Ly, N.~Chen, Z.~Zhang, Z.~Zhang, J.~Yu, C.~Frank, J.~Engel, Q.~V. Le, W.~Chan, Z.~Chen, and W.~Han, ``{Noise2Music}: Text-conditioned music generation with diffusion models,'' arXiv:2302.03917, 2023.
```
- URL: https://arxiv.org/abs/2302.03917 (no journal reference in the arXiv record).
- **What they did.** A generator diffusion model produces an intermediate representation (a low-fidelity audio or spectrogram), and a cascader diffusion model renders it to high fidelity.
- **What they found.** Faithful to genre, tempo, instrument and mood prompts. It reached FAD 2.1 on MusicCaps, the best in the MusicGen comparison table.
- **Relevance.** An audio-domain generator→renderer cascade.

### D8. MusicLM [arXiv-only] — VERIFIED
```latex
\bibitem{agostinelli2023musiclm}
A.~Agostinelli, T.~I. Denk, Z.~Borsos, J.~Engel, M.~Verzetti, A.~Caillon, Q.~Huang, A.~Jansen, A.~Roberts, M.~Tagliasacchi, M.~Sharifi, N.~Zeghidour, and C.~Frank, ``{MusicLM}: Generating music from text,'' arXiv:2301.11325, 2023.
```
- URL: https://arxiv.org/abs/2301.11325
- **What they did.** Hierarchical sequence-to-sequence generation (semantic tokens, then acoustic tokens) at 24 kHz. They released MusicCaps (5.5K examples).
- **What they found.** Beat prior systems on quality and text adherence, and can be conditioned on a melody (hummed or whistled).
- **Relevance.** A hierarchical semantic→acoustic cascade, and a melody-conditioning precedent.

### D9. DiT (ICCV 2023) — VERIFIED
```latex
\bibitem{peebles2023dit}
W.~Peebles and S.~Xie, ``Scalable diffusion models with transformers,'' in \emph{Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)}, 2023, pp. 4172--4182, doi: 10.1109/ICCV51070.2023.00387.
```
- DOI: 10.1109/ICCV51070.2023.00387; arXiv:2212.09748.
- **What they did.** Transformer backbone on latent patches.
- **What they found.** Higher Gflops gave consistently lower FID. DiT-XL/2 reached FID 2.27 on ImageNet 256.
- **Relevance.** The backbone architecture. Its scaling behaviour also explains why a small DiT is the bottleneck under limited data.

### D10. Flow Matching (ICLR 2023) — VERIFIED
```latex
\bibitem{lipman2023flow}
Y.~Lipman, R.~T.~Q. Chen, H.~Ben-Hamu, M.~Nickel, and M.~Le, ``Flow matching for generative modeling,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2023. [Online]. Available: https://openreview.net/forum?id=PqvMRDCJT9t
```
- URL: https://openreview.net/forum?id=PqvMRDCJT9t (via iclr.cc/virtual/2023/poster/11309); arXiv:2210.02747.
- **What they did / found.** Simulation-free continuous normalizing flow (CNF) training by regressing vector fields. Optimal-transport paths gave faster training and sampling and better generalization than diffusion paths.

### D11. Rectified Flow (ICLR 2023) — VERIFIED
```latex
\bibitem{liu2023rectified}
X.~Liu, C.~Gong, and Q.~Liu, ``Flow straight and fast: Learning to generate and transfer data with rectified flow,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2023. [Online]. Available: https://openreview.net/forum?id=XVjTT1nw5z
```
- URL: https://openreview.net/forum?id=XVjTT1nw5z (via iclr.cc/virtual/2023/poster/11266); arXiv:2209.03003.
- **What they did / found.** Learns ODEs along straight paths between noise and data. "Reflow" gives near-straight flows that work even with a single Euler step.
- **Relevance (D10–D11).** Cite whichever matches the study's training objective (velocity or flow objective).

---

## E. Limited data, small-scale training, scratch vs pretrained

No dedicated peer-reviewed study was found that compares from-scratch training with fine-tuning for audio text-to-music on small data. The closest evidence is below, plus C4 (Coco-Mulla, under 300 songs), C8 (score-aware REPA) and D4 (MusicLDM mixup).

### E1. Pretrained AudioLDM for small-scale sound generation (EUSIPCO 2023) — VERIFIED
```latex
\bibitem{yuan2023leveraging}
Y.~Yuan, H.~Liu, J.~Liang, X.~Liu, M.~D. Plumbley, and W.~Wang, ``Leveraging pre-trained {AudioLDM} for sound generation: A benchmark study,'' in \emph{Proc. 31st Eur. Signal Process. Conf. (EUSIPCO)}, 2023, pp. 765--769, doi: 10.23919/EUSIPCO58844.2023.10289975.
```
- DOI: 10.23919/EUSIPCO58844.2023.10289975; arXiv:2303.03857.
- **What they did.** Benchmarked fine-tuning a pretrained AudioLDM against training from scratch on several sound datasets.
- **What they found.** Pretraining helps, especially in data-scarce settings where scratch models overfit.
- **Relevance.** Peer-reviewed support for the pretrained/fine-tune path at small data. It covers sound, not music.

### E2. Training-efficient text-to-music with state-space models [arXiv; submitted to TASLP] — VERIFIED
```latex
\bibitem{lee2026ssm}
W.-J. Lee, F.-C. Hsieh, X.~Chen, F.-D. Tsai, and Y.-H. Yang, ``Training-efficient text-to-music generation with state-space modeling,'' arXiv:2601.14786, 2026.
```
- URL: https://arxiv.org/abs/2601.14786
- **What they did.** Trained text-to-music models from scratch on 457 h of CC-licensed music, at the parameter budget of MusicGen-small (about 300M).
- **What they found.** Competitive with MusicGen-small using 9% of its FLOPs and 2% of its training data.
- **Relevance.** Small-data, from-scratch text-to-music at a scale comparable to this study (202.6 h).

### E3. ICME 2026 ATTM challenge entry: batch clustering under low data [arXiv-only] — VERIFIED
```latex
\bibitem{yoshida2026attm}
S.~Yoshida, Y.-H. Chen, and S.~Fukayama, ``{UT-AISTimprt} submission for {ICME} 2026 grand challenge on academic text-to-music generation,'' arXiv:2607.01669, 2026.
```
- URL: https://arxiv.org/abs/2607.01669 (comment: accepted to the ICME 2026 Grand Challenge).
- **What they did / found.** Studied mini-batch clustering by text or audio embeddings in low-data, small-model text-to-music. Text-embedding clusters gave better objective metrics; more clusters gave more coherent structure in listening tests.
- **Relevance.** Optional context on the "academic-scale" from-scratch regime.

---

## F. Evaluation metrics (supporting; not requested but used by the study)

### F1. Fréchet Audio Distance (Interspeech 2019) — VERIFIED
```latex
\bibitem{kilgour2019fad}
K.~Kilgour, M.~Zuluaga, D.~Roblek, and M.~Sharifi, ``Fr\'{e}chet audio distance: A reference-free metric for evaluating music enhancement algorithms,'' in \emph{Proc. Interspeech}, 2019, pp. 2350--2354, doi: 10.21437/Interspeech.2019-2219.
```
- DOI: 10.21437/Interspeech.2019-2219.
- **What they found.** FAD correlated with human perception at r = 0.52, against 0.39 for SDR.

### F2. KAD [arXiv; ICML 2025 workshop oral] — VERIFIED
```latex
\bibitem{chung2025kad}
Y.~Chung, P.~Eu, J.~Lee, K.~Choi, J.~Nam, and B.~S. Chon, ``{KAD}: No more {FAD}! {An} effective and efficient evaluation metric for audio generation,'' arXiv:2502.15602, 2025.
```
- URL: https://arxiv.org/abs/2502.15602. No archival proceedings found; the ICML 2025 listing is a workshop ("AI Heard That!").
- **What they did / found.** An MMD-based, unbiased, distribution-free metric that converges faster at small sample sizes and aligns better with human judgments than FAD.

### F3. Meta Audiobox Aesthetics [arXiv-only] — VERIFIED
```latex
\bibitem{tjandra2025aesthetics}
A.~Tjandra, Y.-C. Wu, B.~Guo, J.~Hoffman, B.~Ellis, A.~Vyas, B.~Shi, S.~Chen, M.~Le, N.~Zacharov, C.~Wood, A.~Lee, and W.-N. Hsu, ``Meta {Audiobox} {Aesthetics}: Unified automatic quality assessment for speech, music, and sound,'' arXiv:2502.05139, 2025.
```
- URL: https://arxiv.org/abs/2502.05139
- **What they did / found.** No-reference predictors on four aesthetic axes, comparable or superior to existing methods against human MOS.

---

## Not included or not verified

- **SongComposer.** Not searched or verified in this pass.
- **KL-PaSST.** No standalone paper was verified. It is typically cited through PaSST (Koutini et al., Interspeech 2022), which was not verified here.
- **HunyuanVideo-Foley (REPA in audio, arXiv:2508.16930).** Seen in search results but not opened.
- **Exposure bias / scheduled sampling (Bengio et al., NeurIPS 2015).** Not verified. A16 (Ho et al., JMLR) and A15 (U-MusT) are used instead as the error-propagation evidence.

---

## Most important papers for this study's Related Work (12)

1. **MIDI-REPA [C2]**. The implicit method itself. Its finding that Basic Pitch targets help CLAP but hurt FAD, while early layers work best, is directly comparable to this study's setup.
2. **REPA [C1]**. The general alignment principle and its training-efficiency argument (17.5× faster).
3. **Wave2Midi2Wave / MAESTRO [A1]**. The original explicit transcribe→compose→synthesize chain with notes as the interface.
4. **Spectrogram diffusion [A2]**. A note-conditioned diffusion renderer evaluated with re-transcription note F1. It is the precedent for the renderer and for the note-F1 metric.
5. **Maman et al., TASLP 2025 [A4]** (and ICASSP 2024 [A3]). A diffusion renderer trained on *transcribed* notes from real audio, which is the study's renderer-training regime.
6. **U-MusT, TASLP 2026 [A15]**. Peer-reviewed cascade-vs-direct evidence: the cascade gives better note F1 and worse FAD because errors propagate. This mirrors the study's explicit/implicit trade-off.
7. **Cascaded diffusion, JMLR 2022 [A16]**. Compounding error and train/test mismatch in cascades, plus conditioning augmentation as the remedy. It explains why the chain degrades on composer-generated rolls.
8. **Basic Pitch [A19]**. The note source. It must be cited, and its noise level is central to both paths.
9. **MusicGen [A11]**. Explicit melody conditioning at inference (chroma similarity 0.10 to 0.66) and the 20K-hour data scale, as a contrast to this study's limited data.
10. **Music ControlNet [A10] / MuseControlLite [C3]**. Explicit time-varying symbolic/MIR control of diffusion generators. These are the main alternatives to implicit alignment.
11. **Stable Audio / Long-form DiT [D1, D3] + DiT [D9]**. The frozen-VAE latent DiT backbone used by both paths.
12. **MusicLDM [D4] / Yuan et al. EUSIPCO 2023 [E1] / Lee et al. 2026 [E2]**. The limited-data framing: data scarcity in music latent diffusion, pretrained versus scratch training at small scale, and from-scratch training on about 457 h.
