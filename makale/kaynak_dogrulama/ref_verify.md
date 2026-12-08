# Bibliography verification (2026-12-08)

Sources: Crossref API (`api.crossref.org/works/<doi>`), arXiv API (`export.arxiv.org/api/query`), Zenodo API (`zenodo.org/api/records/<id>`) plus the Zenodo PDFs for ISMIR page numbers, iclr.cc / proceedings.iclr.cc / neurips.cc pages, and the OpenReview search API (Vocos). DBLP and openreview.net forum pages were bot-blocked, so they were not used.

Note on journal names: in 2025 IEEE/ACM TASLP became **IEEE Transactions on Audio, Speech and Language Processing** (new ISSN 2998-4173). Crossref gives the old name "IEEE/ACM Trans. Audio, Speech, Lang. Process." (ISSN 2329-9290) for vol. 32 (2024). It gives the new name, without ACM, for vol. 33 (2025) and vol. 34 (2026).

| # | Reference | Status | Venue / details confirmed | Problems in current entry | Confirmation URL |
|---|---|---|---|---|---|
| 1 | Siuzdak, Vocos | CORRECTED | ICLR 2024 (poster). No DOI | Cited as an arXiv preprint, but it was published at ICLR 2024 | https://proceedings.iclr.cc/paper_files/paper/2024/hash/6db0903efdfe9b1bbafb015c10990b78-Abstract-Conference.html ; https://iclr.cc/virtual/2024/poster/17530 (OpenReview id vY9nzQmQBw) |
| 2 | Hawthorne et al., MAESTRO | VERIFIED | ICLR 2019 (oral). 9 authors: Hawthorne, Stasyuk, Roberts, Simon, Huang, Dieleman, Elsen, Engel, Eck. No DOI | None ("et al." is fine) | https://iclr.cc/virtual/2019/poster/672 ; https://openreview.net/forum?id=r1lYRjC9F7 ; arXiv:1810.12247 |
| 3 | Hawthorne et al., Spectrogram diffusion | VERIFIED + DOI added | Proc. 23rd ISMIR, Bengaluru, 2022, pp. 598-607, DOI 10.5281/zenodo.7316734 | Pages and DOI were missing. Zenodo lists "Joshua Gardner" (the PDF says "Josh") | https://zenodo.org/records/7316734 (pages read from the PDF footers) |
| 4 | Maman et al., Performance conditioning | CORRECTED | Proc. IEEE ICASSP 2024, pp. 5045-5049, DOI 10.1109/ICASSP48485.2024.10445979 | Cited as an arXiv preprint, but it was published at ICASSP 2024 | https://api.crossref.org/works/10.1109/ICASSP48485.2024.10445979 |
| 5 | Maman et al., Multi-aspect conditioning | VERIFIED (journal name corrected) | IEEE Trans. Audio, Speech Lang. Process., vol. 33, pp. 68-81, 2025, DOI 10.1109/TASLP.2024.3507553 | Vol. 33 is published under the new name without "ACM" (minor) | https://api.crossref.org/works/10.1109/TASLP.2024.3507553 |
| 6 | Wu et al., Music ControlNet | VERIFIED | IEEE/ACM TASLP, vol. 32, pp. 2692-2703, 2024, DOI 10.1109/TASLP.2024.3399026 | None | https://api.crossref.org/works/10.1109/TASLP.2024.3399026 |
| 7 | Yu, Tsai, Yang, MIDI-REPA | VERIFIED (preprint) | arXiv:2610.20967, submitted 2026-10-14. Authors: Song-Ze Yu, Fang-Duo Tsai, Yi-Hsuan Yang. The arXiv comment says "Submitted to ICASSP 2027". No accepted venue yet | None. Cite as a preprint | https://arxiv.org/abs/2610.20967 |
| 8 | Jung et al., U-MusT | VERIFIED | IEEE Trans. Audio, Speech Lang. Process., vol. 34, pp. 1876-1891, 2026, DOI 10.1109/TASLPRO.2025.3648794. All 8 authors match | None | https://api.crossref.org/works/10.1109/TASLPRO.2025.3648794 |
| 9 | Vasquez, Lewis, MelNet | VERIFIED (preprint) | arXiv:1906.01083 (2019). No peer-reviewed version found; it was only submitted to ICLR 2020 | None | https://arxiv.org/abs/1906.01083 |
| 10 | Bai et al., Seed-Music | VERIFIED (tech report) | arXiv:2409.09214 (2024), ByteDance Seed technical report with 38 authors. No peer-reviewed venue | None | https://arxiv.org/abs/2409.09214 |
| 11 | Peebles, Xie, DiT | VERIFIED | Proc. IEEE/CVF ICCV 2023, pp. 4172-4182, DOI 10.1109/ICCV51070.2023.00387 | None | https://api.crossref.org/works/10.1109/ICCV51070.2023.00387 |
| 12 | Kilgour et al., FAD | VERIFIED + pages | Proc. Interspeech 2019, pp. 2350-2354, DOI 10.21437/Interspeech.2019-2219. Full title: "Fréchet Audio Distance: A Reference-Free Metric for Evaluating Music Enhancement Algorithms" | Pages added | https://api.crossref.org/works/10.21437/Interspeech.2019-2219 |
| 13 | Huang et al., Aligning TTM evaluation | CORRECTED | Proc. 26th ISMIR, Daejeon, 2025, pp. 174-181, DOI 10.5281/zenodo.17811347 | Cited as an arXiv preprint, but it was published at ISMIR 2025 | https://zenodo.org/records/17811347 (pages read from the PDF footers) ; https://ismir2025program.ismir.net/poster_314.html |
| 14 | Gui et al., Adapting FAD | VERIFIED + pages | Proc. IEEE ICASSP 2024, pp. 1331-1335, DOI 10.1109/ICASSP48485.2024.10446663 | Pages added | https://api.crossref.org/works/10.1109/ICASSP48485.2024.10446663 |
| 15 | Grötschla et al., Benchmarking | VERIFIED | Proc. IEEE ICASSP 2025, pp. 1-5, DOI 10.1109/ICASSP49660.2025.10887745. Third author is "Luca A. Lanzendörfer" | None | https://api.crossref.org/works/10.1109/ICASSP49660.2025.10887745 |
| 16 | Zhang et al., Aesthetics to preferences | VERIFIED | Proc. IEEE 35th Int. Workshop on Machine Learning for Signal Processing (MLSP), 2025, pp. 1-6, DOI 10.1109/MLSP62443.2025.11204254 | None | https://api.crossref.org/works/10.1109/MLSP62443.2025.11204254 |
| 17 | Kingma, Welling, VAE | VERIFIED | 2nd ICLR, 2014. No DOI; cite arXiv:1312.6114 | None | https://dare.uva.nl/id/cf65ba0f-d88f-4a49-8ebd-3a7fce86edd7 ; arXiv:1312.6114 |
| 18 | Gong et al., ACE-Step 1.5 | CORRECTED | arXiv:2602.00744 (2026). Authors: Junmin Gong, Yulin Song, Wenxiao Zhao, Sen Wang, Shengyuan Xu, Jing Guo, **Xuerui Yang**. No peer-reviewed venue found | The 7th author, Xuerui Yang, is missing | https://arxiv.org/abs/2602.00744 |
| 19 | Bittner et al., Basic Pitch | VERIFIED + pages | Proc. IEEE ICASSP 2022, pp. 781-785, DOI 10.1109/ICASSP43922.2022.9746549 | Pages added | https://api.crossref.org/works/10.1109/ICASSP43922.2022.9746549 |
| 20 | Liu, Gong, Liu, Rectified flow | VERIFIED | ICLR 2023 (notable top 25%). No DOI | None | https://iclr.cc/virtual/2023/poster/11266 ; https://openreview.net/forum?id=XVjTT1nw5z |
| 21 | Lipman et al., Flow matching | VERIFIED | ICLR 2023. The 5th author is listed as "Matt Le" on arXiv and "Matthew Le" on iclr.cc | None | https://iclr.cc/virtual/2023/poster/11309 ; https://openreview.net/forum?id=PqvMRDCJT9t |
| 22 | Ho, Salimans, CFG | VERIFIED | arXiv:2207.12598 (2022). A short version appeared at the NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications (oral) | None | https://arxiv.org/abs/2207.12598 ; https://neurips.cc/virtual/2021/48591 |
| 23 | Yang, Lerch | VERIFIED + issue | Neural Comput. Appl., vol. 32, no. 9, pp. 4773-4784, May 2020 (online 2018-11-03), DOI 10.1007/s00521-018-3849-7 | Issue number added | https://api.crossref.org/works/10.1007/s00521-018-3849-7 |

## Ready-to-paste IEEE `\bibitem` entries

```latex
\bibitem{siuzdak2024vocos}
H. Siuzdak, ``Vocos: Closing the gap between time-domain and Fourier-based neural vocoders for high-quality audio synthesis,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2024. [Online]. Available: https://openreview.net/forum?id=vY9nzQmQBw

\bibitem{hawthorne2019maestro}
C. Hawthorne, A. Stasyuk, A. Roberts, I. Simon, C.-Z. A. Huang, S. Dieleman, E. Elsen, J. Engel, and D. Eck, ``Enabling factorized piano music modeling and generation with the MAESTRO dataset,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2019. [Online]. Available: https://openreview.net/forum?id=r1lYRjC9F7

\bibitem{hawthorne2022spectrogram}
C. Hawthorne, I. Simon, A. Roberts, N. Zeghidour, J. Gardner, E. Manilow, and J. Engel, ``Multi-instrument music synthesis with spectrogram diffusion,'' in \emph{Proc. 23rd Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Bengaluru, India, 2022, pp. 598--607, doi: 10.5281/zenodo.7316734.

\bibitem{maman2024performance}
B. Maman, J. Zeitler, M. M\"uller, and A. H. Bermano, ``Performance conditioning for diffusion-based multi-instrument music synthesis,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2024, pp. 5045--5049, doi: 10.1109/ICASSP48485.2024.10445979.

\bibitem{maman2025multiaspect}
B. Maman, J. Zeitler, M. M\"uller, and A. H. Bermano, ``Multi-aspect conditioning for diffusion-based music synthesis: Enhancing realism and acoustic control,'' \emph{IEEE Trans. Audio, Speech, Lang. Process.}, vol. 33, pp. 68--81, 2025, doi: 10.1109/TASLP.2024.3507553.

\bibitem{wu2024controlnet}
S.-L. Wu, C. Donahue, S. Watanabe, and N. J. Bryan, ``Music ControlNet: Multiple time-varying controls for music generation,'' \emph{IEEE/ACM Trans. Audio, Speech, Lang. Process.}, vol. 32, pp. 2692--2703, 2024, doi: 10.1109/TASLP.2024.3399026.

\bibitem{yu2026midirepa}
S.-Z. Yu, F.-D. Tsai, and Y.-H. Yang, ``MIDI-REPA: Improving text-to-music generation with symbolic representation alignment,'' 2026, \emph{arXiv:2610.20967}.

\bibitem{jung2026umust}
J. Jung, D. Kim, S. Lee, S. Cho, H. Soh, I. Bukey, C. Donahue, and D. Jeong, ``U-MusT: A unified framework for cross-modal translation of score images, symbolic music, and performance audio,'' \emph{IEEE Trans. Audio, Speech, Lang. Process.}, vol. 34, pp. 1876--1891, 2026, doi: 10.1109/TASLPRO.2025.3648794.

\bibitem{vasquez2019melnet}
S. Vasquez and M. Lewis, ``MelNet: A generative model for audio in the frequency domain,'' 2019, \emph{arXiv:1906.01083}.

\bibitem{bai2024seedmusic}
Y. Bai \emph{et al.}, ``Seed-Music: A unified framework for high quality and controlled music generation,'' ByteDance Seed, Tech. Rep., 2024, \emph{arXiv:2409.09214}.

\bibitem{peebles2023dit}
W. Peebles and S. Xie, ``Scalable diffusion models with transformers,'' in \emph{Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)}, 2023, pp. 4172--4182, doi: 10.1109/ICCV51070.2023.00387.

\bibitem{kilgour2019fad}
K. Kilgour, M. Zuluaga, D. Roblek, and M. Sharifi, ``Fr\'echet audio distance: A reference-free metric for evaluating music enhancement algorithms,'' in \emph{Proc. Interspeech}, 2019, pp. 2350--2354, doi: 10.21437/Interspeech.2019-2219.

\bibitem{huang2025aligning}
Y. Huang, Z. Novack, K. Saito, J. Shi, S. Watanabe, Y. Mitsufuji, J. Thickstun, and C. Donahue, ``Aligning text-to-music evaluation with human preferences,'' in \emph{Proc. 26th Int. Soc. Music Inf. Retrieval Conf. (ISMIR)}, Daejeon, South Korea, 2025, pp. 174--181, doi: 10.5281/zenodo.17811347.

\bibitem{gui2024adapting}
A. Gui, H. Gamper, S. Braun, and D. Emmanouilidou, ``Adapting Fr\'echet audio distance for generative music evaluation,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2024, pp. 1331--1335, doi: 10.1109/ICASSP48485.2024.10446663.

\bibitem{grotschla2025benchmarking}
F. Gr\"otschla, A. Solak, L. A. Lanzend\"orfer, and R. Wattenhofer, ``Benchmarking music generation models and metrics via human preference studies,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2025, pp. 1--5, doi: 10.1109/ICASSP49660.2025.10887745.

\bibitem{zhang2025aesthetics}
H. Zhang, J. Liang, H. Phan, W. Wang, and E. Benetos, ``From aesthetics to human preferences: Comparative perspectives of evaluating text-to-music systems,'' in \emph{Proc. IEEE 35th Int. Workshop Mach. Learn. Signal Process. (MLSP)}, 2025, pp. 1--6, doi: 10.1109/MLSP62443.2025.11204254.

\bibitem{kingma2014vae}
D. P. Kingma and M. Welling, ``Auto-encoding variational Bayes,'' in \emph{Proc. 2nd Int. Conf. Learn. Represent. (ICLR)}, 2014, \emph{arXiv:1312.6114}.

\bibitem{gong2026acestep15}
J. Gong, Y. Song, W. Zhao, S. Wang, S. Xu, J. Guo, and X. Yang, ``ACE-Step 1.5: Pushing the boundaries of open-source music generation,'' 2026, \emph{arXiv:2602.00744}.

\bibitem{bittner2022basicpitch}
R. M. Bittner, J. J. Bosch, D. Rubinstein, G. Meseguer-Brocal, and S. Ewert, ``A lightweight instrument-agnostic model for polyphonic note transcription and multipitch estimation,'' in \emph{Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)}, 2022, pp. 781--785, doi: 10.1109/ICASSP43922.2022.9746549.

\bibitem{liu2023rectified}
X. Liu, C. Gong, and Q. Liu, ``Flow straight and fast: Learning to generate and transfer data with rectified flow,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2023. [Online]. Available: https://openreview.net/forum?id=XVjTT1nw5z

\bibitem{lipman2023flowmatching}
Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le, ``Flow matching for generative modeling,'' in \emph{Proc. Int. Conf. Learn. Represent. (ICLR)}, 2023. [Online]. Available: https://openreview.net/forum?id=PqvMRDCJT9t

\bibitem{ho2022cfg}
J. Ho and T. Salimans, ``Classifier-free diffusion guidance,'' 2022, \emph{arXiv:2207.12598}. (Short version in \emph{NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications}.)

\bibitem{yang2020evaluation}
L.-C. Yang and A. Lerch, ``On the evaluation of generative models in music,'' \emph{Neural Comput. Appl.}, vol. 32, no. 9, pp. 4773--4784, 2020, doi: 10.1007/s00521-018-3849-7.
```
