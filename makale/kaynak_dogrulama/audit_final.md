# Final audit of makale/main.tex (read-only)

Files checked: main.tex (lines 1-1047, all of it) and the three figure PDFs (listening_scores, paired_differences, training_curves).
The figure PDFs use only canonical terms ("Synthesizer (real notes)", "Aligned model", "Cascade", "From scratch",
"Melody", "Audio quality", "H1: synthesizer − aligned model", "Preliminary aligned model", "Validation flow-matching loss"). No problems in the figures.

All numbers I recomputed are consistent with each other:
- the differences in Tables tab:hyp and tab:explore against the means in tab:means;
- every H/E/L triple sums to 30;
- 3,001 + 299 + 297 = 3,597;
- parameter counts 17.7 + 43.1 + 14.9 + 13.6 = 89.3M and 2 × 120.1 = 240.2M;
- 3,161 / 202.6 ≈ 1/15;
- 30 × 5 = 150 clips;
- the rankings claimed in lines 704-708 match Table tab:objective.

---

## 1. Terminology: a non-canonical term, or a canonical term used for a different concept

| Line | Current text | Problem | Suggested replacement |
|---|---|---|---|
| 77 | `In a \emph{cascade}, also called factorized modeling \cite{hawthorne2019maestro}, generation passes through notes:` | The term introduced in italics for the *route* is "cascade", and a synonym ("factorized modeling") is added. Lines 83-85 then rename the route "cascaded route". | `In the \emph{cascaded route} (factorized modeling in \cite{hawthorne2019maestro}), generation passes through notes:` |
| 104 | `share the same diffusion-transformer body` | The rest of the paper calls this the "DiT body" (221, 380, 381, 411, 414). | Define DiT here: `share the same diffusion transformer (DiT) body`, then use plain `DiT` at line 160 (see section 2). |
| 179-181, 183 (Table tab:literature, "Route" column) | `Cascade (notes $\rightarrow$ audio)`, `Cascade vs. direct generation` | The Route column names routes, so the route term should be "cascaded route". Row 184 does use the route term. | `Cascaded route (notes $\rightarrow$ audio)`; `Cascaded route vs. direct generation` |
| 148 / 184 / 728 | `the text-alignment score improved` / `CLAP score` / `a gain in text alignment` | One MIDI-REPA measure has three names. | Use `CLAP score` everywhere: at 148 `the CLAP score (text alignment) improved`, and at 728 `found a gain in CLAP score but not in FAD`. |
| 220 (Fig. 1 TikZ) | `sealed until confirmation` | The canonical term is "confirmatory comparison". | `sealed until the\\confirmatory comparison` |
| 578, 580, 581 (Table tab:explore) | `Aligned $-$ from scratch`, `Synthesizer $-$ aligned`, `Cascade $-$ aligned` | "Aligned" on its own is not a canonical label. The canonical labels are "Aligned model" and "Aligned (preliminary)", and Table tab:hyp uses "aligned model". | `Aligned model $-$ from scratch`, `Synthesizer $-$ aligned model`, `Cascade $-$ aligned model` (with `\setlength{\tabcolsep}` it still fits). |
| 635 vs 514/611 | `Real audio` vs `Real` / `Real (half A vs. half B)` | The real reference row has different labels in different tables. | At 635, `Real audio` → `Real` (keep the footnote wording "Real audio scores below 1" → "Real clips score below 1"). |
| 611 | `Real (half A vs. half B)` | The half-vs-half split applies only to the four distribution measures (line 479). The PQ/CE/CU and "Flagged clips" values in the same row are for all 297 real clips (line 697: "9 of 297"). So the label misdescribes 4 of the 8 cells. | Label `Real`, and add to the caption: `Real: distribution measures compare half A with half B of the real clips; other columns use all 297 real clips.` |
| 125 | `the cascade with generated notes was not tested` | Canonical term: "composed notes". | `the cascade with composed notes was not tested` |
| 109-110 | `using transcription F1 measured against the VAE reconstruction` | Wrong concept. Transcription F1 is measured against the *given piano roll* (469, 624). The VAE reconstruction is only the reference row. | `using transcription F1, with the VAE reconstruction as reference;` |
| 45 | `(symbolic representation alignment, MIDI-REPA)` | The route (canonical "symbolic representation alignment") is equated with the name of one published method. The body says only that the aligned model "follows the MIDI-REPA recipe" (401). | `(symbolic representation alignment, as in MIDI-REPA)` |

All other uses of the canonical terms are correct, including track/clip/group, null token, time step, sanity check, preliminary experiments and test set.

## 2. Abbreviations used before definition, or defined twice

| Abbrev. | Problem | Fix |
|---|---|---|
| VAE | Expanded only in the abstract (47). In the body it is first used at line 90 ("model size and VAE") and is never expanded; line 71 expands only VQ-VAE. IEEE requires abbreviations to be redefined in the body. | Line 71: `a vector-quantized variational autoencoder (VQ-VAE) tokenizer` is fine. At line 90: `the same data, model size and variational autoencoder (VAE)`. |
| DiT | Defined at 160, but the concept is first used at 104 as "diffusion-transformer body" (see section 1). | Define at 104 (`diffusion transformer (DiT)`) and change line 160 to `with a DiT as backbone \cite{peebles2023dit}`. |
| KAD | Used in Table tab:literature (185, a float placed in Section II) before its definition at 466. At line 278 it is first spelled out without the abbreviation. | Line 278: `(kernel audio distance, KAD \cite{chung2025kad}: 28.6 versus 162.9)`. Line 466: `Kernel audio distance (KAD)` → `KAD`. |
| KL | Used in Table tab:literature (185, "KL-PaSST") before line 467. The abbreviation "KL" is never given in parentheses. | Line 467: `Kullback--Leibler (KL) divergence between ...` (and accept the 185 table use, or write `KL-PaSST` only after 467). |
| OA | Defined twice: line 471 (`Overlapped area (OA)`) and again in the caption at 625 (`Overlapped Area (OA)`). | Caption 625: `..., and OA of Note Statistics With Real Clips (1 = Identical Distributions)`. |
| H1 / H2 | Used in Fig. 1 (line 225, `H1 $\rightarrow$ RQ1, H2 $\rightarrow$ RQ2`) before they are defined at 439. | Either define them in the RQ list (e.g., line 99 `... (hypothesis H1)` and line 101 `... (hypothesis H2)`), or change the node to `Wilcoxon + Holm\\answers to RQ1, RQ2`. |
| LoRA | Defined at 742 but never used afterward (not an error). "LoRA adapters" is also redundant. | Optional: `with low-rank adaptation (LoRA) trained on our data`, or drop "(LoRA)". |
| FAD, CI, GAN, VQ-VAE, REPA, PQ/CE/CU, LUFS | Each is defined once, before its first body use. No problem. (MIDI-REPA at 81 appears before REPA at 83, but it is a proper name, so this is acceptable.) | — |
| Not in the list but undefined | bf16 (384, 387), CLAP (465), MIDI. | Optional: `bfloat16 (bf16)` at 384. |

## 3. Contradictions

1. **Line 197 vs Section IV.** Line 197 says "every result in Section~\ref{sec:results} was measured on it [the test set]". But lines 485-491 and Fig. 4 report the *validation* flow-matching loss and the sanity check, which are training-time measurements and not on the test set.
   → Line 197: `and every listening and objective result in Section~\ref{sec:results} was measured on it.`
2. **Line 196 vs lines 389, 472, 485.** Line 196 says "The validation set was used only for the preliminary experiments". The validation set is also used for:
   - early stopping ("ten validations without improvement", 389);
   - the validation loss in Fig. 4 (485, 496);
   - the memorization threshold ("99th percentile of validation tracks", 472).

   → `The validation set was used for the preliminary experiments, validation loss and early stopping, and the memorization threshold.`
3. **Lines 707-711 (and 54-55, 111-112, 732, 799) vs Table tab:notes.** The paper says "The disagreements all concern the synthesizer" and that measures agree on the style-only systems. But the OA (mean of seven) ranks the style-only systems as aligned model 0.771 > from scratch 0.752 > cascade 0.688. That is not the listener's order (aligned > cascade > from scratch). The claim holds only if OA is not a "distribution measure", and the paper never says so (it calls OA an "overlap of the distributions", 471).
   - Define "distribution measures" explicitly as the four (see section 4, item 1).
   - Lines 707-711: `Among the distribution measures and Audiobox, the disagreements all concern the synthesizer ... The OA disagrees with the listener more broadly: it places the from-scratch system (0.752) above both the cascade (0.688) and the synthesizer (0.708), although its melody rating was the lowest; ...`
4. **Lines 488-491 (sanity check): ambiguous.**
   - "(5.929)" could be read as the preliminary aligned model's value, but it is presumably the aligned model's value at step 16,000.
   - "both changes" refers to two changes, but only one change (the check no longer stops training) is stated explicitly.

   → `... and passed at step 16,000 (5.929), the step at which the preliminary aligned model had been checked. Before the repeated check was run, it was decided to repeat it at step 16,000 and that it would no longer stop training; both changes are in the preregistration change log.` (Adjust to the facts in the change log.)

No numeric contradictions were found among the ratings, counts, parameter sizes, dataset sizes or objective values.

## 4. Terms that read as coined or are undefined

1. **"distribution measures"**: canonical, but never defined. It is used in the abstract (54), the contributions (111) and line 479 before line 683 makes clear it means the four. → At line 479: `For the four distribution measures (FAD-VGGish, FAD-CLAP, KAD, KL-PaSST), the real row compares ...`
2. **"style-only systems"**: used in the abstract (54), the contributions (111) and Table tab:measures (471) before its definition at 702-703. → Move the definition to the end of Section III-C (after line 289): `The aligned model, the cascade and the from-scratch system generate from the style alone; we call them \emph{style-only systems}.` Then at 702-703 write just `For the style-only systems, ...`. In the abstract, write `the style-only systems (no notes at generation time)`.
3. **"style" rating (lines 742-745)**: only melody and audio-quality ratings are defined (435-437), yet "style −1.75" and "style +0.45" are reported. → `... on melody, audio quality and style match (a third rating used on those pages) ...`
4. **"half-strength adapter" (744)**: not defined. → `the same adapter applied at half strength (scale 0.5)`.
5. **The symbol $P$ in Eq. (2)**: undefined. → Line 401: `A projector $P$, a one-dimensional convolution ...`
6. **"factorized modeling" (77)**: a synonym is introduced and never used again (see section 1).

## 5. RQ1/RQ2 wording across Introduction, Abstract and Conclusion

- Introduction (97, 100):
  - RQ1: "Does the cascaded route give better melody when the real notes are given?"
  - RQ2: "Does the cascade give better melody when the notes must also be composed?"
- Abstract (49-50, 52-53): RQ1 matches. RQ2 adds a word: "does the cascade **still** give better melody ...".
  → Line 53: `does the cascade give better melody when the notes must also be composed? No.`
- Conclusion (791-794): neither question is restated, and neither gets an explicit Yes/No. It paraphrases with "a clearly higher melody rating than alignment" instead. → Replace lines 791-794 with:
  `\textbf{RQ1 --- Does the cascaded route give better melody when the real notes are given?} Yes: the synthesizer received a melody rating 1.33 points higher than the aligned model, and it plays the notes as accurately as the VAE allows. \textbf{RQ2 --- Does the cascade give better melody when the notes must also be composed?} No: it was rated 0.70 points lower than the aligned model, mainly because of the composed notes.`
- Results (554-559) answer both questions explicitly and consistently. No problem there.
