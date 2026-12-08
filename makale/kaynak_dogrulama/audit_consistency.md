# Terminology consistency audit: makale/main.tex (1030 lines; checked lines 1-797 plus the three figure PDFs)

Line numbers refer to the current `makale/main.tex`. The paper was not edited.
Text inside the figure PDFs was extracted with pypdf (`figures/listening_scores.pdf`, `figures/paired_differences.pdf`, `figures/training_curves.pdf`).

---

## (a) Inventory table

| # | Concept | Variants found (line: text) | Recommended canonical term | Lines to change |
|---|---|---|---|---|
| 1 | **Route 1** (notes written first, then rendered) | 1/26 "Cascaded Note-to-Audio Generation" (title); 34 "Note Cascade" (running head); 41 "(a cascade)"; 72 "\emph{cascade}, also called factorized generation"; 79 "\emph{cascaded route} or \emph{cascade}"; 81 "A cascade passes…", "the cascaded route"; 91, 93, 542, 696, 769, 774 "cascaded route"; 102 "cascaded generation"; 117 "Cascades: Notes, Then Audio"; 308 "(b) Cascade: …"; 326 "The cascade renders a note roll"; 432/527 decision "cascade better" / "Cascade better" (H1 is renderer vs. aligned, so this means the *route*); 751 "the cascaded route in general" | **cascaded route** (generic noun "a cascade" is allowed only for systems in other papers) | 34, 72, 79, 102, 308, 326, 432, 527 |
| 2 | **The full two-stage system of this study** (composer -> renderer) | 49 "the full cascade"; 94 "the full cascade"; 104 "the cascade's loss"; 197 "the cascade"; 308 "full cascade (RQ2)"; 328-329 "(the full cascade)"; 346 table "Cascade"; 408 "In the cascade"; 423 "cascade"; 430 "cascade $-$ v2b"; 504/600 "Cascade"; 528 "Cascade $-$ v2b"; 544, 548, 665, 697 "the cascade"; 624 "Cascade (vs. composer's roll)"; 651 "Cascade: lower melody rating"; 772 "the full cascade"; **figures: listening_scores.pdf "Chain", paired_differences.pdf "H2: chain - v2b"** | **cascade** (table/figure label "Cascade") | 49, 94, 308, 328-329, 772; figures listening_scores.pdf and paired_differences.pdf ("Chain" -> "Cascade") |
| 3 | **Route 2** (aligning a layer to notes during training) | 26 title "Symbolic Representation Alignment"; 34 running head same; 42 "(symbolic representation alignment, MIDI-REPA)"; 75 "\emph{symbolic representation alignment}"; 78 "representation alignment (REPA) for image generation" (**same phrase used for the image method with encoder features**); 79 "\emph{representation alignment} or simply \emph{alignment}"; 83, 769-772 "representation alignment"; 102 "symbolic representation alignment"; 137 heading; 179 table; 297 "(a) Symbolic representation alignment (v2b)"; 393 heading "Symbolic Representation Alignment (v2b)"; 433 "alignment better"; 528 "Alignment better"; 706 "the alignment alone"; 709 "the alignment itself"; 774 "MIDI-REPA-style alignment"; 779 "the effect of alignment" | **representation alignment**. The full form "symbolic representation alignment" appears only in the title, running head, abstract (42), the definition (75), the Related Work heading (137) and Table 1 (179). The image method is called only "REPA". | 42, 78, 79, 102, 297, 393, 433, 528, 706, 709, 774, 779 |
| 4 | **The trained system of route 2** | 47, 50, 52 "representation alignment" (used as the system that "was rated"); 92, 95 "compared with representation alignment"; 215 "Aligned model"; 297/393 "(v2b)"; 326 "Representation alignment generates"; 343, 503, 601, 625 "Aligned (v2b)"; 364 "aligned"; 394 "The aligned system"; 424 "aligned (v2b)"; 430, 473, 527-528, 564, 566-567, 653, 655, 671, 684, 686, 688, 706 bare "v2b"; 483 "the aligned model (v2b)"; 541-549, 668, 679, 705 "representation alignment" as the rated system; 779 "the aligned model"; **figures: listening_scores.pdf "Implicit (v2b)"; paired_differences.pdf "renderer - v2b", "chain - v2b"; training_curves.pdf "v2b (MIDI-REPA recipe, corrected rolls)"** | **aligned model** in prose; label **"Aligned"** in tables and figures. Drop the internal code "v2b" (no v2a exists, so the reader cannot decode it). Alternative if the code is kept: use "Aligned (v2b)" for every label and never write bare "v2b" in prose. | 47, 50, 92, 95, 297, 326, 343, 364, 393, 394, 424, 430, 473, 483, 503, 527, 528, 541-549, 564, 566, 567, 601, 625, 653, 655, 668, 671, 679, 684, 686, 688, 705, 706, 769-772; all three figure PDFs |
| 5 | **The preliminary aligned model** | 401 "The preliminary version (v2)"; 441 "the preliminary v2"; 474 "(v2: 1.0871)"; 477 "v2's check step"; 483 "the preliminary version (v2)"; 602/626 "v2 (preliminary)"; 731 "renderer $-$ v2", "cascade $-$ v2"; 733 "the same v2 clips"; training_curves.pdf "v2 (preliminary, drifting rolls)" | **preliminary aligned model** (label "Aligned, preliminary") | 401, 441, 474, 477, 483, 602, 626, 731, 733; training_curves.pdf |
| 6 | **Note-conditioned audio generator of this study** | 47 "The note-conditioned renderer"; 73 "a note-to-audio synthesizer"; 107, 712, 777 "note-conditioned renderer"; 312 "Renderer DiT"; 344 "Renderer"; 403 "The renderer"; 423 "renderer (real notes)"; 502, 599, 623 "Renderer (real notes)"; 527, 563, 566, 568, 569 bare "Renderer"; 547 "The renderer with real notes"; 648 "a note-conditioned renderer" | **renderer**. For the compared *system*, use "renderer with real notes" in prose and the label "Renderer (real notes)". | 47, 73, 107, 312, 527, 563, 566, 568, 569, 712, 777 |
| 6b | **COLLISION: "renderer" is also a component of the from-scratch system** | 67 "a flow-matching renderer"; 365 "VQ-VAE, Transformer, renderer, Vocos"; 413 "a flow-matching renderer (14.9M)" | Rename the from-scratch component, e.g. **"flow-matching decoder"** (the author should confirm what it outputs, for example mel features for Vocos) | 67, 365, 413 |
| 6c | Note-conditioned synthesizers in other papers | 57 keyword "note-conditioned synthesis"; 74, 121 "note-conditioned (diffusion) synthesis"; 125 "diffusion renderers"; 662 "Earlier note-conditioned synthesizers" | For other papers' systems, use "note-conditioned synthesis" (the field) and "renderer" (a system). Replace "synthesizer". | 662 |
| 7 | **Symbolic model** | 73 "a symbolic model writes notes"; 95 "A symbolic composer"; 147 heading "Symbolic Composers"; 148 "The composer of a cascade is a symbolic generator"; 310 "Composer DiT"; 345 "Composer"; 705 "a separate symbolic model"; 780 "composers with symbolic pretraining" | **composer** | 73, 95, 148, 310, 705 |
| 8 | **Notes written by the composer** | 51, 544, 666, 702, 773 "composed notes"; 624 "composer's roll"; 665 "the composer's roll"; 699 "the composer's notes"; 701 "imperfect rolls"; 751 "imperfect rolls"; 775 "imperfect notes" | **composed notes**. Keep "imperfect note rolls" only for the different, general idea of corrupted or non-real inputs used in training (701 second half, 751, 775). | 624, 665, 699 |
| 9 | **Notes transcribed from the test track itself** | 47, 91, 769 "the correct notes"; 542 "when the notes are correct"; 92, 315, 423, 541, 547, 696, 700 "real notes"; 328 "the roll is the real one of a test track"; 406, 701 "real rolls"; 439 "each track's own notes" | **real notes**. "Correct" also overclaims, because these are Basic Pitch transcriptions, not ground truth (see 754). | 47, 91, 328, 406, 439, 542, 701, 769 |
| 10 | **Note representation** | 42, 76, 141, 475 "note rolls"; 143 "Basic Pitch rolls"; 144 "noisy note targets"; 151 "rolls transcribed"; 276 "88-key note posteriors … pooled"; 302 "Note roll (88 keys)"; 311 "Note roll 88 × 750"; 395-396 "the binary note roll"; 401 "the drifting rolls"; 404 "the 88-key roll"; 406 "real rolls"; 407 "the rolls themselves (750 × 88, normalized per key)"; 610 "the Given Roll"; 708 "Basic Pitch targets"; 732 "the note targets"; 734 "corrected rolls" | **note roll** | 143, 144, 151, 401, 404, 407, 610, 708, 732, 734. Also see the content conflicts in (c) |
| 11 | Symbolic input in general | 40, 71 "Symbolic (note) information"; 87, 165, 764 "symbolic information"; 56-57 keyword "symbolic conditioning" | **symbolic information** (gloss it as "(notes)" once, at line 71) | 40 (optional) |
| 12 | **Network shared by all three generators** | 98 "the same diffusion-transformer body"; 155 "a diffusion-transformer backbone"; 215 "same DiT body"; 374 heading "Shared Generator Body"; 375 "one diffusion-transformer body"; 404, 407 "the same body" | **generator body** | 98, 215, 375, 404, 407 (155 refers to the literature: change "backbone" to "architecture") |
| 13 | **Trained network vs. compared system** | "generator" (43, 98, 157, 191, 235, 264, 272, 325, 364, 375, 747); "system" (46, 51, 270, 280-281, 325, 417 "All diffusion systems", 683); "model" (215, 378 "a preliminary model", 483, 779); 668 "the generated system closest"; 686 "four generated systems"; 687 "best generated system"; 705 "the only full generator"; 700 "any audio model"; 364 "DiT generators" | **generator** = one trained network (aligned model, renderer, composer). **system** = what produces a rated clip (renderer with real notes, cascade, aligned model, from-scratch system). Avoid "generated system", because systems are not generated. | 364, 668, 686, 687, 705 |
| 14 | **ACE-Step VAE / audio codec** | 44 "one frozen variational-autoencoder latent space"; 99, 157 "frozen VAE" (**used before it is defined**); 264 "frozen variational autoencoder (VAE)"; 48 "as accurately as the codec allows"; 84 "audio codec"; 105 "the codec's ceiling"; 268 "the codec of the from-scratch system" (= VQ-VAE + Vocos); 269 "a frozen codec shared by all systems keeps the codec constant" (**false for the from-scratch system**); 273 "The codec was therefore not the bottleneck"; 440 "the best the codec allows"; 661 "as well as the codec allows"; 669 "the codec itself"; 697 "the codec's note-following ceiling"; 766 "codec"; 771 "the codec's ceiling" | **VAE** = the frozen ACE-Step 1.5 VAE. Use **codec** only as the general word for any system's audio encoder/decoder (lines 84, 268, 273, 665, 707, and the cited papers at 123, 648-650, 663). | 48, 99, 105, 264, 269, 440, 661, 669, 697, 766, 771 |
| 15 | **"Ceiling"** (three different concepts share the word) | (i) reference row: 271, 440, 598, 622, 648, 650, 662, 669, 713 "VAE ceiling", 105/771 "codec's ceiling", 697 "note-following ceiling"; (ii) best case of route 1: 93 "the ceiling of the cascaded route", 328 "(the ceiling of the route)", 774 "the higher ceiling"; (iii) 621 "Real (measure ceiling)" | Keep "ceiling" only in **VAE ceiling**. For (ii) use **"upper bound of the cascaded route"**. For (iii) use the label "Real" (the footnote at 633-634 already explains it). | 93, 105, 328, 621, 697, 771, 774 |
| 16 | **Real half-vs-half reference** | 467 "it is the floor"; 586 "Real: Half A Against Half B (Floor)"; 597 "Real (floor)"; 650, 669, 713 "real floor"; **621: the same "Real" row is called "measure ceiling" in Table 8** | **real floor** (label "Real (floor)") | 467; 621 (see #15) |
| 17 | **From-scratch system** | 66 "entirely from scratch"; 268, 272, 411-412, 549-550, 680, 689, 706, 707 "from-scratch system"; 347, 505, 603, 627 "From scratch"; 424, 684, 686 "from scratch"; 564, 565 "scratch" | **from-scratch system** (label "From scratch"). Also state once (line 411) that the DiT generators are trained from random initialization too, but sit on a pretrained VAE, so "from scratch" here means "no pretrained component". | 564, 565 |
| 18 | **Test set** | 45 "an unseen test set"; 68 "the final test set"; 99 "a sealed test set"; 192 "The test set was sealed"; 214 "sealed until final test"; 735 "unseen test set"; 766 "an unseen test set" | **test set** (say "sealed" once, at 192) | 45, 68, 99, 214, 735, 766 |
| 19 | **Final vs. preliminary study** | 191, 731 "preliminary experiments"; 213, 269 "preliminary tests"; 699 "the preliminary stage"; 277 "An earlier pooling" (own work, yet "earlier" is used elsewhere for literature: 441, 445, 452, 581, 638, 646, 662); 192 "the final comparison"; 214 "final test"; 720 "the main comparison"; 730 "Confirmatory Results" | **preliminary experiments** (own validation-set work) and **confirmatory comparison** (test set). Use "earlier" only for the literature. | 192, 213, 214, 269, 277, 699, 720 |
| 20 | **Listening test** | 45, 99, 766 "pre-registered blind listening test"; 217 "Blind listening test"; 493 "Blind Listening Test"; 721 "blind tests" (pilot); 162 "by listening", 717 "only the listening test", 778 "judged by listening"; 428 "defined on the page"; 726, 733, 734 "pages"; 733 "in one session" | **listening test**. State "blind" once (line 425). Define **listening page** once (428) and use it at 726, 733 and 734. "session" at 733: replace it with "page", or define it if it means something else. | 217, 493 (optional), 428, 733 |
| 21 | **Listener's 2nd rating vs. Audiobox axis** (must never mix) | Listener: 427 "audio quality"; 499 "Audio quality"; 513 "audio-quality ratings"; but bare "quality" at 217, 566, 567, 653 "ahead in quality", 686 "listener's quality order", 688, 712, 723, 744, 745, 746. Audiobox: 458, 476, 652, 674, 685, 702 "production quality"; 594 "Prod. quality"; 580 "quality measures"; 586 "Quality Measures"; 652, 674 "quality predictor"; 685 "Audiobox predictors"; 458 "Reference-free quality estimate" | Listener: **audio quality** (always with "audio"). Audiobox: **Audiobox production quality** (table "Audiobox PQ"). Group name: **Audiobox predictions**. | 217, 566, 567, 580, 586, 653, 674, 686, 688, 712, 723, 744, 745, 746 |
| 22 | **Audiobox axes** | 458 "production quality, content enjoyment, content usefulness"; 594-595 "Prod. quality", "Enjoyment", "Usefulness"; 685 "all three Audiobox predictors" | Use the official axis names: **production quality (PQ), content enjoyment (CE), content usefulness (CU)**; define them at 458 and use PQ/CE/CU in Table 7 | 458, 594-595 |
| 23 | **Note following of this study** | 49 "followed the notes as accurately"; 104 "note following"; 610, 618, 633 "Note following"; 661 heading "Note following."; 697 "note-following ceiling"; 172 column "Note measure"; 580 "the note measures"; 145 "no melody measure" (but Table 1 line 179 says "None" under "Note measure"); 162 "rates note accuracy by listening" (no paper in Table 1 does this; the Table says only that a listening test exists) | Property: **note following**. Measures: **note F1**, **frame F1**. | 145, 162 |
| 24 | U-MusT's measure | 82 "better note accuracy"; 132 "higher onset F1"; 178, 651 "Onset F1"; 672 "a cascade's note accuracy" | **onset F1** | 82, 672 |
| 25 | Hawthorne/Kim measure | 122, 174, 176, 648 "transcription F1"; 649 "Model 0.531, through the codec…"; 663 "the F1 of their codec ceiling" | keep "transcription F1" for the cited papers (the literature agent checks the names) | none |
| 26 | **Objective measures (umbrella and subgroups)** | 46, 100, 172, 196, 218, 236, 437, 579, 682, 711, 756 "objective measures"; 51, 106, 777 "Distribution metrics"; 198 "automatic metrics"; 467, 668, 684, 688, 712 "distribution measures"; 580/586 "distribution and quality measures"; 653 "Do metrics and listeners…", "four distribution metrics" | **objective measures** (umbrella); **distribution measures** (FAD-VGGish, FAD-CLAP, KAD, KL-PaSST). Never "metrics" for this study. | 51, 106, 198, 653, 777 |
| 27 | Note-statistics overlap (hyphenation) | 460, 688 "Note-statistics overlap"; 610 "Overlap of Note Statistics"; 618 "Note statistics overlap" | **note-statistics overlap** | 618 |
| 28 | **Clip vs. track vs. window vs. group** | Mostly consistent: track = recording, clip = 20-s excerpt, window = 30-s model input, group = 5 clips. Breaks: 46 "objective measures on 297 tracks" (elsewhere "297 clips": 218, 438, 456, 586); 634 "the 20-s cut"; 461 "99th percentile of validation tracks" (does it mean clips or windows?) | Define once at 424: "a *clip* is a 20-s excerpt of a generated or real *track*; a *window* is the 30-s model input." | 46, 634, 461 (check) |
| 29 | **"Conditions"**: conditioning input vs. experimental condition | 379, 390, 753 "condition(s)" = conditioning input; 548 "the two conditions differ only…" = renderer with real notes vs. cascade | **condition** = conditioning input only; use "systems" at 548 | 548 |
| 30 | Style / genre | "style" everywhere; 457 "(instruments, genre)" | **style** (or say "AudioSet genre labels" explicitly if that is meant) | 457 (optional) |
| 31 | "Reference" overloaded | 412 "reported for reference"; 422 "the real reference"; 439 "as reference" (FAD reference set); 440 "Two references are added"; 719 heading "Pretrained Reference"; 721 "as a reference" | Keep "reference" for real clips (422, 439) only | 412, 440, 719, 721 |
| 32 | Pre-registration | 45, 99, 432, 476, 490, 518, 721, 741 "pre-registered"; 193 "pre-registration document"; 216 "Pre-registration"; 478 "pre-registration log"; 102, 193 "decision rules"; 741 "pre-registered rules" | Consistent; hyphenation "pre-registration" is uniform (the bib title "preregistration" is the publisher's spelling, so keep it) | 741 optional ("pre-registered decision rules") |
| 33 | Higher/equal/lower | 525 "Higher / equal / lower"; 561 "H / E / L" (and H1/H2 also use "H") | one form: "Higher / equal / lower" in both tables, or "H/E/L" defined in both captions | 561 or 525 |

---

## (b) Find -> replace edits (mechanical)

Notation: `L<n>: "old" -> "new"`. Edits are grouped by concept. Apply each group as a whole, otherwise new inconsistencies appear.

### B1. Route names (cascaded route / representation alignment)
- L34: `Note Cascade Versus Symbolic Representation Alignment` -> `Cascaded Note-to-Audio Generation Versus Symbolic Representation Alignment` (matches the title)
- L42: `(symbolic representation alignment, MIDI-REPA)` -> `(symbolic representation alignment, as in MIDI-REPA)`
- L72: `\emph{cascade}, also called factorized generation, generation passes through notes` -> `\emph{cascade}, generation passes through notes` (removes the second synonym)
- L73: `symbolic model writes notes and a note-to-audio synthesizer turns them into audio` -> `composer writes notes and a renderer turns them into audio`
- L77-78: `building on representation alignment (REPA) for image generation \cite{yu2025repa}` -> `building on REPA, which aligns hidden states with the features of a pretrained encoder in image generation \cite{yu2025repa}` (so that "representation alignment" names only the symbolic route)
- L78-79: `the first is called the \emph{cascaded route} or \emph{cascade}, and the second \emph{representation alignment} or simply \emph{alignment}.` -> `the first is called the \emph{cascaded route} and the second \emph{representation alignment}; the cascaded system built here is called the \emph{cascade}, and the system trained with representation alignment the \emph{aligned model}.`
- L102: `a matched comparison of cascaded generation and symbolic representation alignment` -> `a matched comparison of the cascaded route and representation alignment`
- L297: `(a) Symbolic representation alignment (v2b)` -> `(a) Representation alignment: aligned model`
- L308: `(b) Cascade: renderer with real notes (RQ1) and full cascade (RQ2)` -> `(b) Cascaded route: renderer with real notes (RQ1) and cascade (RQ2)`
- L326: `(a) Representation alignment generates` -> `(a) The aligned model generates`
- L326-327: `(b) The cascade renders a note roll` -> `(b) The cascaded route renders a note roll`
- L393: `\subsubsection{Symbolic Representation Alignment (v2b)}` -> `\subsubsection{Representation Alignment}`
- L432: ```cascade better''` -> `` ``cascaded route better'' ``
- L433: ```alignment better''` -> `` ``representation alignment better'' ``
- L527: `& Cascade better \\` -> `& Cascaded route better \\`
- L528: `& Alignment better \\` -> `& Representation alignment better \\`
- L706: `cannot be attributed to the alignment alone` -> `cannot be attributed to representation alignment alone`
- L708-709: `the benefit of the alignment itself` -> `the benefit of representation alignment itself`
- L774: `MIDI-REPA-style alignment is therefore the better route` -> `representation alignment is therefore the better route`
- L779: `to isolate the effect of alignment` -> `to isolate the effect of representation alignment`

### B2. The two-stage system = "cascade"
- L49: `does the full cascade still win` -> `does the cascade still win`
- L94: `Does the full cascade give better melody` -> `Does the cascade give better melody`
- L104: `the cascade's loss` -> keep (canonical)
- L328-329: `in RQ2 it is written by the composer (the full cascade)` -> `in RQ2 it is written by the composer (the cascade)`
- L772: `the full cascade gives worse melody` -> `the cascade gives worse melody`
- Figure `listening_scores.pdf`: x label `Chain` -> `Cascade`
- Figure `paired_differences.pdf`: `H2: chain - v2b` -> `H2: cascade − aligned`

### B3. The aligned system = "aligned model" / label "Aligned"
Prose:
- L47: `rated 1.33 points higher than representation alignment` -> `rated 1.33 points higher than the aligned model`
- L50: `rated 0.70 points lower than representation alignment` -> `rated 0.70 points lower than the aligned model`
  (L52 "representation alignment is the better route" stays: it is a statement about the route)
- L92: `is compared with representation alignment` -> `is compared with the aligned model`
- L95: `the result is compared with representation alignment` -> `the result is compared with the aligned model`
- L394: `The aligned system follows` -> `The aligned model follows`
- L424: `aligned (v2b) and from scratch` -> `aligned model and from-scratch system`
- L430: `renderer $-$ v2b; H2 (RQ2) is cascade $-$ v2b` -> `renderer $-$ aligned model; H2 (RQ2) is cascade $-$ aligned model`
- L473: `The validation flow loss of v2b reached` -> `The validation flow loss of the aligned model reached`
- L474: `(v2: 1.0871;` -> `(preliminary aligned model: 1.0871;`
- L477: `passed at v2's check step 16,000` -> `passed at the preliminary aligned model's check step 16,000`
- L483: `of the aligned model (v2b) and of the preliminary version (v2)` -> `of the aligned model and of the preliminary aligned model`
- L542: `ahead of representation alignment in 24 of 30 groups` -> `ahead of the aligned model in 24 of 30 groups`
- L544: `behind representation alignment in 20 of 30 groups` -> `behind the aligned model in 20 of 30 groups`
- L548-549: `Representation alignment was also ahead of the from-scratch system` -> `The aligned model was also ahead of the from-scratch system`
- L668: `Representation alignment is the generated system closest to real music` -> `The aligned model is the system closest to real music`
- L671: `farther from the real distribution than v2b` -> `farther from the real distribution than the aligned model`
- L679: `Representation alignment had as many flagged clips` -> `The aligned model had as many flagged clips`
- L684: `(v2b $>$ cascade $>$ from scratch)` -> `(aligned $>$ cascade $>$ from scratch)`
- L686: `(renderer $>$ v2b $>$ cascade $>$ from scratch)` -> `(renderer $>$ aligned $>$ cascade $>$ from scratch)`
- L688: `it is behind v2b on all four` -> `it is behind the aligned model on all four`
- L705: `Representation alignment does not depend on a separate symbolic model and was the only full generator whose melody` -> `The aligned model does not depend on a composer and was the only system without notes at generation time whose melody`
- L706-707: `v2b and the from-scratch system` -> `the aligned model and the from-scratch system`
- L707: `no unaligned twin of v2b was trained` -> `no unaligned twin of the aligned model was trained`
- L731: `(renderer $-$ v2: $+1.75$` -> `(renderer $-$ preliminary aligned model: $+1.75$`; `cascade $-$ v2: $-1.25$` -> `cascade $-$ preliminary aligned model: $-1.25$`
- L733: `for the same v2 clips` -> `for the same clips of the preliminary aligned model`
- L401: `The preliminary version (v2) used` -> `The preliminary aligned model used`
- L441: `the preliminary v2` -> `the preliminary aligned model`
- L769-772 ("than representation alignment" x2, comparing *ratings*): `than representation alignment` -> `than the aligned model` (both occurrences)

Tables and figures:
- L343, L503, L601, L625: `Aligned (v2b)` -> `Aligned` (keep the bold at 503/601)
- L527, L528: `Renderer $-$ v2b`, `Cascade $-$ v2b` -> `Renderer $-$ aligned`, `Cascade $-$ aligned`
- L564: `v2b $-$ scratch, melody` -> `Aligned $-$ from scratch, melody`
- L565: `Cascade $-$ scratch, melody` -> `Cascade $-$ from scratch, melody`
- L566-567: `Renderer $-$ v2b, quality` / `Cascade $-$ v2b, quality` -> `Renderer $-$ aligned, audio quality` / `Cascade $-$ aligned, audio quality`
- L602, L626: `v2 (preliminary)` -> `Aligned, preliminary`
- L653: `Renderer behind v2b on all four distribution metrics, ahead in quality for 22 of 30 groups` -> `Renderer behind the aligned model on all four distribution measures, ahead in audio quality for 22 of 30 groups`
- L655: `v2b 9 of 297 flagged` -> `Aligned model: 9 of 297 flagged`
- Figure `listening_scores.pdf`: `Implicit (v2b)` -> `Aligned`
- Figure `paired_differences.pdf`: `H1: renderer - v2b` -> `H1: renderer − aligned`
- Figure `training_curves.pdf`: `v2 (preliminary, drifting rolls)` -> `Aligned, preliminary (drifting note rolls)`; `v2b (MIDI-REPA recipe, corrected rolls)` -> `Aligned (MIDI-REPA recipe, corrected note rolls)`

(If the author prefers to keep the codes: keep "Aligned (v2b)" and "Aligned, preliminary (v2)" as labels, write "the aligned model (v2b)" once at L394, and still replace every bare "v2b"/"v2" in prose and the "Implicit"/"Chain" labels in the figures.)

### B4. Renderer and composer
- L47: `The note-conditioned renderer was rated` -> `The renderer with real notes was rated`
- L107: `on the note-conditioned renderer` -> `on the renderer`
- L312: `Renderer DiT\\120.1M` -> `Renderer\\120.1M`
- L310: `Composer DiT\\120.1M` -> `Composer\\120.1M`
- L299: `DiT, 16 blocks\\120.2M` -> `Aligned model\\120.2M` (the three generator boxes then match; the block count is already in Sec. III-D-1)
- L527, L563, L566, L568, L569: `Renderer $-$` -> `Renderer (real notes) $-$` (optional; at least add "Renderer = renderer with real notes" to the table footnote)
- L662: `Earlier note-conditioned synthesizers showed` -> `Earlier renderers showed`
- L712: `For the note-conditioned renderer they disagreed` -> `For the renderer they disagreed`
- L777: `but not of the note-conditioned renderer` -> `but not of the renderer`
- L67: `a flow-matching renderer` -> `a flow-matching decoder` (or another name the author confirms; it must not be "renderer")
- L365: `VQ-VAE, Transformer, renderer, Vocos` -> `VQ-VAE, Transformer, flow-matching decoder, Vocos`
- L413: `a flow-matching renderer` -> `a flow-matching decoder`
- L95: `A symbolic composer writes the notes` -> `A composer writes the notes`
- L148: `The composer of a cascade is a symbolic generator.` -> `The composer of a cascade generates notes.`
- L705: `a separate symbolic model` -> `a composer` (already covered in the B3 rewrite of L705)

### B5. Notes and note rolls
- L47: `when the correct notes are given` -> `when the real notes are given`
- L91: `when the correct notes are given?` -> `when the real notes are given?`
- L542: `The cascaded route is better when the notes are correct.` -> `The cascaded route is better with real notes.`
- L769: `When the correct notes are given` -> `When the real notes are given`
- L328: `the roll is the real one of a test track` -> `the note roll holds the real notes of a test track`
- L406: `The renderer was trained only on real rolls.` -> `The renderer was trained only on real notes.`
- L439: `the renderer receives each track's own notes` -> `the renderer receives the real notes of each track`
- L701: `trained only on real rolls and sees imperfect rolls at generation time` -> `trained only on real notes and receives composed notes at generation time`
- L624: `Cascade (vs. composer's roll)` -> `Cascade (vs. composed notes)`
- L665: `The cascade follows the composer's roll almost as accurately` -> `The cascade follows the composed notes almost as accurately`
- L699: `the composer's notes played with a plain tone` -> `the composed notes played with a plain tone`
- L143: `With Basic Pitch rolls` -> `With Basic Pitch note rolls`
- L144: `noisy note targets` -> `noisy note rolls`
- L151: `on rolls transcribed from` -> `on note rolls transcribed from`
- L401: `used the drifting rolls` -> `used the drifting note rolls`
- L404: `the 88-key roll of the 30-s window` -> `the note roll of the 30-s window`
- L407: `applied to the rolls themselves` -> `applied to the note rolls themselves`
- L610: `(Output Against the Given Roll)` -> `(Output Against the Given Note Roll)`
- L708: `With Basic Pitch targets` -> `With Basic Pitch note rolls`
- L732: `a time drift in the note targets` -> `a time drift in the note rolls`
- L734: `corrected rolls and recipe` -> `corrected note rolls and recipe`
- L751: `on imperfect rolls` -> `on imperfect note rolls`

### B6. Generator body, generator vs. system, DiT
- L98: `with the same diffusion-transformer body` -> `with the same generator body`
- L155: `with a diffusion-transformer backbone` -> `with a diffusion-transformer architecture`
- L215: `same DiT body, 24 h each` -> `same generator body, 24 h each`
- L364: `DiT generators (aligned, renderer, composer)` -> `Generators (aligned model, renderer, composer)`
- L375: `All generators share one diffusion-transformer body \cite{peebles2023dit}` -> `All generators share one generator body, a diffusion transformer \cite{peebles2023dit}`
- L404: `The renderer is the same body` -> `The renderer is the same generator body`
- L407: `same body applied to the rolls` -> `same generator body applied to the note rolls`
- L686: `of the four generated systems` -> `of the four systems other than real music`
- L687: `the listener's best generated system` -> `the listener's best system after real music`
  (With these edits "DiT" no longer appears anywhere, so it needs no definition. If "DiT" is kept anywhere, define it at its first use.)

### B7. VAE vs. codec, and "ceiling"
- L99: `decoded by the same frozen VAE` -> `decoded by the same frozen variational autoencoder (VAE)`
- L264: `the frozen variational autoencoder (VAE) \cite{kingma2014vae}` -> `the frozen VAE \cite{kingma2014vae}` (move the cite to L99 if preferred)
- L67: `a vector-quantized VAE tokenizer` -> `a vector-quantized VAE (VQ-VAE) tokenizer` (so that L365/L413 "VQ-VAE" is defined; this needs L99 first or "variational autoencoder" spelled out here; the simplest choice is to spell it out here: `a vector-quantized variational autoencoder (VQ-VAE) tokenizer`, then L99 `frozen variational autoencoder (VAE)`)
- L48: `as accurately as the codec allows` -> `as accurately as the VAE allows`
- L105: `measured against the codec's ceiling` -> `measured against the VAE ceiling`
- L269-270: `a frozen codec shared by all systems keeps the codec constant, so differences between systems come from the generators` -> `a frozen VAE shared by all compared generators keeps the decoder constant, so differences between them come from the generators`
- L440: `(the best the codec allows)` -> `(the best the VAE allows)`
- L661: `as well as the codec allows` -> `as well as the VAE allows`
- L669-670: `so the codec itself adds almost no distance` -> `so the VAE itself adds almost no distance`
- L696-697: `the renderer reaches the codec's note-following ceiling` -> `the renderer reaches the note following of the VAE ceiling`
- L766: `model size, codec, note rolls` -> `model size, VAE, note rolls`
- L771: `the renderer follows the notes up to the codec's ceiling` -> `the renderer follows the notes up to the VAE ceiling`
- L93: `This measures the ceiling of the cascaded route.` -> `This measures the upper bound of the cascaded route.`
- L328: `(the ceiling of the route)` -> `(the upper bound of the route)`
- L774: `The cascaded route has the higher ceiling` -> `The cascaded route has the higher upper bound`
- L621: `Real (measure ceiling)` -> `Real` (the footnote at L633-634 already explains it; the same row is "floor" in Table 7)
- L467: `it is the floor that a perfect system` -> `it is the real floor that a perfect system`

### B8. Test set, preliminary vs. confirmatory, listening test
- L45: `on an unseen test set` -> `on the test set`
- L68: `On the final test set` -> `On the test set`
- L99: `on a sealed test set` -> `on the test set`
- L192: `sealed until the final comparison` -> `sealed until the confirmatory comparison`
- L214: `sealed until final test` -> `sealed until confirmatory test`
- L735: `one shared page, unseen test set)` -> `one shared page, the sealed test set)`
- L766-767: `on an unseen test set` -> `on the test set`
- L213: `preliminary tests only` -> `preliminary experiments only`
- L269: `in preliminary tests` -> `in preliminary experiments`
- L277: `An earlier pooling drifted` -> `The pooling used in the preliminary experiments drifted`
- L699: `In the preliminary stage` -> `In the preliminary experiments`
- L720: `Before the main comparison` -> `In the preliminary experiments`
- L719: `\subsection{Pretrained Reference}` -> `\subsection{Comparison With a Pretrained Model}`; L720-721 `was evaluated as a reference in three` -> `was evaluated in three`
- L412: `is reported for reference` -> `is reported for comparison`
- L440: `Two references are added:` -> `Two additional rows are reported:`
- L217: `Blind listening test` -> `Listening test`
- L428: `defined on the page` -> `defined on the listening page`
- L733: `broken blinding in one session` -> `broken blinding on one listening page` (check that this is what was meant)

### B9. Ratings: audio quality vs. Audiobox production quality
- L217: `melody, quality (1--5)` -> `melody, audio quality (1--5)`
- L458: `Predicted production quality, content enjoyment, content usefulness (1--10)` -> `Predicted production quality (PQ), content enjoyment (CE) and content usefulness (CU) (1--10)`; `compared with the listener's quality rating` -> `compared with the listener's audio-quality rating`
- L580: `the distribution and quality measures` -> `the distribution measures and Audiobox predictions`
- L586: `Distribution and Quality Measures on the Test Set` -> `Distribution Measures and Audiobox Predictions on the Test Set`
- L594-595: `Prod. quality $\uparrow$ & Enjoyment $\uparrow$ & Usefulness $\uparrow$` -> `Audiobox PQ $\uparrow$ & Audiobox CE $\uparrow$ & Audiobox CU $\uparrow$`
- L674: `\textbf{Quality predictor.}` -> `\textbf{Audiobox predictions.}`
- L686: `equals the listener's quality order` -> `equals the listener's audio-quality order`
- L688: `on both melody and quality` -> `on both melody and audio quality`
- L712-713: `they disagreed on both melody and quality` -> `they disagreed on both melody and audio quality`
- L723: `on melody, quality and style` -> `on melody, audio quality and style`
- L744: `most of all to quality ratings` -> `most of all to audio-quality ratings`
- L745: `Melody and quality ratings move together.` -> `Melody and audio-quality ratings move together.`
- L746: `the cascade's lower quality may have lowered` -> `the cascade's lower audio-quality rating may have lowered`
- L566-567: see B3 (`, quality` -> `, audio quality`)

### B10. Measures vs. metrics; note measures
- L51: `Distribution metrics ranked` -> `Distribution measures ranked`
- L106: `evidence that distribution metrics and the listener agree` -> `evidence that distribution measures and the listener agree`
- L198: `test whether automatic metrics would have reached` -> `test whether objective measures would have reached`
- L653: `Do metrics and listeners rank systems alike?` -> `Do objective measures and listeners rank systems alike?` (keep "7 of 8 metrics" because it quotes Vinay and Lerch)
- L777: `Distribution metrics reproduced` -> `Distribution measures reproduced`
- L82: `the cascaded route had better note accuracy but worse audio quality` -> `the cascaded route had higher onset F1 but worse FAD` (matches L132 and L651; "audio quality" here would also clash with the listener's audio-quality rating)
- L672: `between a cascade's note accuracy and its FAD` -> `between a cascade's onset F1 and its FAD`
- L145: `no listening test and no melody measure` -> `no listening test and no note measure` (matches the Table 1 column and its "None")
- L161-162: `and only one of them rates note accuracy by listening` -> `and only one of them reports a listening test` (matches Table 1)
- L618: `Note statistics overlap` -> `Note-statistics overlap`

### B11. Clips, tracks, conditions, scratch
- L46: `objective measures on 297 tracks` -> `objective measures on 297 clips`
- L634: `(the 20-s cut and the whole track)` -> `(the 20-s clip and the whole track)`
- L548: `the two conditions differ only in where the notes come from` -> `the two systems differ only in where the notes come from`
- L564-565: `scratch` -> `from scratch` (covered in B3)
- L461: `the 99th percentile of validation tracks` -> check whether this means validation *clips* (one per track) or windows, and use that word

### B12. Small label/format alignments
- L174, L176, L177: `FAD (VGGish)` -> `FAD-VGGish` (same form as L454, L594, L650)
- L311 vs. L407: `88 $\times$ 750` vs. `750 $\times$ 88`: pick one order (frames × keys = `750 $\times$ 88`) -> change L311
- L525 / L561: `Higher / equal / lower` vs. `H / E / L`: use `Higher / equal / lower` in L561 too, or define "H / E / L" in the Table 6 caption (the footnote at 575 already does) and use it in Table 5 as well
- Figures: `Mean rating (1-5)` -> `Mean rating (1–5)` (en dash, as in the text); `mean` lowercase in paired_differences.pdf is fine.

---

## (c) Other issues

1. **Abbreviations used before they are defined, or never defined**
   - **VAE**: used at L67 (inside "VQ-VAE"), L99, L157, L213-215; defined only at L264. Define it at L67/L99 (see B7) and drop the second definition at L264.
   - **DiT**: never defined (L215, L299, L310, L312, L364). Fix with B6, or define it at L98/L375.
   - **CI**: used at L48 (abstract) and in Tables 5/6; not defined in the body. At L434 write `Confidence intervals (CIs) are bootstrap intervals…`.
   - **FAD** (first used L133, "Fréchet audio distance"), **KAD** (L180/456, "kernel audio distance"), **KL** (L457, "Kullback–Leibler"), **LUFS** (L424), **GAN** (L68), **LoRA** (L722), **MIDI** (L82): none is expanded. Expand each at first body use.
   - **REPA**: "MIDI-REPA" appears at L42 and L76 before "REPA" is introduced at L78. With the B1 edit to L78, the phrase "representation alignment (REPA)" no longer competes with the route name.
   - **RQ1/RQ2**: used in the abstract (L46) before the body introduces them at L89-95. That is acceptable for an abstract, but L89 could say "two research questions (RQ1, RQ2)".
   - **VQ-VAE** at L365 and L413 is defined nowhere (see B7).
   - **PQ/CE/CU** if B9 is applied: define them at L458.

2. **System labels across text, tables and figures** (main problem besides the routes). One system currently has six names: "representation alignment", "aligned model", "aligned system", "Aligned (v2b)", bare "v2b", and **"Implicit (v2b)"** in Fig. listening_scores.pdf. The cascade has four: "cascade", "full cascade", "Cascade", and **"Chain"/"chain"** in two figure PDFs. "Implicit" and "Chain" appear nowhere in the text; they look like leftovers from the Turkish working names ("örtük", "zincir") and must be re-rendered. Fig. 2a labels the aligned generator "DiT, 16 blocks", while the other generators are "Composer DiT" and "Renderer DiT".

3. **Same word, different concepts** (dangerous under the one-term rule):
   - "renderer" = the note-conditioned DiT, but also the from-scratch flow-matching component (L67, L365, L413).
   - "ceiling" = VAE ceiling / upper bound of the route / "measure ceiling". The Real row is "floor" in Table 7 (L597) but "measure ceiling" in Table 8 (L621).
   - "representation alignment" = this study's symbolic route (L79), but also image REPA with encoder features (L78).
   - "conditions" = conditioning inputs (L379, L390, L753) and experimental conditions (L548).
   - "reference" = real clips, extra table rows, the pretrained model, and "for reference".
   - "codec" = the ACE-Step VAE and the from-scratch VQ-VAE+Vocos. L269 "a frozen codec shared by all systems" is false for the from-scratch system.
   - "quality": see #21. Text and tables now say "production quality" for Audiobox and "audio quality" for the listener, but bare "quality" (L217, L566-567, L653, L686, L688, L712, L723, L744-746) and "quality predictor"/"quality measures" leave the reader to guess which one is meant. **L686** puts both side by side ("production-quality order … equals the listener's quality order"), so it most needs the explicit "audio-quality" wording.

4. **Content conflicts revealed by the terminology check** (for the author to verify, not just reword):
   - Note roll content: L276 says 88-key **posteriors** are pooled; L395-396 calls the target a **binary** note roll; L407 says the composer's rolls are **normalized per key**. State once whether and where the posteriors are binarized.
   - L235 caption: "The test set is opened once, for the listening test … and for the objective measures". That is two uses, and L438 says the objective measures were computed *after* the listening test. Reword, e.g. "The test set is used only after training, for…".
   - L46 "297 tracks" vs. "297 clips" elsewhere (one clip per track, so both are true, but use one word).
   - L162 "rates note accuracy by listening" does not match Table 1: only [kim2024guitar] has a listening test, and the table does not say that it rates note accuracy.
   - L684 "With five systems" vs. L686 "four generated systems": state what the five are (real + four).

5. **Terms that look coined.** Each needs a one-line definition at first use, or replacement with an established term:
   - "note following" (define at L104 or the Table 8 caption: "how well the output, transcribed with Basic Pitch, matches the input note roll")
   - "note-free systems" (L51, 106, 460, 683, 712, 777; never defined; define it at L51/L106 as "systems that receive no notes at generation time", and note that this includes the cascade, which uses notes internally)
   - "VAE ceiling" (defined at L440 but used at L271 before that)
   - "real floor" (L467, fine)
   - "measure ceiling" (remove, B7)
   - "unaligned twin" (L707, L779: say "the same model trained without the alignment loss")
   - "health check" (L475: say what it is the first time; it is described in the parenthesis, OK)
   - "drifting rolls" (L401; refers back to L277, OK after B8)
   - "Memorization flag" (OK, defined in Table 4)
   - "generated system" (B6)
   - "full generator" (B3)

6. **Capitalization.** "Transformer" is capitalized when it means the architecture/token model (L67, L149, L365, L377, L413) and lowercase inside "diffusion transformer(s)" (L43, L56, L77, L98, L138-139, L142, L325, L375). This is the usual convention, and consistent. Leave it as is, but do not mix ("diffusion Transformer" occurs nowhere, good). "From scratch" (table label) vs. "from-scratch system" (prose) is correct adjectival hyphenation. "Note statistics overlap" (L618) lacks the hyphen used elsewhere (B10).

7. **Spelling.** American spelling is consistent throughout: normalized, labeled (L425), favor (L752), color, judgment. The only British form is "Programme" in the ITU-R BS.1770 title (L936), which is the official title and should stay. "versus" in prose vs. "vs." in tables is consistent. The figures use ASCII "-" and "1-5" where the text uses "$-$" and "1--5" (B12).

8. **Running head vs. title.** The title says "Cascaded Note-to-Audio Generation", but the running head (L34) says "Note Cascade". B1 aligns them.
