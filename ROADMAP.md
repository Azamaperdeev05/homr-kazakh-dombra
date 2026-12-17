# HOMR Kazakh Dombra — Research & Development Roadmap (`v5.0` -> `v6.0`)

Because real annotated sheet music for Kazakh dombra (and low-resource musical traditions generally) is scarce, every milestone below is designed around **maximum accuracy per training sample** and **free/accessible GPU budgets (Colab Tesla T4 / Apple Silicon MPS)**.

---

## Completed Foundation (`v1` -> `v4.0.0`)

- **`v2.0.0`**: Static PDF-Twin synthetic generator (1,200 staves) + Kazakh Dombra Post-Processor + Interactive Review Workbench.
- **`v3.0.0`**: Dynamic on-the-fly PDF-Twin degradation + 32 real Kazakh book paper textures + 450 leak-free `PRAIG/grandstaff` classical replay + Scheduled Sampling (`1.0 -> 0.78`) + T4 FP16 Turbo (`3.7x` faster).
- **`v4.0.0`**: 5-stage modular architecture — Stage-0 Adaptive 5-Line Comb Restorer (`scan_restorer.py`), Stage-1 Leak-Free Noisy-Student Mining (`404` real staves across 45 Kazakh books), Stage-2 24.2k-view T4 Training + Top-3 Model Soup, Stage-3 Grand-Staff-Safe Grammar-Constrained Decoding + Best-of-2 TTA, Stage-4 Kazakh `П`/`V` Bowing Detector (`dombra_bowing.py`). Beats Stock `homr` across all 5 world & Kazakh benchmarks (`SMB-10`: `12.95%`, `Polish-Scores`: `18.55%`, `Qosalqa`: `8.10%`, `Stress-30`: `2.71%`).

---

## Next Milestones (`v5.0` -> `v6.0`)

### Milestone `v5.0` — Beat-Aware Beam Search + Noisy-Student Round 2 + Active Learning
**Target Metrics:** Qosalqa Gold `< 6.5%` OMR-NED | `PRAIG/SMB-10` `< 12.0%` | `Stress-30` `< 2.0%`

1. **Measure-Constrained Beat-Aware Beam Search (`K=4`) in `omr_training/run_homr_custom.py`:**
   - Replace greedy argmax (`beam=1`) inside `ScoreDecoder.generate()` with a 4-beam search that tracks running measure beat sums in each hypothesis.
   - Penalize/prune beams whose `barline` closes an invalid measure duration relative to the active time signature (`5/8`, `4/4`, `3/8`, `2/4`, `3/4`, etc.).
   - Zero retraining cost; directly reduces rhythm errors on both Kazakh multi-meter kuis and classical `PRAIG/SMB` / `polish-scores`.

2. **Noisy-Student Round 2 Across All 95 Kazakh Books (`2,500+` Real Staves):**
   - Scale `omr_training/mine_noisy_student.py` from 45 books (`404` staves) to all **95 books** in the catalog (strictly excluding test kuis `Qosalqa`, `Aday`, `Sarzhaylau`).
   - Use **`homr_dombra_v4` + Stage-0 + Beat-Aware Beam Search** as the stronger Round-2 teacher, requiring both 100% beat-sum exactness AND cross-view TTA agreement to accept pseudo-labels.

3. **Uncertainty-Driven Active Learning in Review Workbench (`omr_review_app/`):**
   - Based on *Sample-efficient end-to-end OMR through Active Learning* (Ayllon et al., Nov 2026): rank real staves by decoder token entropy + beat mismatch so the musician reviews the **30–50 most informative hard staves first** instead of random staves.
   - Export verified corrections directly to `dombra_dataset/` and oversample in training.

---

### Milestone `v5.5` — SegNet Front-End Fine-Tuning (`thick_press` & `broken_toner_faded`)
**Target Metrics:** `thick_press` `7.51% -> ~2.5%` | `broken_toner_faded` `5.15% -> ~2.0%` | `Stress-30` `< 1.5%`

1. **Fine-Tune `homr` SegNet (`segnet_308`) on Dense & Degraded Scans:**
   - All `v2`–`v4` gains came from fine-tuning only the TrOMR transformer; `segnet_308` remained stock.
   - Fine-tune `training/train.py segnet` on dense Soviet `thick_press` (touching noteheads, tight 16th/32nd double-stops) and faded `broken_toner_faded` pages on Colab T4 so notehead, barline, and staff-anchor segmentation improves before dewarping.

2. **Cross-System Context Continuity + Kazakh Cyrillic Text/Dynamics (LEGATO 2 Paradigm, 2026):**
   - Propagate running musical state (key signature, active meter, open repeat/volta brackets `1.`/`2.`) sequentially from system `i` to system `i+1`.
   - Extract Kazakh Cyrillic tempo headers (*Жылдам, тегеурінді*, *Жай, әндете*) and dynamics (`mp`, `mf`, `f`, `dim.`) above/below staves into standard MusicXML `<direction>` tags.

---

### Milestone `v6.0` — Verifiable-Reward RL (`GRPO`/`DPO`) + Neural Restoration
**Target Metrics:** Qosalqa Gold `< 5.0%` | World SOTA on `PRAIG/SMB` & `polish-scores`

1. **Verifiable-Reward Post-Training (`GRPO` / `DPO` on Decoder Top Layers / LoRA):**
   - Move beyond token-level Cross-Entropy by sampling `G=4` candidate token sequences per staff and scoring them with exact deterministic musical rewards:
     - On synthetic & human gold staves: `-musicdiff_OMR_NED`
     - On unlabeled real scans: exact beat-sum validity + zero structural hallucinations
   - Update only top decoder layers / LoRA adapters so GRPO/DPO fits cleanly inside 15 GB T4 VRAM.

2. **Lightweight Neural Document Restorer (U-Net / Conditional Diffusion Prior):**
   - Inspired by 2025–2026 historical manuscript restoration research (Flanders AI): train a compact U-Net restorer on synthetic `(bleed-through + book-gutter shadow + uneven lighting + broken ink) -> clean` pairs to upgrade Stage 0 for extreme archival scans.

3. **Selective VLM / Semantic Verification on High-Entropy Measures:**
   - Trigger targeted verification ONLY on measures where beat sums still fail or decoder confidence drops below threshold, keeping average inference speed fast on CPU and T4.
