# HOMR Kazakh Dombra — Research & Development Roadmap (`v5.5` -> `v6.0`)

Because real annotated sheet music for Kazakh dombra (and low-resource musical traditions generally) is scarce, every milestone below is designed around **maximum accuracy per training sample** and **free/accessible GPU budgets (Colab Tesla T4 / Apple Silicon MPS)**.

---

## Completed Foundation (`v1` -> `v5.0.0`)

- **`v2.0.0`**: Static PDF-Twin synthetic generator (1,200 staves) + Kazakh Dombra Post-Processor + Interactive Review Workbench.
- **`v3.0.0`**: Dynamic on-the-fly PDF-Twin degradation + 32 real Kazakh book paper textures + 450 leak-free `PRAIG/grandstaff` classical replay + Scheduled Sampling (`1.0 -> 0.78`) + T4 FP16 Turbo (`3.7x` faster).
- **`v4.0.0`**: 5-stage modular architecture — Stage-0 Adaptive 5-Line Comb Restorer (`scan_restorer.py`), Stage-1 Leak-Free Noisy-Student Mining (`404` real staves across 45 Kazakh books), Stage-2 24.2k-view T4 Training + Top-3 Model Soup, Stage-3 Grand-Staff-Safe Grammar-Constrained Decoding + Best-of-2 TTA, Stage-4 Kazakh `П`/`V` Bowing Detector (`dombra_bowing.py`). Beats Stock `homr` across all 5 world & Kazakh benchmarks (`SMB-10`: `12.95%`, `Polish-Scores`: `18.55%`, `Qosalqa`: `8.10%`, `Stress-30`: `2.71%`).
- **`v5.0.0`**:
  - **Human Gold Expansion (`12 -> 31` real verified staves):** Added 19 human-verified Kurmangazy (*Аман бол, шешем, аман бол*) staves alongside 12 Dina Nurpeisova (*Қосалқа*) gold staves (`96` real measures audited at `2.1%` real error rate).
  - **Round-2 Leak-Free Noisy-Student Mining (`638` verified real staves across 69 Kazakh books, 130 pages):** Used `homr_dombra_v4` as teacher with inline Gate 3b (auto-rejected 33 book-gutter/aspect defects, 180 beat mismatches, 99 short/artifact crops — `55.8x` real data expansion vs `v2`, strictly excluding `Қосалқа`, `Адай`, `Саржайлау`, `Аман бол`).
  - **Measure-Constrained Beat-Aware Beam Search (`--beam-size 4`) + Active Learning Uncertainty Telemetry (`--uncertainty-json`):** Implemented in `omr_training/run_homr_custom.py` and wired into `omr_pipeline/ingest_kui.py` and `omr_review_app/index.html` ("Қиын жолдар (AL)" entropy-ranked triage filter + per-card AL badges).
  - **Cross-Generation Diverse Weight Averaging / Model Soup (`omr_training/blend_model_soup.py`):** Blending Round-1 (`v4`, `0.65`) + Round-2 (`v5_r2`, `0.35`, trained with 650 `PRAIG/grandstaff` replay + `99.971%` real-val accuracy) cancels independent pseudo-label variance while breaking **below 8% OMR-NED on Qosalqa Gold (`7.87%`, `93.27%` Note F1, `99.69%` Pitch F1)** and continuing to beat Stock `homr` across ALL 5 international classical and Kazakh benchmarks (`PRAIG/SMB-20`: `17.26%`, `PRAIG/SMB-10`: `13.03%`, `Polish-Scores`: `18.59%` / `11.38%` Native, `Stress-30`: `2.71%`, `Aday`: `0` RAW spurious F4 clefs).

---

## Next Milestones (`v5.5` -> `v6.0`)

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
