# CLAUDE.md — STAGE 1: FORENSIC ANALYSIS MODE (LOCKED)

## Current Pipeline Stage
- Active Stage: **STAGE_1_ANALYSIS**
- Corpus Size: **17 Videos** (`video_01` through `video_17`)
- Total Atomic Jobs: **84** (`job_01` through `job_84` across 12 Pillars)
- Execution Order: **STRICTLY SEQUENTIAL (`Job 01` -> `Job 84`), ONE JOB PER TURN**

## Hard Non-Negotiable Rules
1. **NO SKIPPING, NO MERGING:** Run exactly ONE job per turn. Apply that job individually to ALL 17 videos (`video_01`..`video_17`).
2. **NO SHORTCUTS / NO HALLUCINATION:** Never write `"same as video_01"` or guess frame numbers. Every claim must cite real extracted frames, `meta.json`, or audio telemetry from `local_extracted/video_XX/`.
3. **UNIFIED SINGLE REPORT FORMAT:** For Job `NN`, write:
   - `analysis/pillar_PP/job_NN_<slug>/job_NN_master_report.md` containing:
     - Part 1: Verification Header & 17-Video Coverage Table
     - Part 2: Individual Detailed Forensic Reports for ALL 17 Videos (`Video 01` .. `Video 17`)
     - Part 3: Merged Final Cross-Video Consensus Report (constants, ranges, rules, exceptions)
   - `analysis/pillar_PP/job_NN_<slug>/job_NN_data.json` containing `"per_video"` (all 17 keys) and `"merged_consensus"`.
4. **DEPENDENCY GATE:** Before starting Job `NN`, verify in `pipeline_state.json` that all upstream dependencies have `"status": "COMPLETED"` and `"videos_audited": 17`.
5. **VALIDATION & ATOMIC COMMIT:** Run `python scripts/validate_job_output.py --job NN`, update `pipeline_state.json`, then run:
   `git add analysis/pillar_PP/job_NN_* pipeline_state.json && git commit -m "chore(analysis): complete job_NN across all 17 videos + merged consensus"`
6. **MANDATORY HARD STOP:** After committing Job `NN`, print a concise completion summary and STOP IMMEDIATELY. Wait for the user to type `next` before touching Job `NN+1`.
7. **STAGE LOCK:** Do NOT compile skills, do NOT write Blender/Godot/Three.js build scripts, and do NOT proceed past Job 84 until the user supplies File 02.

## Repository Notes (Bootstrap)
- Spec of record: `docs/01_MASTER_84_JOB_FORENSIC_ANALYSIS_SPEC.md` (File 01). Re-read it, `CLAUDE.md`, and `pipeline_state.json` on every resume (Iron Law 6).
- Each job's `output_dir`, `title`, and `dependencies` are pre-registered in `pipeline_state.json` → `stage_1_analysis.jobs`.
- Ingestion: `python scripts/ingest_corpus.py` (all 17 videos; `demucs --device cpu` is hard-coded). It sets `ingestion_complete: true` only when 17/17 videos pass with zero dropped frames.
- Job 01 MUST NOT start while `pipeline_state.json` has `"ingestion_complete": false`.
- Video numbering (`video_01`..`video_17` → source title + sha256) is fixed in `corpus_manifest.json`; ingestion refuses a file whose sha256 does not match.
- Per-job loop: `python scripts/validate_job_output.py --job NN --mark-complete` → commit (rule 5) → `python scripts/validate_job_output.py --record-sha NN` (that sha update rides along in the next job's commit).
- On-demand micro-strips for later jobs: `python scripts/ingest_corpus.py strip video_XX <frame> --radius 4 --label dissolve`.
