#!/usr/bin/env python3
"""
validate_job_output.py — Stage 1 gatekeeper (File 01 §1 Iron Laws 2/5, §4, §6; CLAUDE.md rules 3–5).

Verifies that Job NN is complete across ALL 17 videos before it may be committed:
  * dependency gate: every upstream job is COMPLETED with videos_audited == 17
  * analysis/pillar_PP/job_NN_<slug>/job_NN_master_report.md exists and contains
      - the job header, PART 1 / PART 2 / PART 3 headings
      - a 17-row coverage table (video_01..video_17, each VERIFIED)
      - an individual "### Video XX" section for every video, each with the 4 required
        sub-parts and real content (no "same as video_01" / "see above" shortcuts)
      - the 5 required PART 3 consensus sub-sections
  * every frame citation (fNNNNN) in a video's section lies inside that video's 0..N-1
  * job_NN_data.json is valid JSON with per_video.video_01..video_17 (non-empty) + merged_consensus

Modes:
  python scripts/validate_job_output.py --job 01                 # validate one job
  python scripts/validate_job_output.py --job 01 --mark-complete # validate, then record COMPLETED in pipeline_state.json
  python scripts/validate_job_output.py --record-sha 01          # store HEAD sha as job 01's commit_sha
  python scripts/validate_job_output.py --job 84 --verify-all    # re-validate jobs 01..84 + Stage 1 completion gate
  python scripts/validate_job_output.py --ingestion              # verify ingestion state (and local_extracted if present)
Exit code 0 = PASS, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STATE_PATH = REPO / "pipeline_state.json"

LAZY_PATTERNS = [
    r"same as (?:in )?video[ _]?\d+", r"similar to video[ _]?\d+", r"see above", r"as above",
    r"identical to video[ _]?\d+", r"refer to video[ _]?\d+", r"\bditto\b", r"same pattern as video",
    r"\(omitted\)", r"\btruncated\b", r"\bTODO\b", r"\bTBD\b", r"\.\.\. *\(repeat",
]
VIDEO_SUBPARTS = [
    r"Executive Diagnostic Findings",
    r"Complete Frame-Indexed Data Ledger",
    r"Granular Frame-by-Frame / Event Forensic Notes",
    r"Quantitative Distribution Metrics",
]
PART3_SUBPARTS = [
    r"Cross-Video Quantitative Synthesis Table",
    r"Immutable Channel DNA",
    r"Conditional Direction Rules",
    r"Outliers, Edge Cases & Anti-Patterns",
    r"Job Completion Gate",
]
MIN_VIDEO_SECTION_CHARS = 600


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def norm_job(j: str) -> str:
    return f"{int(j):02d}"


class Report:
    def __init__(self, title: str):
        self.title, self.errors, self.warnings, self.passes = title, [], [], []

    def ok(self, cond: bool, msg: str, warn: bool = False) -> bool:
        (self.passes if cond else (self.warnings if warn else self.errors)).append(msg)
        return cond

    def show(self) -> bool:
        print(f"\n=== {self.title} ===")
        for m in self.passes:
            print(f"  PASS  {m}")
        for m in self.warnings:
            print(f"  WARN  {m}")
        for m in self.errors:
            print(f"  FAIL  {m}")
        verdict = "PASS" if not self.errors else "FAIL"
        print(f"--- {verdict}: {len(self.passes)} passed, {len(self.warnings)} warnings, {len(self.errors)} failed")
        return not self.errors


def split_video_sections(md: str, videos: list[str]) -> dict[str, str]:
    """Return text of each '### Video XX' section inside PART 2."""
    p2 = re.search(r"^## PART 2\b.*?$(.*?)(?=^## PART 3\b|\Z)", md, flags=re.M | re.S)
    body = p2.group(1) if p2 else ""
    heads = list(re.finditer(r"^### Video (\d{2})\b.*$", body, flags=re.M))
    out = {}
    for k, h in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(body)
        out[f"video_{h.group(1)}"] = body[h.start():end]
    return out


def validate_job(job: str, state: dict, check_deps: bool = True) -> Report:
    jobs = state["stage_1_analysis"]["jobs"]
    videos = state["videos"]
    meta = jobs[job]
    r = Report(f"Job {job} — {meta['title']}")

    # ---- gates
    r.ok(state.get("active_stage") == "STAGE_1_ANALYSIS", "active_stage is STAGE_1_ANALYSIS")
    r.ok(state.get("ingestion_complete") is True, "ingestion_complete is true")
    if check_deps:
        for d in meta["dependencies"]:
            dj = jobs[d]
            r.ok(dj["status"] == "COMPLETED" and dj["videos_audited"] == len(videos),
                 f"dependency Job {d} COMPLETED with videos_audited={len(videos)}")

    out = REPO / meta["output_dir"]
    md_path = out / f"job_{job}_master_report.md"
    js_path = out / f"job_{job}_data.json"
    if not r.ok(md_path.exists(), f"{md_path.relative_to(REPO)} exists"):
        return r
    md = md_path.read_text(encoding="utf-8")

    # ---- structure
    r.ok(re.search(rf"^# JOB {job}\b", md, flags=re.M) is not None, f"header '# JOB {job}: …' present")
    for part in ("PART 1", "PART 2", "PART 3"):
        r.ok(re.search(rf"^## {part}\b", md, flags=re.M) is not None, f"'## {part}' heading present")
    p1 = re.search(r"^## PART 1\b.*?$(.*?)(?=^## PART 2\b|\Z)", md, flags=re.M | re.S)
    p1 = p1.group(1) if p1 else ""
    rows = [v for v in videos if re.search(rf"^\|.*\b{v}\b.*\bVERIFIED\b.*\|\s*$", p1, flags=re.M | re.I)]
    r.ok(len(rows) == len(videos), f"PART 1 coverage table lists {len(rows)}/{len(videos)} videos as VERIFIED")

    # ---- per-video sections
    secs = split_video_sections(md, videos)
    missing = [v for v in videos if v not in secs]
    r.ok(not missing, f"PART 2 has an individual section for all {len(videos)} videos"
         + (f" (missing: {missing})" if missing else ""))
    ing = state.get("ingestion", {})
    lazy_re = re.compile("|".join(LAZY_PATTERNS), flags=re.I)
    for v in videos:
        s = secs.get(v)
        if s is None:
            continue
        miss = [p for p in VIDEO_SUBPARTS if not re.search(p, s, flags=re.I)]
        r.ok(not miss, f"{v}: 4 required sub-parts present" + (f" (missing: {miss})" if miss else ""))
        r.ok(len(s) >= MIN_VIDEO_SECTION_CHARS, f"{v}: section has substantive content ({len(s)} chars)")
        lazy = sorted(set(m.group(0) for m in lazy_re.finditer(s)))
        r.ok(not lazy, f"{v}: no shortcut phrases" + (f" (found: {lazy})" if lazy else ""))
        n = ing.get(v, {}).get("total_frames")
        cites = [int(x) for x in re.findall(r"\bf(\d{5})\b", s)]
        if n:
            bad = sorted({c for c in cites if c >= n})
            r.ok(not bad, f"{v}: all {len(cites)} frame citations within 0..{n - 1}"
                 + (f" (out of range: {bad[:10]})" if bad else ""))
        r.ok(len(cites) > 0, f"{v}: cites at least one exact frame (fNNNNN)", warn=True)

    p3 = re.search(r"^## PART 3\b.*?$(.*)", md, flags=re.M | re.S)
    p3 = p3.group(1) if p3 else ""
    miss = [p for p in PART3_SUBPARTS if not re.search(p, p3, flags=re.I)]
    r.ok(not miss, "PART 3 has all 5 consensus sub-sections" + (f" (missing: {miss})" if miss else ""))

    # ---- JSON companion
    if r.ok(js_path.exists(), f"{js_path.relative_to(REPO)} exists"):
        try:
            data = json.loads(js_path.read_text(encoding="utf-8"))
            r.ok(True, "job JSON parses")
        except json.JSONDecodeError as e:
            r.ok(False, f"job JSON parses ({e})")
            return r
        pv = data.get("per_video", {})
        r.ok(isinstance(pv, dict) and sorted(pv) == sorted(videos),
             f"per_video has exactly {len(videos)} keys video_01..video_{len(videos):02d}"
             + ("" if isinstance(pv, dict) and sorted(pv) == sorted(videos)
                else f" (got {sorted(pv) if isinstance(pv, dict) else type(pv).__name__})"))
        empty = [v for v in videos if not pv.get(v)]
        r.ok(not empty, "every per_video record is non-empty" + (f" (empty: {empty})" if empty else ""))
        r.ok(bool(data.get("merged_consensus")), "merged_consensus present and non-empty")
    return r


def mark_complete(job: str, state: dict) -> None:
    s1 = state["stage_1_analysis"]
    j = s1["jobs"][job]
    j.update({"status": "COMPLETED", "videos_audited": len(state["videos"]), "merged_report_saved": True})
    s1["completed_count"] = sum(1 for x in s1["jobs"].values() if x["status"] == "COMPLETED")
    pending = [k for k in sorted(s1["jobs"]) if s1["jobs"][k]["status"] != "COMPLETED"]
    s1["next_job"] = pending[0] if pending else None
    save_state(state)
    print(f"pipeline_state.json: job {job} COMPLETED; completed_count={s1['completed_count']}; next_job={s1['next_job']}")


def record_sha(job: str, state: dict) -> None:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    state["stage_1_analysis"]["jobs"][job]["commit_sha"] = sha
    save_state(state)
    print(f"pipeline_state.json: job {job} commit_sha={sha}")


def validate_ingestion(state: dict) -> Report:
    r = Report("Corpus ingestion")
    videos = state["videos"]
    r.ok(len(videos) == state.get("corpus_video_count") == 17, "corpus is 17 videos video_01..video_17")
    ing = state.get("ingestion", {})
    for v in videos:
        e = ing.get(v, {})
        r.ok(e.get("status") == "VERIFIED", f"{v}: ingestion VERIFIED")
        if e.get("status") == "VERIFIED":
            r.ok(e.get("dropped_frames") == 0 and e.get("frames_extracted") == e.get("total_frames"),
                 f"{v}: {e.get('frames_extracted')}/{e.get('total_frames')} frames, 0 dropped")
        rep = REPO / "local_extracted" / v / "ingest_report.json"
        if rep.exists():
            rr = json.loads(rep.read_text(encoding="utf-8"))
            bad = [k for k, val in rr["checks"].items() if not val]
            r.ok(not bad, f"{v}: local ingest_report.json all checks pass" + (f" (failed: {bad})" if bad else ""))
        else:
            r.ok(False, f"{v}: local_extracted/{v}/ingest_report.json present (media is local-only)", warn=True)
    r.ok(state.get("ingestion_complete") is True, "ingestion_complete is true")
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job")
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument("--mark-complete", action="store_true")
    ap.add_argument("--record-sha")
    ap.add_argument("--ingestion", action="store_true")
    ap.add_argument("--no-deps", action="store_true", help="skip the dependency gate (diagnostics only)")
    a = ap.parse_args()
    state = load_state()
    ok = True

    if a.record_sha:
        record_sha(norm_job(a.record_sha), state)
        return
    if a.ingestion:
        ok = validate_ingestion(state).show()
    if a.job:
        job = norm_job(a.job)
        if job not in state["stage_1_analysis"]["jobs"]:
            sys.exit(f"unknown job {job}")
        if a.verify_all:
            for k in sorted(state["stage_1_analysis"]["jobs"]):
                if k > job:
                    break
                ok &= validate_job(k, state, check_deps=not a.no_deps).show()
            s1 = state["stage_1_analysis"]
            g = Report("Stage 1 completion gate")
            through = [k for k in sorted(s1["jobs"]) if k <= job]
            for k in through:
                jj = s1["jobs"][k]
                g.ok(jj["status"] == "COMPLETED" and jj["videos_audited"] == 17 and jj["merged_report_saved"],
                     f"job {k}: COMPLETED, videos_audited=17, merged_report_saved=true")
            if job == "84":
                g.ok(s1["completed_count"] == 84, "completed_count == 84")
            ok &= g.show()
        else:
            ok &= validate_job(job, state, check_deps=not a.no_deps).show()
        if ok and a.mark_complete:
            mark_complete(job, load_state())
        elif a.mark_complete:
            print("NOT marking complete: validation failed")
    if not (a.job or a.ingestion):
        ap.print_help()
        sys.exit(2)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
