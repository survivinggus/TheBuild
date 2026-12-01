#!/usr/bin/env python3
"""
ingest_corpus.py — Stage 1 deterministic, lossless 17-video corpus ingestion.

Implements File 01 §3 ("Complete-Frame, Full-Video & Full-Audio Ingestion Pipeline")
of docs/01_MASTER_84_JOB_FORENSIC_ANALYSIS_SPEC.md for local_media/video_XX.mp4.

Per video it writes local_extracted/video_XX/:
    meta.json                     ffprobe metadata + exact decoded N, FPS, WxH, colour, audio
    frame_index.json              per-frame pts, timecode, md5, luma/sat, visual deltas, dup flags
    frames_raw/f00000.png..       100% native-resolution lossless PNGs (one per decoded frame)
    frames_hud/f00000.png..       same frames stamped "V01 | F:00687 | 00:22.900" (top-left pill)
    contact_sheets/sheet_001..    5x5 grids, 270x480 tiles -> 1350x2400, every frame represented
    micro_strips/                 1-frame strips around every cut candidate (+ index.json)
    audio_stems/                  mix.wav (48 kHz / 24-bit), vocals/drums/bass/other.wav
                                  (htdemucs, --device cpu), music.wav (= drums+bass+other)
    telemetry_plots/              transcript.json (word-level, frame-aligned), lufs.json,
                                  beats.json, stem_levels.json, visual_deltas.json,
                                  waveform.png, spectrogram.png, spectrogram_vocals.png
    ingest_report.json            verification checks (zero dropped frames etc.)

Neural steps are CPU-only by construction (demucs --device cpu, faster-whisper device=cpu
int8, CUDA_VISIBLE_DEVICES="") so a 4 GB RTX 3050 can never hit CUDA OOM.

Usage:
    python scripts/ingest_corpus.py                     # all 17 videos, then update pipeline_state.json
    python scripts/ingest_corpus.py --videos video_03   # subset (state still records per-video results)
    python scripts/ingest_corpus.py --force             # redo every stage
    python scripts/ingest_corpus.py strip video_03 687 --radius 4 --label dissolve
                                                        # on-demand micro-strip around a frame
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hard CPU lock for every neural library in this process

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
STATE_PATH = REPO / "pipeline_state.json"
CORPUS_MANIFEST = REPO / "corpus_manifest.json"

STAGES = ["meta", "frames", "index", "sheets", "strips", "audio", "stems", "transcript", "telemetry"]
TILE_W, TILE_H, GRID = 270, 480, 5          # contact sheet: 5x5 tiles of 270x480 = 1350x2400
STRIP_RADIUS = 3                             # micro-strip: candidate frame +/- 3 frames
AUDIO_SR = 48000


# ----------------------------------------------------------------------------- utilities
def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frac(s: str) -> float:
    if not s or s in ("0/0", "N/A"):
        return 0.0
    n, _, d = s.partition("/")
    return float(n) / float(d or 1)


def timecode(sec: float) -> str:
    ms = int(round(sec * 1000))
    return f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}.{ms % 1000:03d}"


def vid_short(video_id: str) -> str:
    return "V" + video_id.split("_")[-1]


_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for name in ("DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf", "consolab.ttf", "consola.ttf",
                 "Menlo.ttc", "Courier New Bold.ttf", "courbd.ttf", "LiberationMono-Bold.ttf"):
        try:
            f = ImageFont.truetype(name, size)
            break
        except OSError:
            continue
    else:
        f = ImageFont.load_default(size=size)
    _FONT_CACHE[size] = f
    return f


def draw_pill(img: Image.Image, text: str, size: int, xy=(10, 10)) -> None:
    """Subtle semi-transparent rounded pill with white text (top-left, outside focal zone)."""
    f = font(size)
    d = ImageDraw.Draw(img, "RGBA")
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    pad_x, pad_y = max(3, size // 2), max(2, size // 4)
    x, y = xy
    d.rounded_rectangle((x, y, x + (r - l) + 2 * pad_x, y + (b - t) + 2 * pad_y),
                        radius=(b - t + 2 * pad_y) // 2, fill=(0, 0, 0, 150))
    d.text((x + pad_x - l, y + pad_y - t), text, font=f, fill=(255, 255, 255, 235))


def fit_tile(img: Image.Image, w: int, h: int) -> Image.Image:
    """Resize to exactly w x h; letterbox (no crop) when the aspect differs."""
    if img.size == (w, h):
        return img.copy()
    sw, sh = img.size
    if sw * h == sh * w:
        k = sw // w
        if k * w == sw and k * h == sh:
            return img.reduce(k)
        return img.resize((w, h), Image.LANCZOS)
    s = min(w / sw, h / sh)
    nw, nh = max(1, round(sw * s)), max(1, round(sh * s))
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.paste(img.resize((nw, nh), Image.LANCZOS), ((w - nw) // 2, (h - nh) // 2))
    return canvas


def tool_versions() -> dict:
    v = {"python": sys.version.split()[0]}
    try:
        v["ffmpeg"] = run(["ffmpeg", "-version"]).stdout.splitlines()[0]
    except Exception:
        v["ffmpeg"] = None
    for mod in ("PIL", "numpy", "demucs", "torch", "faster_whisper", "ctranslate2", "librosa",
                "pyloudnorm", "soundfile", "matplotlib"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            v[mod] = None
    return v


# ----------------------------------------------------------------------------- stage: meta
def stage_meta(ctx: dict) -> None:
    src, out, vid = ctx["src"], ctx["out"], ctx["video_id"]
    probe = json.loads(run(["ffprobe", "-v", "quiet", "-print_format", "json",
                            "-show_format", "-show_streams", str(src)]).stdout)
    vs = next(s for s in probe["streams"] if s["codec_type"] == "video")
    aus = [s for s in probe["streams"] if s["codec_type"] == "audio"]
    a = aus[0] if aus else {}

    # Exact decoded frame list (presentation order) with timestamps: the ground truth for N.
    rows = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "frame=best_effort_timestamp_time,duration_time", "-of", "csv=p=0", str(src)]).stdout
    pts = []
    for line in rows.splitlines():
        parts = [p for p in line.strip().split(",") if p != ""]
        if parts and parts[0] not in ("N/A",):
            pts.append(float(parts[0]))
    n_decoded = len(pts)
    t0 = pts[0] if pts else 0.0
    rel = [round(p - t0, 6) for p in pts]
    deltas = np.diff(rel) if len(rel) > 1 else np.array([])
    fps_r = frac(vs.get("r_frame_rate", "0/0"))
    fps_avg = frac(vs.get("avg_frame_rate", "0/0"))
    is_cfr = bool(len(deltas) == 0 or (np.abs(deltas - 1.0 / fps_r).max() < 5e-4 if fps_r else False))
    nonmono = int((deltas <= 0).sum()) if len(deltas) else 0

    w, h = int(vs["width"]), int(vs["height"])
    meta = {
        "video_id": vid,
        "source_file": src.name,
        "source_sha256": sha256_file(src),
        "width": w,
        "height": h,
        "sample_aspect_ratio": vs.get("sample_aspect_ratio"),
        "display_aspect_ratio": vs.get("display_aspect_ratio"),
        "pix_fmt": vs.get("pix_fmt"),
        "fps": fps_r,
        "fps_fraction": vs.get("r_frame_rate"),
        "avg_frame_rate": vs.get("avg_frame_rate"),
        "avg_fps": fps_avg,
        "is_constant_frame_rate": is_cfr,
        "frame_interval_sec": {"min": float(deltas.min()) if len(deltas) else None,
                               "max": float(deltas.max()) if len(deltas) else None,
                               "non_monotonic_count": nonmono},
        "total_frames": n_decoded,
        "frame_index_range": [0, n_decoded - 1],
        "container_nb_frames": int(vs["nb_frames"]) if str(vs.get("nb_frames", "")).isdigit() else None,
        "duration_sec": float(vs.get("duration") or probe["format"].get("duration") or 0),
        "format_duration_sec": float(probe["format"].get("duration") or 0),
        "first_frame_pts_sec": t0,
        "codec": vs.get("codec_name"),
        "codec_profile": vs.get("profile"),
        "video_bit_rate": int(vs["bit_rate"]) if str(vs.get("bit_rate", "")).isdigit() else None,
        "format_bit_rate": int(probe["format"]["bit_rate"]) if str(probe["format"].get("bit_rate", "")).isdigit() else None,
        "color_space": vs.get("color_space"),
        "color_primaries": vs.get("color_primaries"),
        "color_transfer": vs.get("color_transfer"),
        "color_range": vs.get("color_range"),
        "has_audio": bool(aus),
        "audio_stream_count": len(aus),
        "audio_codec": a.get("codec_name"),
        "audio_sr": int(a["sample_rate"]) if a.get("sample_rate") else None,
        "audio_channels": a.get("channels"),
        "audio_channel_layout": a.get("channel_layout"),
        "audio_duration_sec": float(a["duration"]) if a.get("duration") else None,
        "audio_bit_rate": int(a["bit_rate"]) if str(a.get("bit_rate", "")).isdigit() else None,
        "audio_video_duration_delta_sec": (round(float(a["duration"]) - float(vs.get("duration") or 0), 6)
                                           if a.get("duration") and vs.get("duration") else None),
        "extracted_audio": {"sample_rate": AUDIO_SR, "bit_depth": 24, "codec": "pcm_s24le", "channels": 2},
        "rgb_conversion": None,  # filled by the frames stage
        "frame_pts_sec": rel,
        "tool_versions": tool_versions(),
        "ffprobe": probe,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest = read_json(CORPUS_MANIFEST) if CORPUS_MANIFEST.exists() else {}
    expected = manifest.get("videos", {}).get(vid, {}).get("sha256")
    meta["corpus_manifest_sha256_match"] = (expected == meta["source_sha256"]) if expected else None
    if expected and expected != meta["source_sha256"]:
        raise RuntimeError(f"{vid}: source sha256 does not match corpus_manifest.json — wrong file in local_media?")
    write_json(out / "meta.json", meta)
    log(f"{vid}: meta  {w}x{h} @ {fps_r:g} fps ({'CFR' if is_cfr else 'VFR'}), N={n_decoded}, "
        f"codec={meta['codec']}, audio={meta['audio_codec']} {meta['audio_sr']} Hz")


# ----------------------------------------------------------------------------- stage: frames
def stage_frames(ctx: dict) -> None:
    src, out, vid = ctx["src"], ctx["out"], ctx["video_id"]
    meta = read_json(out / "meta.json")
    d = out / "frames_raw"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    # Explicit, documented YUV->RGB conversion: use the stream's tagged matrix/range (ffmpeg's
    # implicit conversion does not honour bt709 tags) with full chroma interpolation + accurate
    # rounding so thin outlines/chroma bleed are reproduced faithfully. No resize (zero downscaling).
    matrix = meta.get("color_space") if meta.get("color_space") in ("bt709", "bt470bg", "smpte170m", "bt2020nc", "fcc", "smpte240m") else "auto"
    matrix = {"bt470bg": "bt601", "smpte170m": "bt601", "bt2020nc": "bt2020"}.get(matrix, matrix)
    in_range = {"tv": "tv", "pc": "pc"}.get(meta.get("color_range") or "", "auto")
    vf = (f"scale=in_color_matrix={matrix}:in_range={in_range}:out_range=pc:"
          f"flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24")
    base = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src)]
    tail = ["-vf", vf, "-pred", "paeth", "-start_number", "0", str(d / "f%05d.png")]
    t = time.time()
    try:
        run(base + ["-vsync", "0"] + tail)                  # File 01 §3.2 literal flag
        sync_flag = "-vsync 0"
    except subprocess.CalledProcessError as e:
        if "vsync" not in (e.stderr or ""):
            raise
        shutil.rmtree(d); d.mkdir(parents=True)
        run(base + ["-fps_mode", "passthrough"] + tail)     # same semantics on newer ffmpeg
        sync_flag = "-fps_mode passthrough"
    n = len(list(d.glob("f*.png")))
    meta["rgb_conversion"] = {"filter": vf, "sync": sync_flag, "png_pred": "paeth (lossless)",
                              "output_pix_fmt": "rgb24", "scaling": "none (native resolution)"}
    write_json(out / "meta.json", meta)
    log(f"{vid}: frames_raw  {n} PNGs in {time.time() - t:.0f}s")


# ----------------------------------------------------------------------------- stage: index (+HUD)
def _index_worker(args):
    i, raw_path, hud_path, label, hud_scale, w, h = args
    im = Image.open(raw_path)
    im.load()
    ok_dims = im.size == (w, h) and im.mode == "RGB"
    im = im.convert("RGB")
    md5 = hashlib.md5(im.tobytes()).hexdigest()
    thumb = im.reduce(20) if (w % 20 == 0 and h % 20 == 0) else im.resize((max(1, w // 20), max(1, h // 20)), Image.BOX)
    hsv = np.asarray(thumb.convert("HSV"), dtype=np.uint8)
    hist, _ = np.histogramdd(hsv.reshape(-1, 3).astype(np.float32), bins=(16, 4, 4),
                             range=((0, 256), (0, 256), (0, 256)))
    hist = (hist.ravel() / max(1, hist.sum())).astype(np.float32)
    luma = np.asarray(thumb.convert("L"), dtype=np.uint8)
    mean_luma = float(np.asarray(im.convert("L"), dtype=np.float32).mean() / 255.0)
    mean_sat = float(hsv[..., 1].mean() / 255.0)
    # HUD frame
    hud = im if hud_scale == 1.0 else im.resize((round(w * hud_scale), round(h * hud_scale)), Image.LANCZOS)
    size = max(10, round(min(hud.size) * 0.024))
    margin = max(6, round(min(hud.size) * 0.012))
    draw_pill(hud, label, size, (margin, margin))
    hud.save(hud_path, compress_level=3)
    return i, ok_dims, md5, hist.tobytes(), luma.tobytes(), luma.shape, mean_luma, mean_sat


def stage_index(ctx: dict) -> None:
    out, vid, workers, hud_scale = ctx["out"], ctx["video_id"], ctx["workers"], ctx["hud_scale"]
    meta = read_json(out / "meta.json")
    n, w, h, fps = meta["total_frames"], meta["width"], meta["height"], meta["fps"]
    pts = meta["frame_pts_sec"]
    hud_dir = out / "frames_hud"
    if hud_dir.exists():
        shutil.rmtree(hud_dir)
    hud_dir.mkdir(parents=True)
    raw_dir = out / "frames_raw"
    jobs = []
    for i in range(n):
        tc = timecode(pts[i] if i < len(pts) else i / fps)
        jobs.append((i, str(raw_dir / f"f{i:05d}.png"), str(hud_dir / f"f{i:05d}.png"),
                     f"{vid_short(vid)} | F:{i:05d} | {tc}", hud_scale, w, h))
    t = time.time()
    res = [None] * n
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_index_worker, jobs, chunksize=8):
            res[r[0]] = r
    hists = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in res])
    lumas = np.stack([np.frombuffer(r[4], dtype=np.uint8).astype(np.int16) for r in res])
    hist_d = np.zeros(n, dtype=np.float64)
    luma_d = np.zeros(n, dtype=np.float64)
    if n > 1:
        hist_d[1:] = 0.5 * np.abs(hists[1:] - hists[:-1]).sum(axis=1)          # 0..1
        luma_d[1:] = np.abs(lumas[1:] - lumas[:-1]).mean(axis=1) / 255.0        # 0..1
    score = 0.5 * hist_d + 0.5 * np.clip(luma_d / 0.25, 0, 1)
    md5s = [r[2] for r in res]
    dup = [i for i in range(1, n) if md5s[i] == md5s[i - 1]]
    frames = [{"f": i, "pts_sec": pts[i] if i < len(pts) else None,
               "tc": timecode(pts[i] if i < len(pts) else i / fps), "md5": md5s[i],
               "dims_ok": res[i][1], "mean_luma": round(res[i][6], 5), "mean_sat": round(res[i][7], 5),
               "hist_delta": round(float(hist_d[i]), 5), "luma_delta": round(float(luma_d[i]), 5),
               "cut_score": round(float(score[i]), 5), "dup_of_prev": md5s[i] == md5s[i - 1] if i else False}
              for i in range(n)]
    write_json(out / "frame_index.json", {
        "video_id": vid, "total_frames": n, "hud_scale": hud_scale,
        "hud_size": [round(w * hud_scale), round(h * hud_scale)],
        "delta_method": "hist_delta = 0.5*L1(HSV 16x4x4 hist, 1/20 thumb); luma_delta = mean|dY|/255 on 1/20 thumb; "
                        "cut_score = 0.5*hist_delta + 0.5*clip(luma_delta/0.25)",
        "dims_mismatch_frames": [i for i in range(n) if not res[i][1]],
        "duplicate_frames": dup, "frames": frames})
    log(f"{vid}: index+HUD  {n} frames, {len(dup)} exact-duplicate frames, "
        f"{sum(not r[1] for r in res)} dim mismatches ({time.time() - t:.0f}s)")


# ----------------------------------------------------------------------------- stage: sheets
def _sheet_worker(args):
    k, frame_ids, raw_dir, sheet_path, n = args
    sheet = Image.new("RGB", (TILE_W * GRID, TILE_H * GRID), (0, 0, 0))
    fsize = 15
    for slot, i in enumerate(frame_ids):
        tile = fit_tile(Image.open(Path(raw_dir) / f"f{i:05d}.png").convert("RGB"), TILE_W, TILE_H)
        draw_pill(tile, f"F:{i:05d}", fsize, (5, 5))
        sheet.paste(tile, ((slot % GRID) * TILE_W, (slot // GRID) * TILE_H))
    for slot in range(len(frame_ids), GRID * GRID):  # mark empty slots on the final sheet
        x, y = (slot % GRID) * TILE_W, (slot // GRID) * TILE_H
        ImageDraw.Draw(sheet).text((x + 8, y + 8), "—", fill=(60, 60, 60), font=font(fsize))
    sheet.save(sheet_path, compress_level=6)
    return k


def stage_sheets(ctx: dict) -> None:
    out, vid = ctx["out"], ctx["video_id"]
    n = read_json(out / "meta.json")["total_frames"]
    d = out / "contact_sheets"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    per = GRID * GRID
    count = math.ceil(n / per)
    jobs = [(k, list(range(k * per, min(n, (k + 1) * per))), str(out / "frames_raw"),
             str(d / f"sheet_{k + 1:03d}.png"), n) for k in range(count)]
    t = time.time()
    with ProcessPoolExecutor(max_workers=ctx["workers"]) as ex:
        list(ex.map(_sheet_worker, jobs))
    write_json(d / "index.json", {"video_id": vid, "tile_size": [TILE_W, TILE_H], "grid": [GRID, GRID],
                                  "sheet_size": [TILE_W * GRID, TILE_H * GRID], "sheet_count": count,
                                  "sheets": [{"sheet": f"sheet_{k + 1:03d}.png", "first_frame": j[1][0],
                                              "last_frame": j[1][-1]} for k, j in enumerate(jobs)]})
    log(f"{vid}: contact_sheets  {count} sheets ({time.time() - t:.0f}s)")


# ----------------------------------------------------------------------------- stage: strips
def detect_cut_candidates(frames: list[dict]) -> tuple[list[dict], dict]:
    """Histogram/luma delta spikes. 'hard' = isolated spike (cut); 'soft' = sustained/moderate
    change (dissolve, whip, fast camera shift). All candidates must be visually verified in Job 02."""
    s = np.array([f["cut_score"] for f in frames], dtype=np.float64)
    n = len(s)
    if n < 3:
        return [], {}
    body = s[1:]
    med = float(np.median(body))
    mad = float(np.median(np.abs(body - med))) or 1e-4
    hard_thr = max(0.18, med + 10 * mad)
    soft_thr = max(0.06, med + 5 * mad)
    cands = []
    for i in range(1, n):
        if s[i] < soft_thr:
            continue
        lo, hi = max(1, i - 2), min(n, i + 3)
        neigh = np.concatenate([s[lo:i], s[i + 1:hi]])
        if len(neigh) and s[i] < neigh.max():
            continue                                     # keep local maxima only
        isolation = float(s[i] / max(1e-6, neigh.max() if len(neigh) else 1e-6))
        tier = "hard" if (s[i] >= hard_thr and isolation >= 2.5) else "soft"
        cands.append({"frame": i, "tier": tier, "cut_score": round(float(s[i]), 5),
                      "hist_delta": frames[i]["hist_delta"], "luma_delta": frames[i]["luma_delta"],
                      "isolation_ratio": round(isolation, 3)})
    return cands, {"median": med, "mad": mad, "hard_threshold": hard_thr, "soft_threshold": soft_thr}


def scenedetect_cuts(src: Path) -> list[int] | None:
    try:
        from scenedetect import ContentDetector, detect
        scenes = detect(str(src), ContentDetector(), show_progress=False)
        return [int(sc[0].get_frames()) for sc in scenes[1:]]
    except Exception as e:  # optional second opinion only
        log(f"  PySceneDetect unavailable/failed ({type(e).__name__}: {e}); histogram detector only")
        return None


def make_strip(out: Path, vid: str, center: int, radius: int, label: str, n: int, frames=None) -> Path:
    ids = [i for i in range(center - radius, center + radius + 1) if 0 <= i < n]
    band = 34
    strip = Image.new("RGB", (TILE_W * len(ids), TILE_H + band), (16, 16, 16))
    d = ImageDraw.Draw(strip)
    for k, i in enumerate(ids):
        tile = fit_tile(Image.open(out / "frames_raw" / f"f{i:05d}.png").convert("RGB"), TILE_W, TILE_H)
        strip.paste(tile, (k * TILE_W, 0))
        txt = f"F:{i:05d}"
        if frames is not None:
            txt += f"  d={frames[i]['cut_score']:.3f}"
        d.text((k * TILE_W + 6, TILE_H + 8), txt, font=font(15),
               fill=(255, 80, 80) if i == center else (230, 230, 230))
        if i == center:
            d.rectangle((k * TILE_W, 0, (k + 1) * TILE_W - 1, TILE_H - 1), outline=(255, 40, 40), width=3)
    p = out / "micro_strips" / f"{label}_c{center:05d}_r{radius}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    strip.save(p, compress_level=6)
    return p


def stage_strips(ctx: dict) -> None:
    out, vid, src = ctx["out"], ctx["video_id"], ctx["src"]
    idx = read_json(out / "frame_index.json")
    frames, n = idx["frames"], idx["total_frames"]
    d = out / "micro_strips"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    cands, thr = detect_cut_candidates(frames)
    sd = scenedetect_cuts(src)
    by_frame = {c["frame"]: c for c in cands}
    for c in cands:
        c["sources"] = ["histogram_delta"]
    for f in sd or []:
        hit = next((by_frame[g] for g in (f, f - 1, f + 1) if g in by_frame), None)
        if hit:
            hit["sources"].append("pyscenedetect_content")
        elif 0 < f < n:
            c = {"frame": f, "tier": "hard", "cut_score": frames[f]["cut_score"],
                 "hist_delta": frames[f]["hist_delta"], "luma_delta": frames[f]["luma_delta"],
                 "isolation_ratio": None, "sources": ["pyscenedetect_content"]}
            cands.append(c); by_frame[f] = c
    cands.sort(key=lambda c: c["frame"])
    t = time.time()
    for c in cands:
        c["strip"] = make_strip(out, vid, c["frame"], STRIP_RADIUS, f"cut_{c['tier']}", n, frames).name
    write_json(d / "index.json", {
        "video_id": vid, "radius": STRIP_RADIUS, "thresholds": thr,
        "pyscenedetect_cuts": sd, "candidate_count": len(cands),
        "hard_count": sum(c["tier"] == "hard" for c in cands),
        "soft_count": sum(c["tier"] == "soft" for c in cands),
        "note": "Candidates are automatic proposals; Job 02 must confirm every boundary visually.",
        "candidates": cands, "on_demand": []})
    log(f"{vid}: micro_strips  {len(cands)} candidates "
        f"({sum(c['tier'] == 'hard' for c in cands)} hard / {sum(c['tier'] == 'soft' for c in cands)} soft; "
        f"PySceneDetect={len(sd) if sd is not None else 'n/a'}) ({time.time() - t:.0f}s)")


# ----------------------------------------------------------------------------- stage: audio
def stage_audio(ctx: dict) -> None:
    src, out, vid = ctx["src"], ctx["out"], ctx["video_id"]
    meta = read_json(out / "meta.json")
    if not meta["has_audio"]:
        raise RuntimeError(f"{vid}: source has no audio stream")
    d = out / "audio_stems"
    d.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-vn", "-acodec", "pcm_s24le",
         "-ar", str(AUDIO_SR), "-ac", "2", str(d / "mix.wav")])
    log(f"{vid}: mix.wav  48 kHz / 24-bit / stereo")


def stage_stems(ctx: dict) -> None:
    import soundfile as sf
    out, vid = ctx["out"], ctx["video_id"]
    d = out / "audio_stems"
    exe = shutil.which("demucs")
    base = [exe] if exe else [sys.executable, "-m", "demucs"]
    t = time.time()
    # MANDATORY CPU flag (File 01 Iron Law 4): never let demucs touch the 4 GB GPU.
    run(base + ["--device", "cpu", "-n", "htdemucs", "--int24", "-o", str(d), str(d / "mix.wav")],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    sep = d / "htdemucs" / "mix"
    mix_info = sf.info(d / "mix.wav")
    demucs_sr = sf.info(sep / "vocals.wav").samplerate      # htdemucs works/writes at 44.1 kHz
    for stem in ("vocals", "drums", "bass", "other"):
        dst = d / f"{stem}.wav"
        if demucs_sr == AUDIO_SR:
            shutil.move(str(sep / f"{stem}.wav"), str(dst))
        else:
            # back to the corpus clock: 48 kHz / 24-bit, same resampler as mix.wav (ffmpeg swr default)
            run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(sep / f"{stem}.wav"),
                 "-acodec", "pcm_s24le", "-ar", str(AUDIO_SR), "-ac", "2", str(dst)])
        y, _ = sf.read(dst, dtype="float64", always_2d=True)
        if len(y) != mix_info.frames:                           # sample-exact alignment with mix.wav
            if abs(len(y) - mix_info.frames) > int(0.01 * AUDIO_SR):
                raise RuntimeError(f"{vid}: stem {stem} length {len(y)} vs mix {mix_info.frames}")
            y = y[:mix_info.frames] if len(y) > mix_info.frames else \
                np.vstack([y, np.zeros((mix_info.frames - len(y), y.shape[1]))])
            sf.write(dst, y, AUDIO_SR, subtype="PCM_24")
    shutil.rmtree(d / "htdemucs")
    data = {s: sf.read(d / f"{s}.wav", dtype="float64")[0] for s in ("drums", "bass", "other")}
    music = data["drums"] + data["bass"] + data["other"]
    peak = float(np.abs(music).max())
    sf.write(d / "music.wav", np.clip(music, -1.0, 1.0), AUDIO_SR, subtype="PCM_24")
    mix = sf.read(d / "mix.wav", dtype="float64")[0]
    voc = sf.read(d / "vocals.wav", dtype="float64")[0]
    m = min(len(mix), len(voc), len(music))
    resid = mix[:m] - voc[:m] - music[:m]
    rdb = 10 * math.log10(max(1e-20, float((resid ** 2).mean())) / max(1e-20, float((mix[:m] ** 2).mean())))
    write_json(d / "stems_info.json", {
        "model": "htdemucs", "device": "cpu", "bit_depth": 24, "sample_rate": AUDIO_SR,
        "demucs_native_sample_rate": demucs_sr,
        "resampled_to_48k": demucs_sr != AUDIO_SR,
        "stems": ["vocals", "drums", "bass", "other"],
        "derived": {"music": "drums + bass + other (all non-vocal content: music + foley + sfx + ambience)"},
        "music_sum_peak": peak, "music_clipped": peak > 1.0,
        "reconstruction_residual_db_rel_mix": round(rdb, 2)})
    log(f"{vid}: stems  vocals/drums/bass/other + music (residual {rdb:.1f} dB) ({time.time() - t:.0f}s)")


# ----------------------------------------------------------------------------- stage: transcript
_WHISPER = {}


def load_audio_16k(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def stage_transcript(ctx: dict) -> None:
    from faster_whisper import WhisperModel
    out, vid = ctx["out"], ctx["video_id"]
    meta = read_json(out / "meta.json")
    fps, n = meta["fps"], meta["total_frames"]
    model_name = ctx["whisper_model"]
    if model_name not in _WHISPER:
        _WHISPER[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8",
                                            cpu_threads=ctx["workers"])
    model = _WHISPER[model_name]
    src_wav = out / "audio_stems" / "vocals.wav"
    t = time.time()
    params = dict(language=ctx["language"], word_timestamps=True, beam_size=5, temperature=0.0,
                  condition_on_previous_text=False, vad_filter=False)
    segs, info = model.transcribe(load_audio_16k(src_wav), **params)
    fr = lambda s: int(min(n - 1, max(0, round(s * fps))))   # File 01 §3.7: frame = round(sec * fps)
    segments, words = [], []
    for s in segs:
        ws = []
        for w in (s.words or []):
            wd = {"word": w.word.strip(), "start_sec": round(float(w.start), 3), "end_sec": round(float(w.end), 3),
                  "start_frame": fr(w.start), "end_frame": fr(w.end), "probability": round(float(w.probability), 4)}
            ws.append(wd)
            words.append({**wd, "segment_id": s.id})
        segments.append({"id": s.id, "start_sec": round(float(s.start), 3), "end_sec": round(float(s.end), 3),
                         "start_frame": fr(s.start), "end_frame": fr(s.end), "text": s.text.strip(),
                         "avg_logprob": round(float(s.avg_logprob), 4),
                         "no_speech_prob": round(float(s.no_speech_prob), 4), "words": ws})
    d = out / "telemetry_plots"
    write_json(d / "transcript.json", {
        "video_id": vid, "source_audio": "audio_stems/vocals.wav (htdemucs)", "engine": "faster-whisper",
        "model": model_name, "device": "cpu", "compute_type": "int8", "params": params,
        "language": info.language, "language_probability": round(float(info.language_probability), 4),
        "fps": fps, "frame_mapping": "frame = round(sec * fps), clamped to [0, N-1]",
        "word_count": len(words), "segments": segments, "words": words,
        "caveat": "ASR draft — Job 04 must verify every word against vocals.wav before treating it as verbatim."})
    (d / "transcript.txt").write_text("\n".join(f"[{s['start_frame']:05d}-{s['end_frame']:05d}] {s['text']}"
                                                for s in segments) + "\n", encoding="utf-8")
    log(f"{vid}: transcript  {len(words)} words, {len(segments)} segments ({time.time() - t:.0f}s)")


# ----------------------------------------------------------------------------- stage: telemetry
def _k_weighted(x: np.ndarray, sr: int) -> np.ndarray:
    import pyloudnorm as pyln
    meter = pyln.Meter(sr)
    y = x.copy()
    for _, filt in meter._filters.items():
        y = filt.apply_filter(y)
    return y


def _window_loudness(kw: np.ndarray, sr: int, ends: np.ndarray, win: float) -> np.ndarray:
    """Ungated BS.1770 loudness of trailing windows ending at sample indices `ends`."""
    ms = (kw ** 2)
    cs = np.vstack([np.zeros((1, ms.shape[1])), np.cumsum(ms, axis=0)])
    L = int(round(win * sr))
    hi = np.clip(ends, 0, len(ms))
    lo = np.clip(hi - L, 0, None)
    span = np.maximum(1, hi - lo)
    power = ((cs[hi] - cs[lo]) / span[:, None]).sum(axis=1)     # G = 1.0 for L/R
    with np.errstate(divide="ignore"):
        return np.where(power > 0, -0.691 + 10 * np.log10(power), -np.inf)


def _ebur128(path: Path) -> dict:
    err = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-af",
                          "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    summ = err[err.rfind("Summary:"):]
    out = {}
    for key, tag in (("integrated_lufs", "I:"), ("lra_lu", "LRA:"), ("true_peak_dbtp", "Peak:")):
        pos = summ.find(tag)
        if pos >= 0:
            try:
                out[key] = float(summ[pos + len(tag):].split()[0])
            except ValueError:
                out[key] = None
    return out


def _plot_tracks(path: Path, tracks: list[tuple[str, np.ndarray]], sr: int, n: int, fps: float, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    width_px = max(2400, min(12000, n * 3))
    fig, axes = plt.subplots(len(tracks), 1, figsize=(width_px / 100, 1.6 * len(tracks) + 0.8), dpi=100, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (name, y) in zip(axes, tracks):
        mono = y.mean(axis=1) if y.ndim == 2 else y
        spf = sr / fps
        # per-frame min/max envelope -> exact frame alignment on the x axis
        edges = (np.arange(n + 1) * spf).astype(int)
        if len(mono) < edges[-1]:                     # audio ends before the last video frame
            mono = np.concatenate([mono, np.zeros(edges[-1] - len(mono))])
        mins = np.array([mono[a:b].min() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
        maxs = np.array([mono[a:b].max() if b > a else 0 for a, b in zip(edges[:-1], edges[1:])])
        x = np.arange(n)
        ax.fill_between(x, mins, maxs, step="mid", linewidth=0, color="#2a6fdb")
        ax.set_ylim(-1, 1); ax.set_ylabel(name, rotation=0, ha="right", va="center")
        ax.set_xlim(0, n - 1)
        for f in range(0, n, int(round(fps))):
            ax.axvline(f, color="#cccccc", linewidth=0.4, zorder=0)
    axes[-1].set_xticks(list(range(0, n, int(round(fps * 5)))))
    axes[-1].set_xlabel(f"video frame index (0..{n - 1}) — light grid = 1 s @ {fps:g} fps")
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_spectrogram(path: Path, y: np.ndarray, sr: int, n: int, fps: float, title: str):
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mono = y.mean(axis=1) if y.ndim == 2 else y
    hop = int(round(sr / fps))                                     # one STFT column per video frame
    S = librosa.feature.melspectrogram(y=mono.astype(np.float32), sr=sr, n_fft=4096, hop_length=hop,
                                       n_mels=160, fmax=sr // 2, center=False)
    S_db = librosa.power_to_db(S, ref=np.max)[:, :n]
    width_px = max(2400, min(12000, n * 3))
    fig, ax = plt.subplots(figsize=(width_px / 100, 6), dpi=100)
    ax.imshow(S_db, origin="lower", aspect="auto", cmap="magma", extent=(0, S_db.shape[1], 0, S_db.shape[0]))
    mel_ticks = librosa.mel_frequencies(n_mels=160, fmax=sr // 2)
    yt = [0, 40, 80, 120, 159]
    ax.set_yticks(yt, [f"{int(mel_ticks[i])} Hz" for i in yt])
    ax.set_xticks(list(range(0, n, int(round(fps * 5)))))
    ax.set_xlabel(f"video frame index (column = 1 frame, hop {hop} samples)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def stage_telemetry(ctx: dict) -> None:
    import librosa
    import pyloudnorm as pyln
    import soundfile as sf
    out, vid = ctx["out"], ctx["video_id"]
    meta = read_json(out / "meta.json")
    fps, n = meta["fps"], meta["total_frames"]
    a, d = out / "audio_stems", out / "telemetry_plots"
    d.mkdir(parents=True, exist_ok=True)
    t = time.time()
    tracks = {s: sf.read(a / f"{s}.wav", dtype="float64", always_2d=True)[0]
              for s in ("mix", "vocals", "music", "drums", "bass", "other")}
    sr = AUDIO_SR
    meter = pyln.Meter(sr)
    frame_end_samples = (np.round((np.arange(n) + 1) / fps * sr)).astype(int)

    # --- lufs.json
    kw = _k_weighted(tracks["mix"], sr)
    st = _window_loudness(kw, sr, frame_end_samples, 3.0)
    mo = _window_loudness(kw, sr, frame_end_samples, 0.4)
    clean = lambda arr: [None if not np.isfinite(v) else round(float(v), 2) for v in arr]
    def _integ(v):
        if np.abs(v).max() <= 0:
            return None
        x = float(meter.integrated_loudness(v))
        return round(x, 2) if np.isfinite(x) else None
    integ = {k: _integ(v) for k, v in tracks.items()}
    write_json(d / "lufs.json", {
        "video_id": vid, "standard": "ITU-R BS.1770-4 (pyloudnorm K-weighting)", "fps": fps,
        "integrated_lufs": integ["mix"], "integrated_lufs_per_stem": integ,
        "ffmpeg_ebur128_mix": _ebur128(a / "mix.wav"),
        "curve_definition": "value[f] = ungated loudness of trailing window ending at (f+1)/fps",
        "short_term_3s_lufs_per_frame": clean(st), "momentary_400ms_lufs_per_frame": clean(mo)})

    # --- stem_levels.json (per-frame RMS dBFS per stem: layer-activity telemetry for Job 05)
    edges = np.concatenate([[0], frame_end_samples])
    levels = {}
    for k, y in tracks.items():
        mono = y.mean(axis=1)
        cs = np.concatenate([[0.0], np.cumsum(mono ** 2)])
        hi = np.clip(edges[1:], 0, len(mono)); lo = np.clip(edges[:-1], 0, len(mono))
        rms = np.sqrt((cs[hi] - cs[lo]) / np.maximum(1, hi - lo))
        with np.errstate(divide="ignore"):
            levels[k] = [None if r <= 0 else round(float(20 * np.log10(r)), 2) for r in rms]
    write_json(d / "stem_levels.json", {"video_id": vid, "fps": fps, "unit": "RMS dBFS per video frame (mono sum)",
                                        "levels": levels})

    # --- beats.json
    def beats_of(y):
        mono = y.mean(axis=1).astype(np.float32)
        tempo, bf = librosa.beat.beat_track(y=mono, sr=sr, units="time")
        return float(np.atleast_1d(tempo)[0]), [round(float(x), 3) for x in bf]
    bpm_music, beat_t = beats_of(tracks["music"])
    bpm_mix, beat_t_mix = beats_of(tracks["mix"])
    onset = lambda y: [round(float(x), 3) for x in librosa.onset.onset_detect(
        y=y.mean(axis=1).astype(np.float32), sr=sr, units="time", backtrack=False)]
    to_f = lambda ts: [int(min(n - 1, round(x * fps))) for x in ts]
    on_mix, on_drums, on_other = onset(tracks["mix"]), onset(tracks["drums"]), onset(tracks["other"])
    write_json(d / "beats.json", {
        "video_id": vid, "engine": f"librosa {librosa.__version__}", "fps": fps,
        "music_stem": {"tempo_bpm": round(bpm_music, 2), "beat_times_sec": beat_t, "beat_frames": to_f(beat_t)},
        "mix": {"tempo_bpm": round(bpm_mix, 2), "beat_times_sec": beat_t_mix, "beat_frames": to_f(beat_t_mix)},
        "onsets": {"mix": {"times_sec": on_mix, "frames": to_f(on_mix)},
                   "drums": {"times_sec": on_drums, "frames": to_f(on_drums)},
                   "other": {"times_sec": on_other, "frames": to_f(on_other)}},
        "caveat": "Automatic beat tracking; tempo per cue is established in Job 76."})

    # --- visual_deltas.json (copy of per-frame cut score for audio/visual overlay work)
    idx = read_json(out / "frame_index.json")
    write_json(d / "visual_deltas.json", {"video_id": vid, "cut_score": [f["cut_score"] for f in idx["frames"]],
                                          "mean_luma": [f["mean_luma"] for f in idx["frames"]]})

    # --- plots
    _plot_tracks(d / "waveform.png", [(k, tracks[k]) for k in ("mix", "vocals", "music", "drums", "bass", "other")],
                 sr, n, fps, f"{vid} — frame-aligned waveforms (mix + htdemucs stems)")
    _plot_spectrogram(d / "spectrogram.png", tracks["mix"], sr, n, fps, f"{vid} — mix Mel-spectrogram")
    _plot_spectrogram(d / "spectrogram_vocals.png", tracks["vocals"], sr, n, fps, f"{vid} — vocals Mel-spectrogram")
    log(f"{vid}: telemetry  LUFS {integ['mix']}, BPM(music) {bpm_music:.1f}, plots ({time.time() - t:.0f}s)")


# ----------------------------------------------------------------------------- verification
def verify_video(out: Path, vid: str) -> dict:
    import soundfile as sf
    checks, info = {}, {}
    meta = read_json(out / "meta.json")
    n = meta["total_frames"]
    raw = sorted(p.name for p in (out / "frames_raw").glob("f*.png"))
    hud = sorted(p.name for p in (out / "frames_hud").glob("f*.png"))
    expected = [f"f{i:05d}.png" for i in range(n)]
    checks["n_positive"] = n > 0
    checks["frames_raw_complete_contiguous"] = raw == expected
    checks["frames_hud_complete_contiguous"] = hud == expected
    checks["container_nb_frames_match"] = meta["container_nb_frames"] in (None, n)
    checks["pts_count_match"] = len(meta["frame_pts_sec"]) == n
    checks["pts_monotonic"] = meta["frame_interval_sec"]["non_monotonic_count"] == 0
    idx = read_json(out / "frame_index.json")
    checks["all_frames_native_dims"] = not idx["dims_mismatch_frames"] and idx["total_frames"] == n
    with Image.open(out / "frames_raw" / expected[-1]) as im:
        checks["last_frame_dims"] = im.size == (meta["width"], meta["height"])
    sheets = sorted((out / "contact_sheets").glob("sheet_*.png"))
    checks["contact_sheets_cover_all_frames"] = len(sheets) == math.ceil(n / 25)
    with Image.open(sheets[0]) as im:
        checks["contact_sheet_size_1350x2400"] = im.size == (TILE_W * GRID, TILE_H * GRID)
    strips = read_json(out / "micro_strips" / "index.json")
    checks["micro_strips_written"] = all((out / "micro_strips" / c["strip"]).exists() for c in strips["candidates"])
    a = out / "audio_stems"
    mi = sf.info(a / "mix.wav")
    checks["mix_48k_24bit_stereo"] = (mi.samplerate == AUDIO_SR and mi.subtype == "PCM_24" and mi.channels == 2)
    lens = {}
    for s in ("vocals", "drums", "bass", "other", "music"):
        si = sf.info(a / f"{s}.wav")
        lens[s] = si.frames
        checks[f"stem_{s}_48k_24bit"] = si.samplerate == AUDIO_SR and si.subtype == "PCM_24"
    checks["stems_length_match_mix"] = all(abs(v - mi.frames) <= 2 for v in lens.values())
    for f in ("transcript.json", "lufs.json", "beats.json", "stem_levels.json", "waveform.png", "spectrogram.png"):
        checks[f"telemetry_{f}"] = (out / "telemetry_plots" / f).exists()
    tr = read_json(out / "telemetry_plots" / "transcript.json")
    checks["transcript_frames_in_range"] = all(0 <= w["start_frame"] <= w["end_frame"] <= n - 1 for w in tr["words"])
    lu = read_json(out / "telemetry_plots" / "lufs.json")
    checks["lufs_curve_per_frame"] = len(lu["short_term_3s_lufs_per_frame"]) == n
    info.update({"total_frames": n, "frames_raw": len(raw), "frames_hud": len(hud),
                 "dropped_frames": n - len(raw) if len(raw) <= n else 0,
                 "container_nb_frames": meta["container_nb_frames"],
                 "duplicate_frames": len(idx["duplicate_frames"]), "contact_sheets": len(sheets),
                 "cut_candidates_hard": strips["hard_count"], "cut_candidates_soft": strips["soft_count"],
                 "mix_duration_sec": round(mi.frames / AUDIO_SR, 4), "transcript_words": tr["word_count"],
                 "integrated_lufs": lu["integrated_lufs"],
                 "true_peak_dbtp": lu["ffmpeg_ebur128_mix"].get("true_peak_dbtp")})
    passed = all(checks.values())
    rep = {"video_id": vid, "status": "VERIFIED" if passed else "FAILED", "checks": checks, "info": info,
           "verified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_json(out / "ingest_report.json", rep)
    return rep


# ----------------------------------------------------------------------------- orchestration
STAGE_FN = {"meta": stage_meta, "frames": stage_frames, "index": stage_index, "sheets": stage_sheets,
            "strips": stage_strips, "audio": stage_audio, "stems": stage_stems,
            "transcript": stage_transcript, "telemetry": stage_telemetry}


def ingest_video(vid: str, args) -> dict:
    src = (REPO / args.media_dir / f"{vid}.mp4").resolve()
    out = (REPO / args.out_dir / vid).resolve()
    if not src.exists():
        return {"video_id": vid, "status": "FAILED", "error": f"missing {src}"}
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / ".stages_done.json"
    done = read_json(done_path) if done_path.exists() and not args.force else {}
    ctx = {"video_id": vid, "src": src, "out": out, "workers": args.workers, "hud_scale": args.hud_scale,
           "whisper_model": args.whisper_model, "language": args.language}
    t = time.time()
    try:
        for st in STAGES:
            fp = {"hud_scale": args.hud_scale} if st == "index" else \
                 {"whisper_model": args.whisper_model, "language": args.language} if st == "transcript" else {}
            if done.get(st) == fp:
                continue
            STAGE_FN[st](ctx)
            done[st] = fp
            # a redone upstream stage invalidates everything downstream
            for later in STAGES[STAGES.index(st) + 1:]:
                done.pop(later, None)
            write_json(done_path, done)
        rep = verify_video(out, vid)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"video_id": vid, "status": "FAILED", "error": f"{type(e).__name__}: {e}"}
    rep["elapsed_sec"] = round(time.time() - t, 1)
    log(f"{vid}: {rep['status']}  ({rep['elapsed_sec']}s)"
        + ("" if rep["status"] == "VERIFIED" else f"  failed checks: {[k for k, v in rep['checks'].items() if not v]}"))
    return rep


def update_state(results: dict, args) -> dict:
    state = read_json(STATE_PATH)
    ing = state.setdefault("ingestion", {})
    for vid, rep in results.items():
        e = ing.setdefault(vid, {})
        if rep["status"] != "VERIFIED":
            e.update({"status": "FAILED", "error": rep.get("error") or
                      [k for k, v in rep.get("checks", {}).items() if not v]})
            continue
        meta = read_json(REPO / args.out_dir / vid / "meta.json")
        e.clear()
        e.update({"status": "VERIFIED", "source_file": meta["source_file"], "source_sha256": meta["source_sha256"],
                  "width": meta["width"], "height": meta["height"], "fps": meta["fps"],
                  "is_constant_frame_rate": meta["is_constant_frame_rate"], "total_frames": meta["total_frames"],
                  "frame_index_range": meta["frame_index_range"], "duration_sec": meta["duration_sec"],
                  "codec": meta["codec"], "pix_fmt": meta["pix_fmt"], "color_space": meta["color_space"],
                  "audio_codec": meta["audio_codec"], "audio_sr_source": meta["audio_sr"],
                  "frames_extracted": rep["info"]["frames_raw"], "dropped_frames": rep["info"]["dropped_frames"],
                  "duplicate_frames": rep["info"]["duplicate_frames"],
                  "contact_sheets": rep["info"]["contact_sheets"],
                  "cut_candidates_hard": rep["info"]["cut_candidates_hard"],
                  "cut_candidates_soft": rep["info"]["cut_candidates_soft"],
                  "transcript_words": rep["info"]["transcript_words"],
                  "integrated_lufs": rep["info"]["integrated_lufs"],
                  "true_peak_dbtp": rep["info"]["true_peak_dbtp"], "hud_scale": args.hud_scale,
                  "whisper_model": args.whisper_model, "verified_utc": rep["verified_utc"]})
    all_ok = all(ing.get(v, {}).get("status") == "VERIFIED" and ing[v].get("dropped_frames") == 0
                 for v in state["videos"])
    state["ingestion_complete"] = bool(all_ok)
    state["ingestion_settings"] = {"frames_raw": "native-resolution lossless PNG (rgb24, explicit tagged-matrix conversion)",
                                   "hud_scale": args.hud_scale, "audio": "48 kHz / 24-bit PCM stereo",
                                   "stems": "htdemucs --device cpu (vocals, drums, bass, other) + music = drums+bass+other",
                                   "asr": f"faster-whisper {args.whisper_model} cpu/int8 on vocals stem",
                                   "contact_sheet": "5x5, 270x480 tiles, 1350x2400"}
    write_json(STATE_PATH, state)
    return state


def print_table(state: dict) -> None:
    ing = state.get("ingestion", {})
    hdr = f"{'video':9} {'status':9} {'WxH':10} {'fps':>6} {'N':>6} {'dur(s)':>8} {'dropped':>7} {'dups':>5}  source"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for v in state["videos"]:
        e = ing.get(v, {})
        if e.get("status") == "VERIFIED":
            print(f"{v:9} {e['status']:9} {str(e['width']) + 'x' + str(e['height']):10} {e['fps']:>6g} "
                  f"{e['total_frames']:>6} {e['duration_sec']:>8.3f} {e['dropped_frames']:>7} "
                  f"{e['duplicate_frames']:>5}  {e['source_file']}")
        else:
            print(f"{v:9} {e.get('status', 'PENDING'):9} {e.get('error', '')}")
    ok = sum(ing.get(v, {}).get("status") == "VERIFIED" for v in state["videos"])
    print(f"\n{ok}/{len(state['videos'])} videos VERIFIED — ingestion_complete={state['ingestion_complete']}")


def preflight(vids: list[str], args) -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"ERROR: {tool} not found on PATH")
    est = 0
    for v in vids:
        p = REPO / args.media_dir / f"{v}.mp4"
        if p.exists():
            r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=width,height,nb_frames,duration,r_frame_rate", "-of", "json", str(p)])
            s = json.loads(r.stdout)["streams"][0]
            nf = int(s.get("nb_frames") or float(s.get("duration", 60)) * frac(s["r_frame_rate"]))
            px = int(s["width"]) * int(s["height"]) * 3
            est += nf * px * 0.18 * (1 + args.hud_scale ** 2) + nf / 25 * 3e6 + 150e6
    free = shutil.disk_usage(REPO).free
    log(f"preflight: {len(vids)} videos, estimated output {est / 1e9:.1f} GB, free {free / 1e9:.1f} GB")
    if est > free * 0.95:
        log("WARNING: estimated output exceeds free disk; consider --hud-scale 0.5 or freeing space")


def cmd_strip(args) -> None:
    out = REPO / args.out_dir / args.video
    n = read_json(out / "meta.json")["total_frames"]
    if not 0 <= args.center < n:
        sys.exit(f"center frame {args.center} outside 0..{n - 1}")
    frames = read_json(out / "frame_index.json")["frames"]
    p = make_strip(out, args.video, args.center, args.radius, args.label, n, frames)
    ip = out / "micro_strips" / "index.json"
    idx = read_json(ip)
    idx.setdefault("on_demand", []).append({"frame": args.center, "radius": args.radius, "label": args.label,
                                            "strip": p.name})
    write_json(ip, idx)
    print(p)


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("run", "strip"):
        argv = ["run"] + argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="ingest videos (default)")
    r.add_argument("--videos", nargs="*", help="subset, e.g. video_01 video_02 (default: all in pipeline_state.json)")
    r.add_argument("--media-dir", default="local_media")
    r.add_argument("--out-dir", default="local_extracted")
    r.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    r.add_argument("--hud-scale", type=float, default=1.0,
                   help="HUD frame scale vs native (1.0 = native; 0.5 halves disk use). frames_raw are always native.")
    r.add_argument("--whisper-model", default="large-v3")
    r.add_argument("--language", default="en")
    r.add_argument("--force", action="store_true", help="redo all stages")
    r.add_argument("--no-state-update", action="store_true")
    s = sub.add_parser("strip", help="on-demand 1-frame micro-strip")
    s.add_argument("video"); s.add_argument("center", type=int)
    s.add_argument("--radius", type=int, default=4)
    s.add_argument("--label", default="ondemand")
    s.add_argument("--out-dir", default="local_extracted")
    args = ap.parse_args(argv)
    if args.cmd == "strip":
        return cmd_strip(args)

    state = read_json(STATE_PATH)
    vids = args.videos or state["videos"]
    preflight(vids, args)
    results = {}
    t = time.time()
    for v in vids:
        log(f"===== {v} =====")
        results[v] = ingest_video(v, args)
    if not args.no_state_update:
        state = update_state(results, args)
    print_table(state)
    log(f"total {time.time() - t:.0f}s")
    ok = all(r["status"] == "VERIFIED" for r in results.values())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
