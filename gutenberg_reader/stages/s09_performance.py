"""Stage 09 — Performance: an emotional profile per character, a delivery per line.

Runs after casting, on the final JSON, for the same reason casting does:
only stage 07's cast and labels are real. Two questions, in order:

1. Who is this person when they speak? One validation-model call per batch
   of characters, given who they are (the ledger's dossier, the casting),
   how much they speak, the author's own stage directions on their lines
   counted ("cried ×30, sighed ×12, impatiently ×9") and sample lines from
   across the book. The answer is a profile: expressiveness, baseline,
   energy, typical emotions, a summary, their tells, their arc.
2. How is this line said? A processing-model pass over each chapter in
   windows, every spoken line flagged, the speakers' profiles in front of the
   model and the author's directions visible as the narration they are. The
   answer per line is an emotion, intensity, pace, volume, a vocalization
   and one actor's note. The deterministic cue from the tag is stored
   beside it.

Both are cached under 09-performance/ against fingerprints of exactly what
the model saw, so a resumed run re-merges rather than re-asks, and a
--force-stage 9 redoes only this. Decoding is greedy, as casting's is. A
lost call never raises: the line ships with delivery null and is counted,
and the next run asks again about what is missing.
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from gutenberg_reader import performance as P
from gutenberg_reader import prompts, schemas, text_utils
from gutenberg_reader.cache import atomic_write_json, read_json, stage_complete
from gutenberg_reader.config import Config
from gutenberg_reader.llm import LLMRouter, call_json_with_retries

console = Console()

PERFORMANCE_TEMPERATURE = 0.0
PERFORMANCE_VERSION = "performance-v1"

# Characters profiled per call. Each comes with a dozen sample lines, so six
# is a long prompt already; a lost batch costs the six least-speaking of it.
PROFILE_BATCH = 6
# Lines delivered per call. A 1000-word window of Monte Cristo holds up to
# 91 dialogue lines; at ~70 output tokens a line that answer is slow on a 4B
# model and one failure loses all of them. The window is shown whole each
# time, with [DELIVERY] only on this chunk.
DELIVERY_BATCH = 24
# A delivery runs to ~60 tokens a line, so a full chunk answers in ~1,500;
# capped here, a stalled chunk costs half a minute rather than the two the
# default cap allows. (Chapter 1 of Little Women stalled greedily on a line
# whose vocalization was "sigh": the model wanted to close the object there,
# without a direction, and emitted whitespace until the cap.)
DELIVERY_MAX_TOKENS = 4096
# Segments before a window shown for continuity, as the attribution passes do.
CONTEXT_SEGMENTS = 8
SAMPLE_LINES = 12
SAMPLE_LINE_CHARS = 160

PROFILE_FIELDS = ("expressiveness", "baseline", "energy", "typical_emotions",
                  "confidence", "basis", "summary", "tells", "arc")
DELIVERY_FIELDS = ("emotion", "intensity", "pace", "volume", "vocalization", "direction")
_DELIVERY_ENUMS = {
    "emotion": set(P.EMOTIONS), "intensity": set(P.INTENSITIES),
    "pace": set(P.PACES), "volume": set(P.VOLUMES),
    "vocalization": set(P.VOCALIZATIONS),
}


def run(config: Config, client: LLMRouter, final_path: Path) -> Path:
    """Enrich the assembled book JSON in place. Never raises past a lost LLM
    answer: a book with lines undelivered still installs, and says so."""
    data = read_json(final_path)
    counts = P.speaking_characters(data)
    names = sorted(counts, key=lambda n: (-counts[n], n))
    evidence = P.character_evidence(data, SAMPLE_LINES, SAMPLE_LINE_CHARS)

    profiles = _profile_characters(config, client, data, names, counts, evidence)
    deliveries: dict[int, tuple[dict[int, dict], list[list[int]]]] = {}
    for entry in data.get("chapters", []):
        num = entry["processed"]["chapter_number"]
        deliveries[num] = _perform_chapter(config, client, entry, profiles)

    stats = _merge(data, profiles, deliveries)
    atomic_write_json(final_path, data)

    console.print(
        f"  [dim]profiled {len(profiles)}/{len(names)} speaking characters; "
        f"delivered {stats['delivery_lines']} lines"
        + (f", {stats['missing_lines']} missing" if stats["missing_lines"] else "")
        + "[/dim]"
    )
    return final_path


def _cache_ok(config: Config, path: Path, source: dict) -> dict | None:
    if not stage_complete(path):
        return None
    if config.force_stage is not None and config.force_stage <= 9:
        return None
    payload = read_json(path)
    return payload if payload.get("source") == source else None


# ── Profiles ─────────────────────────────────────────────────────────────────

def _profile_characters(config, client, data, names, counts, evidence) -> dict[str, dict]:
    """{name: profile} for every speaking character a batch answered for."""
    if not names:
        return {}
    chars = {c["name"]: c for c in data.get("characters", [])}
    # The casting's description and distinctive note go into the prompt, so
    # a recast changes the inputs and must change the key.
    casting = [(n, chars.get(n, {}).get("description", ""),
                (chars.get(n, {}).get("voice") or {}).get("distinctive", ""))
               for n in names]
    source = {
        "version": PERFORMANCE_VERSION,
        "model": config.validation_model,
        "speakers": {n: counts[n] for n in names},
        "casting": P.digest(casting),
    }
    cache_path = config.stage_dir(9) / "profiles.json"
    cached = _cache_ok(config, cache_path, source)
    profiles: dict[str, dict] = {}
    if cached is not None:
        profiles = {p["name"]: p for p in cached.get("profiles", []) if p.get("name") in counts}
    todo = [n for n in names if n not in profiles]
    if cached is not None and not todo:
        if config.verbose:
            console.print("[dim]Stage 09: cached profiles reused[/dim]")
        return profiles

    meta = data.get("metadata", {})
    casting_notes = (data.get("production") or {}).get("casting_notes", "")
    failed: list[list[str]] = []
    for i in range(0, len(todo), PROFILE_BATCH):
        batch = todo[i:i + PROFILE_BATCH]
        blocks = [_profile_block(n, chars.get(n, {}), counts[n], evidence.get(n, {}))
                  for n in batch]
        result = call_json_with_retries(
            client, config.validation_model,
            [{"role": "system", "content": prompts.performance_profiles_system()},
             {"role": "user", "content": prompts.performance_profiles_user(
                 meta.get("title", ""), meta.get("author", ""), casting_notes, blocks)}],
            schema=schemas.profiles_schema(batch),
            retries=config.max_retries, what=f"emotional profiles ({batch[0]}…)",
            console=console, temperature=PERFORMANCE_TEMPERATURE,
        )
        if result is None:
            failed.append(batch)
            continue
        for p in result.get("profiles", []):
            name = p.get("name")
            if name in batch and name not in profiles and _valid_profile(p):
                profile = {"name": name, **{k: p[k] for k in PROFILE_FIELDS}}
                profile["author_cues"] = evidence.get(name, {}).get("author_cues", {})
                profiles[name] = profile
    atomic_write_json(cache_path, {
        "source": source,
        "profiles": [profiles[n] for n in names if n in profiles],
        "failed_batches": failed,
    })
    return profiles


def _profile_block(name: str, char: dict, count: int, evidence: dict) -> str:
    lines = [f"{name} — {count} dialogue segments"]
    if char.get("who"):
        lines[0] += f"; who: {char['who']}"
    cast_bits = [b for b in (char.get("description", ""),
                             (char.get("voice") or {}).get("distinctive", "")) if b]
    if cast_bits:
        lines.append("  cast: " + " | ".join(cast_bits))
    cues = evidence.get("author_cues") or {}
    if cues:
        lines.append("  author's directions: "
                     + ", ".join(f"{c} ×{n}" for c, n in cues.items()))
    samples = evidence.get("samples") or []
    if samples:
        lines.append("  sample lines:")
        lines.extend(f"    {s}" for s in samples)
    return "\n".join(lines)


def _valid_profile(p: dict) -> bool:
    """The server enforces the schema; a fake client in tests does not."""
    try:
        return (p["expressiveness"] in P.EXPRESSIVENESS
                and p["baseline"] in P.EMOTIONS
                and p["energy"] in P.ENERGIES
                and all(e in P.EMOTIONS for e in p["typical_emotions"])
                and p["confidence"] in P.CONFIDENCES
                and p["basis"] in P.BASES
                and all(isinstance(p[k], str) for k in ("summary", "tells", "arc")))
    except (KeyError, TypeError):
        return False


# ── Deliveries ───────────────────────────────────────────────────────────────

def _perform_chapter(
    config, client, entry: dict, profiles: dict[str, dict],
) -> tuple[dict[int, dict], list[list[int]]]:
    """({segment index: delivery}, failed [first, last] chunks) for one chapter."""
    processed = entry["processed"]
    segs = processed.get("segments", [])
    num = processed["chapter_number"]
    flagged_all = [i for i, s in enumerate(segs) if P.performable(s)]
    if not flagged_all:
        return {}, []

    speakers = sorted({segs[i]["speaker"] for i in flagged_all})
    shown = {n: P.shown_profile(profiles[n]) for n in speakers if n in profiles}
    source = {
        "version": PERFORMANCE_VERSION,
        "model": config.processing_model,
        # The whole segment list: narration is what the model reads the tags
        # in, and what places the window boundaries.
        "segments": P.digest([(s.get("type"), s.get("text"), s.get("speaker"),
                               s.get("notes")) for s in segs]),
        "profiles": P.digest(shown),
    }
    cache_path = config.stage_dir(9) / f"chapter-{num:02d}.json"
    cached = _cache_ok(config, cache_path, source)
    have: dict[int, dict] = {}
    if cached is not None:
        have = {d["index"]: {k: v for k, v in d.items() if k != "index"}
                for d in cached.get("deliveries", []) if d.get("index") in flagged_all}
        if not cached.get("failed_windows"):
            return have, []

    missing = [i for i in flagged_all if i not in have]
    cues = text_utils.tag_cues(segs)
    title = processed.get("chapter_title", "")
    failed: list[list[int]] = []
    for start, end in text_utils.build_segment_windows(segs, config.chunk_size):
        lines = [i for i in missing if start <= i < end]
        ctx_start = max(0, start - CONTEXT_SEGMENTS)
        window = segs[ctx_start:end]
        present = sorted({s["speaker"] for s in window if P.performable(s)})
        speaker_lines = [P.render_profile(n, profiles.get(n)) for n in present]
        for k in range(0, len(lines), DELIVERY_BATCH):
            chunk = lines[k:k + DELIVERY_BATCH]
            listing = prompts._render_segment_lines(
                window, ctx_start, set(chunk), start - ctx_start, flag_label="[DELIVERY]")
            result = call_json_with_retries(
                client, config.processing_model,
                [{"role": "system", "content": prompts.performance_delivery_system()},
                 {"role": "user", "content": prompts.performance_delivery_user(
                     title, speaker_lines, listing)}],
                schema=schemas.deliveries_schema(chunk[0], chunk[-1], len(chunk)),
                retries=config.max_retries,
                what=f"delivery (chapter {num}, segments {chunk[0]}-{chunk[-1]})",
                console=console, temperature=PERFORMANCE_TEMPERATURE,
                max_tokens=DELIVERY_MAX_TOKENS,
            )
            if result is None:
                failed.append([chunk[0], chunk[-1]])
                continue
            wanted = set(chunk)
            for d in result.get("deliveries", []):
                idx = d.get("index")
                if idx in wanted and idx not in have and _valid_delivery(d):
                    have[idx] = {**{k: d[k] for k in DELIVERY_FIELDS}, "cue": cues.get(idx)}

    atomic_write_json(cache_path, {
        "source": source,
        "deliveries": [{"index": i, **have[i]} for i in sorted(have)],
        "failed_windows": failed,
    })
    return have, failed


def _valid_delivery(d: dict) -> bool:
    try:
        return (all(d[k] in allowed for k, allowed in _DELIVERY_ENUMS.items())
                and isinstance(d["direction"], str))
    except (KeyError, TypeError):
        return False


# ── Merge ────────────────────────────────────────────────────────────────────

def _merge(data: dict, profiles: dict[str, dict],
           deliveries: dict[int, tuple[dict[int, dict], list[list[int]]]]) -> dict:
    for char in data.get("characters", []):
        p = profiles.get(char["name"])
        if p:
            char["emotional_profile"] = {k: v for k, v in p.items() if k != "name"}
    total = delivered = 0
    failed_windows: list[list[int]] = []
    for entry in data.get("chapters", []):
        processed = entry["processed"]
        have, failed = deliveries.get(processed["chapter_number"], ({}, []))
        for i, seg in enumerate(processed.get("segments", [])):
            if P.performable(seg):
                total += 1
                seg["delivery"] = have.get(i)
                delivered += seg["delivery"] is not None
            else:
                seg["delivery"] = None
        failed_windows.extend([processed["chapter_number"], lo, hi] for lo, hi in failed)
    stats = {
        "profiled_characters": len(profiles),
        "delivery_lines": delivered,
        "missing_lines": total - delivered,
        "coverage": round(delivered / total, 4) if total else 1.0,
        "failed_windows": failed_windows,
    }
    data.setdefault("statistics", {})["performance"] = stats
    return stats
