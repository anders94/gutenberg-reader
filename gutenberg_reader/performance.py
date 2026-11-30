"""The performance vocabulary and the deterministic evidence behind it.

A full-featured TTS engine can play a line angry or tender, whispered or
shouted, with a sigh before it. The book JSON tells it who speaks and what
the voice sounds like; this module is the half that says how each line is
spoken: a closed vocabulary (so a renderer can switch on the values and the
model cannot invent them), and the evidence the author gives for free — the
speech verbs, adverbs and manner phrases in attribution tags ("grumbled Jo",
"cried his wife, impatiently", "said in an altered tone").

Pure: nothing here calls a model. Schemas and prompts import the vocabulary
from here so the shape stated in a prompt cannot drift from what guided
decoding enforces.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

from gutenberg_reader import text_utils

# One value per distinct, playable vocal delivery, each with the gloss the
# prompt shows. Small enough for a 4B model to choose from reliably; rich
# enough that an audiobook does not come out in three moods.
EMOTION_GLOSSES: dict[str, str] = {
    "neutral": "plain statement, information, routine exchange",
    "calm": "composed, soothing, reassuring",
    "tender": "affectionate, warm, loving, grateful",
    "cheerful": "bright, happy, upbeat",
    "amused": "finding it funny, laughing at or with",
    "playful": "teasing, mischievous, flirtatious",
    "excited": "eager, animated, thrilled",
    "confident": "proud, assured, boastful",
    "sad": "sorrowful, grieving, hurt",
    "regretful": "apologetic, remorseful, ashamed",
    "anxious": "worried, nervous, uneasy, embarrassed",
    "afraid": "frightened, alarmed, panicked",
    "angry": "furious, outraged",
    "irritated": "impatient, annoyed, exasperated",
    "scornful": "contemptuous, disdainful, disgusted",
    "bitter": "resentful, sulky, aggrieved",
    "surprised": "astonished, startled",
    "puzzled": "confused, hesitant, uncertain",
    "pleading": "imploring, begging, coaxing",
    "stern": "commanding, severe, reproving",
    "solemn": "grave, serious, earnest, formal",
    "sarcastic": "ironic, dry, mocking",
    "weary": "tired, resigned, bored",
    "resolute": "determined, defiant, firm",
    "thoughtful": "reflective, musing, dreamy",
}
EMOTIONS = list(EMOTION_GLOSSES)

# How strongly the line is played.
INTENSITIES = ["low", "medium", "high"]
# Relative to this speaker's own normal, and named so: stage 08's voice.pace
# is absolute ("brisk"), and "faster" cannot be mistaken for it.
PACES = ["slower", "normal", "faster"]
VOLUMES = ["whisper", "quiet", "normal", "loud", "shout"]
# A non-speech sound added to the line.
VOCALIZATIONS = ["none", "laugh", "sigh", "sob", "gasp", "groan", "scoff"]

# How much of what a character feels reaches their voice.
EXPRESSIVENESS = ["restrained", "measured", "expressive", "exaggerated"]
ENERGIES = ["low", "medium", "high"]
CONFIDENCES = ["high", "medium", "low"]
BASES = ["known_work", "inferred_from_text"]

RESERVED_SPEAKERS = frozenset({"Unknown", "Narrator", text_utils.CITATION_SPEAKER})

# The fields of a profile the delivery prompt shows. Hashed into each
# chapter's cache key, so a re-profiled character re-asks only the chapters
# they speak in, and a change to a field nobody sees re-asks nothing.
PROFILE_SHOWN_FIELDS = ("expressiveness", "baseline", "energy",
                        "typical_emotions", "summary", "tells", "arc")


def glossary() -> str:
    return "\n".join(f"  {name} — {gloss}" for name, gloss in EMOTION_GLOSSES.items())


def quoted(values: list[str]) -> str:
    """'"low" | "medium" | "high"' — the shape a prompt states an enum in."""
    return " | ".join(f'"{v}"' for v in values)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


# ── Evidence ─────────────────────────────────────────────────────────────────

def performable(seg: dict) -> bool:
    """A dialogue line a renderer will voice: spoken, not a citation or a
    heading. Unknown lines count — they are voiced too, from the scene."""
    return (seg.get("type") == "dialogue"
            and bool(seg.get("speaker"))
            and seg.get("speaker") != text_utils.CITATION_SPEAKER
            and seg.get("notes") not in ("citation", "heading"))


def speaking_characters(data: dict) -> dict[str, int]:
    """Dialogue counts per named speaker, from the assembled segments."""
    counts: Counter = Counter()
    for entry in data.get("chapters", []):
        for seg in entry.get("processed", {}).get("segments", []):
            if performable(seg) and seg["speaker"] not in RESERVED_SPEAKERS:
                counts[seg["speaker"]] += 1
    return dict(counts)


def is_expressive(parts: tuple[str, str, str] | None) -> bool:
    """A cue that says something about delivery: a verb beyond "said", an
    adverb, or a manner phrase."""
    if parts is None:
        return False
    verb, adverb, manner = parts
    return bool(adverb or manner or verb not in text_utils.NEUTRAL_VERBS)


def character_evidence(
    data: dict, sample_lines: int, line_chars: int,
) -> dict[str, dict]:
    """Per named speaker: the author's cues counted and sample lines.

    author_cues counts each cue part — verb, adverb, manner phrase — over
    every tagged line of theirs, so a profile can see "cried ×30, sighed
    ×12, impatiently ×9". Samples: the lines with the strongest cues first,
    then lines spaced evenly over the book, in reading order.
    """
    lines: dict[str, list[tuple[tuple[str, str, str] | None, str]]] = {}
    cues: dict[str, Counter] = {}
    for entry in data.get("chapters", []):
        segs = entry.get("processed", {}).get("segments", [])
        details = text_utils.tag_cue_details(segs)
        for i, seg in enumerate(segs):
            if not performable(seg) or seg["speaker"] in RESERVED_SPEAKERS:
                continue
            name = seg["speaker"]
            parts = details.get(i)
            lines.setdefault(name, []).append((parts, seg.get("text", "")))
            if parts is not None:
                counter = cues.setdefault(name, Counter())
                for part in parts:
                    if part:
                        counter[part] += 1
    out: dict[str, dict] = {}
    for name, their in lines.items():
        out[name] = {
            "author_cues": dict(sorted(cues.get(name, Counter()).items(),
                                       key=lambda kv: (-kv[1], kv[0]))[:8]),
            "samples": _pick_samples(their, sample_lines, line_chars),
        }
    return out


def _pick_samples(
    lines: list[tuple[tuple[str, str, str] | None, str]], n: int, chars: int,
) -> list[str]:
    strong = [i for i, (parts, _) in enumerate(lines) if is_expressive(parts)]
    chosen = set(strong[: n // 2])
    rest = [i for i in range(len(lines)) if i not in chosen]
    want = n - len(chosen)
    if rest and want > 0:
        step = max(1, len(rest) / want)
        k = 0.0
        while round(k) < len(rest) and len(chosen) < n:
            chosen.add(rest[int(round(k))])
            k += step
    out = []
    for i in sorted(chosen):
        parts, text = lines[i]
        text = text[:chars]
        cue = text_utils.format_cue(parts) if parts else ""
        out.append(f"[{cue}] {text}" if cue else text)
    return out


def shown_profile(profile: dict) -> dict:
    return {k: profile.get(k) for k in PROFILE_SHOWN_FIELDS}


def render_profile(name: str, profile: dict | None) -> str:
    """One line of a speaker's demeanor for the delivery prompt."""
    if profile is None:
        return f"- {name} — no profile; judge from the line and the scene."
    typical = ", ".join(profile.get("typical_emotions") or [])
    line = (f"- {name} — {profile.get('expressiveness', '')}; baseline "
            f"{profile.get('baseline', '')}; energy {profile.get('energy', '')}"
            + (f"; typical: {typical}" if typical else "")
            + ". " + (profile.get("summary") or ""))
    if profile.get("tells"):
        line += f" Tells: {profile['tells']}"
    if profile.get("arc"):
        line += f" Arc: {profile['arc']}"
    return line.strip()
