"""Stage 09 performance: an emotional profile per character, a delivery per line.

The JSON told a renderer who speaks and what the voice sounds like, and
nothing about how a line is said. These tests cover the vocabulary the
renderer can switch on, the author's cues read deterministically from the
tags, the two LLM calls and their caches, and the merge into the book.
"""

from __future__ import annotations

import json
import re

from gutenberg_reader import performance as P
from gutenberg_reader import prompts, schemas, text_utils
from gutenberg_reader.config import Config
from gutenberg_reader.llm import LLMError
from gutenberg_reader.stages import s09_performance as S


def _cfg(tmp_path, **kw) -> Config:
    return Config(book_id="0", cache_dir=tmp_path, max_retries=1, **kw)


def _seg(text, speaker=None, kind="dialogue", evidence=None, notes=None, para=1):
    return {"type": kind, "text": text, "speaker": speaker, "pronunciation_hints": [],
            "notes": notes, "start": 0, "end": 1, "para": para, "evidence": evidence,
            "candidates": []}


def _chapter(num, segments):
    return {"chapter": {"number": num, "title": f"Chapter {num}"},
            "processed": {"chapter_number": num, "chapter_title": f"Chapter {num}",
                          "segments": segments},
            "validation": None, "needs_review": False}


def _book(tmp_path, chapters, characters, cast=True):
    chars = []
    for n in characters:
        c = {"name": n, "aliases": [], "pronunciation_hints": [],
             "first_appearance_chapter": 1, "who": f"{n} of the house"}
        if cast:
            c["description"] = f"{n} speaks."
            c["voice"] = {"distinctive": f"{n}'s manner"}
        chars.append(c)
    data = {
        "metadata": {"title": "Test Book", "author": "A. Writer"},
        "chapters": chapters,
        "characters": chars,
        "statistics": {"total_chapters": len(chapters)},
        "processing_config": {},
        "production": {"casting_notes": "One accent."},
    }
    path = tmp_path / "0.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


CH1 = [
    _seg("I.", kind="narration", para=0),
    _seg('"Christmas won\'t be Christmas without any presents,"', "Jo", evidence="tag"),
    _seg("grumbled Jo, lying on the rug.", kind="narration"),
    _seg('"It\'s so dreadful to be poor!"', "Meg", evidence="tag", para=2),
    _seg("sighed Meg, looking down at her old dress.", kind="narration", para=2),
    _seg('"We\'ve got father and mother,"', "Unknown", evidence="inferred", para=3),
    _seg('"Thus spake the oracle."', "Citation", notes="citation", para=4),
]
CH2 = [
    _seg('"Oh dear!"', "Meg", evidence="inferred"),
    _seg("Nobody spoke for a minute; then Jo said in an altered tone,—", kind="narration"),
    _seg('"Never mind."', "Jo", evidence="tag"),
]


def _profile(name, **kw):
    p = {"name": name, "expressiveness": "expressive", "baseline": "cheerful",
         "energy": "high", "typical_emotions": ["excited", "irritated"],
         "confidence": "high", "basis": "known_work", "summary": f"{name} is blunt.",
         "tells": "exclaims", "arc": ""}
    p.update(kw)
    return p


def _delivery(index, **kw):
    d = {"index": index, "emotion": "irritated", "intensity": "medium", "pace": "normal",
         "volume": "normal", "vocalization": "none", "direction": "half to herself"}
    d.update(kw)
    return d


class _Client:
    """Answers each call by kind from a table, records what it was asked."""

    def __init__(self, profiles=None, deliveries=None):
        self.profiles = profiles        # name -> profile answer, or None = fail
        self.deliveries = deliveries    # None = fail; dict index -> overrides
        self.calls: list[tuple[str, dict, float]] = []
        self.caps: list[int | None] = []   # max_tokens per call, in order

    def chat_json(self, model, messages, schema=None, temperature=None, **kw):
        self.caps.append(kw.get("max_tokens"))
        system = messages[0]["content"]
        # The delivery prompt mentions the speakers' emotional profiles, so
        # its own marker is checked first.
        if "[DELIVERY]" not in system and "emotional profile" in system:
            self.calls.append(("profiles", schema, temperature))
            if self.profiles is None:
                raise LLMError("no answer configured")
            names = schema["properties"]["profiles"]["items"]["properties"]["name"]["enum"]
            return {"profiles": [self.profiles.get(n) or _profile(n) for n in names]}
        if "[DELIVERY]" in system:
            self.calls.append(("deliveries", schema, temperature))
            if self.deliveries is None:
                raise LLMError("no answer configured")
            item = schema["properties"]["deliveries"]["items"]["properties"]["index"]
            lo, hi, n = item["minimum"], item["maximum"], schema["properties"]["deliveries"]["maxItems"]
            flagged = [int(m.group(1)) for m in
                       (re.match(r"(\d+)\. .*\[DELIVERY\]", line)
                        for line in messages[1]["content"].splitlines()) if m]
            assert flagged and min(flagged) == lo and max(flagged) == hi and len(flagged) == n
            return {"deliveries": [_delivery(i, **self.deliveries.get(i, {})) for i in flagged]}
        raise AssertionError("unexpected call")


def _run(tmp_path, client, path=None, **kw):
    cfg = _cfg(tmp_path, **kw)
    path = path or tmp_path / "0.json"
    S.run(cfg, client, path)
    return json.loads(path.read_text())


# ── The author's cues ────────────────────────────────────────────────────────

def test_cues_are_the_tag_verb_with_its_adverb_or_manner_phrase():
    assert text_utils.tag_cue_parts("sighed Meg, looking down at her old dress.") == ("sighed", "", "")
    assert text_utils.tag_cue_parts("cried his wife, impatiently.") == ("cried", "impatiently", "")
    assert text_utils.tag_cue_parts("said Beth contentedly, from her corner.") == ("said", "contentedly", "")
    assert text_utils.tag_cue_parts("coolly observed Mr. Bennet.") == ("observed", "coolly", "")
    assert text_utils.tag_cue_parts("I answered frankly.") == ("answered", "frankly", "")
    assert text_utils.tag_cue_parts("said Polly, with a little sigh,") == ("said", "", "with a little sigh")
    assert text_utils.tag_cue_parts(
        "Nobody spoke for a minute; then Meg said in an altered tone,—",
        introducing=True) == ("said", "", "in an altered tone")
    # The action after the tag is not the manner of the speech.
    assert text_utils.tag_cue_parts("he said as he turned hungrily on the simple fare,") == ("said", "", "")
    assert text_utils.tag_cue_parts(
        "cried Jo, examining the heels of her shoes in a gentlemanly manner.") == ("cried", "", "")
    assert text_utils.tag_cue_parts("began Meg, in the complaining tone again,") == ("began", "", "in the complaining tone")
    assert text_utils.tag_cue_parts("She looked at the fire.") is None


def test_cues_attach_to_the_lines_the_text_attributes():
    assert text_utils.tag_cues(CH1) == {1: "grumbled", 3: "sighed"}
    # "Nobody spoke for a minute" leads with a speech verb after a quote and
    # is a tag for nobody; the line before it was inferred, so no cue.
    assert text_utils.tag_cues(CH2) == {2: "said in an altered tone"}


def test_expressive_cues_are_what_profiles_count_as_evidence():
    assert P.is_expressive(("sighed", "", ""))
    assert P.is_expressive(("said", "impatiently", ""))
    assert P.is_expressive(("said", "", "with a little sigh"))
    assert not P.is_expressive(("said", "", ""))
    assert not P.is_expressive(None)


def test_character_evidence_counts_cues_and_samples_the_strongest_lines_first():
    data = {"chapters": [_chapter(1, CH1), _chapter(2, CH2)]}
    ev = P.character_evidence(data, sample_lines=12, line_chars=160)
    assert ev["Jo"]["author_cues"] == {"grumbled": 1, "in an altered tone": 1, "said": 1}
    assert ev["Jo"]["samples"] == [
        '[grumbled] "Christmas won\'t be Christmas without any presents,"',
        '[said in an altered tone] "Never mind."']
    assert ev["Meg"]["samples"] == ['[sighed] "It\'s so dreadful to be poor!"', '"Oh dear!"']
    assert "Unknown" not in ev and "Citation" not in ev


def test_samples_spread_over_the_book_when_few_lines_carry_a_cue():
    lines = [(None, f"line {i}") for i in range(40)]
    lines[7] = (("cried", "", ""), "line 7")
    picks = P._pick_samples(lines, 6, 160)
    assert len(picks) == 6 and "[cried] line 7" in picks
    assert picks[0] == "line 0" and picks[-1].startswith("line 3")


# ── The merge ────────────────────────────────────────────────────────────────

def test_spoken_lines_get_a_delivery_and_speakers_a_profile(tmp_path):
    _book(tmp_path, [_chapter(1, CH1), _chapter(2, CH2)], ["Jo", "Meg", "Amy"])
    book = _run(tmp_path, _Client(profiles={}, deliveries={1: {"vocalization": "sigh"}}))
    segs = book["chapters"][0]["processed"]["segments"]
    assert segs[0]["delivery"] is None and segs[2]["delivery"] is None      # narration
    assert segs[6]["delivery"] is None                                        # citation
    assert segs[1]["delivery"] == {"emotion": "irritated", "intensity": "medium",
                                   "pace": "normal", "volume": "normal",
                                   "vocalization": "sigh", "direction": "half to herself",
                                   "cue": "grumbled"}
    assert segs[3]["delivery"]["cue"] == "sighed"
    assert segs[5]["delivery"]["cue"] is None                                 # Unknown, no tag
    by_name = {c["name"]: c for c in book["characters"]}
    assert by_name["Jo"]["emotional_profile"]["expressiveness"] == "expressive"
    assert by_name["Jo"]["emotional_profile"]["author_cues"] == {
        "grumbled": 1, "in an altered tone": 1, "said": 1}
    assert "name" not in by_name["Jo"]["emotional_profile"]
    assert "emotional_profile" not in by_name["Amy"]                          # never speaks
    assert book["statistics"]["performance"] == {
        "profiled_characters": 2, "delivery_lines": 5, "missing_lines": 0,
        "coverage": 1.0, "failed_windows": []}


def test_the_profile_prompt_shows_the_authors_directions_and_the_casting(tmp_path):
    _book(tmp_path, [_chapter(1, CH1), _chapter(2, CH2)], ["Jo", "Meg"])

    class _Peek(_Client):
        def chat_json(self, model, messages, schema=None, **kw):
            if "[DELIVERY]" not in messages[0]["content"]:
                self.user = messages[1]["content"]
            return super().chat_json(model, messages, schema=schema, **kw)

    client = _Peek(profiles={}, deliveries={})
    _run(tmp_path, client)
    assert "Jo — 2 dialogue segments; who: Jo of the house" in client.user
    assert "cast: Jo speaks. | Jo's manner" in client.user
    assert "author's directions: grumbled ×1, in an altered tone ×1, said ×1" in client.user
    assert "Production notes: One accent." in client.user


def test_the_delivery_prompt_shows_only_the_speakers_in_the_window(tmp_path):
    _book(tmp_path, [_chapter(1, CH1)], ["Jo", "Meg", "Amy"])

    class _Peek(_Client):
        users: list[str] = []

        def chat_json(self, model, messages, schema=None, **kw):
            if "[DELIVERY]" in messages[0]["content"]:
                self.users.append(messages[1]["content"])
            return super().chat_json(model, messages, schema=schema, **kw)

    _run(tmp_path, _Peek(profiles={"Jo": _profile("Jo", summary="Jo is blunt.")}, deliveries={}))
    user = _Peek.users[0]
    assert "- Jo — expressive; baseline cheerful; energy high; typical: excited, irritated. Jo is blunt." in user
    assert "- Unknown — no profile" in user
    assert "Amy" not in user
    assert "[DELIVERY] [DIALOGUE] speaker=Jo |" in user


# ── Losses are recorded, and a resume fills them ─────────────────────────────

def test_lost_calls_still_ship_the_book_and_are_counted(tmp_path):
    _book(tmp_path, [_chapter(1, CH1)], ["Jo", "Meg"])
    book = _run(tmp_path, _Client(profiles=None, deliveries=None))
    assert all("emotional_profile" not in c for c in book["characters"])
    assert all(s["delivery"] is None for s in book["chapters"][0]["processed"]["segments"])
    assert book["statistics"]["performance"] == {
        "profiled_characters": 0, "delivery_lines": 0, "missing_lines": 3,
        "coverage": 0.0, "failed_windows": [[1, 1, 5]]}
    cached = json.loads((tmp_path / "0" / "09-performance" / "profiles.json").read_text())
    assert cached["failed_batches"] == [["Jo", "Meg"]]


def test_a_resume_asks_again_only_about_what_is_missing(tmp_path):
    _book(tmp_path, [_chapter(1, CH1), _chapter(2, CH2)], ["Jo", "Meg"])
    _run(tmp_path, _Client(profiles={}, deliveries=None))
    client = _Client(profiles={}, deliveries={})
    book = _run(tmp_path, client)
    kinds = [k for k, _, _ in client.calls]
    assert kinds == ["deliveries", "deliveries"]       # profiles cached; both chapters re-asked
    assert book["statistics"]["performance"]["coverage"] == 1.0
    assert book["statistics"]["performance"]["failed_windows"] == []
    # And now nothing is asked at all.
    client = _Client(profiles={}, deliveries={})
    _run(tmp_path, client)
    assert client.calls == []


def test_a_changed_chapter_is_the_only_one_re_asked(tmp_path):
    path = _book(tmp_path, [_chapter(1, CH1), _chapter(2, CH2)], ["Jo", "Meg"])
    _run(tmp_path, _Client(profiles={}, deliveries={}))
    data = json.loads(path.read_text())
    data["chapters"][1]["processed"]["segments"][0]["text"] = '"Oh dear, oh dear!"'
    path.write_text(json.dumps(data))
    client = _Client(profiles={}, deliveries={})
    _run(tmp_path, client)
    assert [k for k, _, _ in client.calls] == ["deliveries"]


def test_a_changed_profile_re_asks_only_the_chapters_that_speaker_is_in(tmp_path):
    ch2_meg_only = [_seg('"Oh dear!"', "Meg", evidence="inferred")]
    _book(tmp_path, [_chapter(1, CH1), _chapter(2, ch2_meg_only)], ["Jo", "Meg"])
    _run(tmp_path, _Client(profiles={}, deliveries={}))
    client = _Client(profiles={"Jo": _profile("Jo", summary="Jo, revised.")}, deliveries={})
    _run(tmp_path, client, force_stage=None)
    # Profiles are cached by fingerprint, so a changed answer needs a changed
    # input: a recast of Jo invalidates the profiles...
    assert client.calls == []
    path = tmp_path / "0.json"
    data = json.loads(path.read_text())
    data["characters"][0]["voice"]["distinctive"] = "gruffer"
    path.write_text(json.dumps(data))
    client = _Client(profiles={"Jo": _profile("Jo", summary="Jo, revised.")}, deliveries={})
    _run(tmp_path, client)
    # ...and only chapter 1, where Jo speaks, is delivered again.
    assert [k for k, _, _ in client.calls] == ["profiles", "deliveries"]


def test_force_stage_nine_re_asks_everything_and_eight_leaves_casting_alone(tmp_path):
    _book(tmp_path, [_chapter(1, CH1)], ["Jo", "Meg"])
    _run(tmp_path, _Client(profiles={}, deliveries={}))
    client = _Client(profiles={}, deliveries={})
    _run(tmp_path, client, force_stage=9)
    assert [k for k, _, _ in client.calls] == ["profiles", "deliveries"]
    client = _Client(profiles={}, deliveries={})
    _run(tmp_path, client, force_stage=10)
    assert client.calls == []


# ── Chunking and robustness ──────────────────────────────────────────────────

def test_a_long_window_is_delivered_in_bounded_chunks(tmp_path):
    segs = [_seg(f'"Line {i}."', "Jo" if i % 2 else "Meg", evidence="inferred") for i in range(60)]
    _book(tmp_path, [_chapter(1, segs)], ["Jo", "Meg"])
    client = _Client(profiles={}, deliveries={})
    book = _run(tmp_path, client)
    chunks = [s for k, s, _ in client.calls if k == "deliveries"]
    assert len(chunks) == 3
    bounds = [(c["properties"]["deliveries"]["items"]["properties"]["index"]["minimum"],
               c["properties"]["deliveries"]["items"]["properties"]["index"]["maximum"],
               c["properties"]["deliveries"]["maxItems"]) for c in chunks]
    assert bounds == [(0, 23, 24), (24, 47, 24), (48, 59, 12)]
    assert book["statistics"]["performance"]["coverage"] == 1.0


def test_answers_outside_the_chunk_or_off_vocabulary_are_dropped(tmp_path):
    _book(tmp_path, [_chapter(1, CH1)], ["Jo", "Meg"])

    class _Sloppy(_Client):
        def chat_json(self, model, messages, schema=None, **kw):
            out = super().chat_json(model, messages, schema=schema, **kw)
            if "deliveries" in out:
                out["deliveries"][0]["emotion"] = "ecstatic"            # not in the vocabulary
                out["deliveries"].append(_delivery(99))                   # not a line
                out["deliveries"].append(_delivery(3, emotion="sad"))     # duplicate
            return out

    book = _run(tmp_path, _Sloppy(profiles={}, deliveries={}))
    segs = book["chapters"][0]["processed"]["segments"]
    assert segs[1]["delivery"] is None
    assert segs[3]["delivery"]["emotion"] == "irritated"
    assert book["statistics"]["performance"]["missing_lines"] == 1
    assert book["statistics"]["performance"]["failed_windows"] == []


def test_performance_decodes_greedily(tmp_path):
    _book(tmp_path, [_chapter(1, CH1)], ["Jo", "Meg"])
    client = _Client(profiles={}, deliveries={})
    _run(tmp_path, client)
    assert S.PERFORMANCE_TEMPERATURE == 0.0
    assert {t for _, _, t in client.calls} == {0.0}


def test_delivery_calls_are_capped_so_a_stall_is_short(tmp_path):
    """Chapter 1 of Little Women stalled greedily on a line whose vocalization
    was "sigh" — the model wanted to close the object without a direction —
    and ran to the default cap. A delivery answers in ~1,500 tokens; the cap
    makes the stall cost seconds. Profiles keep the default."""
    _book(tmp_path, [_chapter(1, CH1)], ["Jo", "Meg", "Amy"])
    client = _Client(profiles={}, deliveries={})
    _run(tmp_path, client)
    kinds = [k for k, _, _ in client.calls]
    caps = dict(zip(kinds, client.caps))
    assert S.DELIVERY_MAX_TOKENS < 16384
    assert caps["deliveries"] == S.DELIVERY_MAX_TOKENS
    assert caps["profiles"] is None


# ── Schemas and prompts agree ────────────────────────────────────────────────

def _required(schema):
    out = set(schema.get("required", []))
    for sub in schema.get("properties", {}).values():
        out |= _required(sub)
        out |= _required(sub.get("items", {}))
    return out


def _enum_values(schema):
    out = set()
    if "enum" in schema:
        out |= set(schema["enum"])
    for sub in schema.get("properties", {}).values():
        out |= _enum_values(sub)
        out |= _enum_values(sub.get("items", {}))
    if "items" in schema:
        out |= _enum_values(schema["items"])
    return out


def test_the_performance_prompts_state_every_field_and_every_vocabulary_word():
    profiles = prompts.performance_profiles_system()
    for field in _required(schemas.profiles_schema(["A"])):
        assert f'"{field}"' in profiles, field
    for value in _enum_values(schemas.profiles_schema(["A"])) - {"A"}:
        assert f'"{value}"' in profiles or f"  {value} — " in profiles, value
    delivery = prompts.performance_delivery_system()
    for field in _required(schemas.deliveries_schema(0, 1, 2)):
        assert f'"{field}"' in delivery, field
    for value in _enum_values(schemas.deliveries_schema(0, 1, 2)):
        assert f'"{value}"' in delivery or f"  {value} — " in delivery, value


def test_the_schemas_are_bounded():
    prof = schemas.profiles_schema(["Jo", "Meg"])["properties"]["profiles"]
    assert (prof["minItems"], prof["maxItems"]) == (2, 2)
    assert prof["items"]["properties"]["name"]["enum"] == ["Jo", "Meg"]
    assert list(prof["items"]["properties"])[-3:] == ["summary", "tells", "arc"]
    deliv = schemas.deliveries_schema(5, 9, 3)["properties"]["deliveries"]
    assert (deliv["minItems"], deliv["maxItems"]) == (3, 3)
    assert list(deliv["items"]["properties"])[-1] == "direction"


def test_the_stage_is_configured_and_on_by_default():
    cfg = Config(book_id="0")
    assert cfg.performance is True
    assert cfg.stage_dirs[9].name == "09-performance"
