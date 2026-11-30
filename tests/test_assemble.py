"""Assembly over the ledger's cast (PG 37106: 1,175 Unknowns from a heuristic).

The first live run of the ledger shipped a third of Little Women's dialogue
as Unknown. Stage 05 had left 56 lines Unknown; assembly ran the roster-era
string heuristics over the ledger's people, listed Jo under "Miss Josephine
March" and the Laurences under "Old Mr. Laurence", and every line labelled
with the names the ledger had chosen matched nobody.
"""

from __future__ import annotations

import json
import time

from gutenberg_reader import ledger as L
from gutenberg_reader.config import Config
from gutenberg_reader.models import BookMetadata, ChapterInfo, ProcessedChapter, Segment
from gutenberg_reader.stages import s07_assemble


def _chapter():
    segs = [
        Segment(type="narration", text="I.", speaker=None),
        Segment(type="dialogue", text='"Christmas won\'t be Christmas without any presents,"',
                speaker="Unknown", evidence="inferred"),
        Segment(type="narration", text="grumbled somebody, lying on the rug.", speaker=None),
        Segment(type="dialogue", text='"It\'s so dreadful to be poor!"',
                speaker="Jo", evidence="inferred"),            # labelled before the rename
        Segment(type="narration", text="sighed Meg.", speaker=None),
        Segment(type="dialogue", text='"We\'ve got father and mother,"',
                speaker="Margaret March", evidence="tag"),
    ]
    return ProcessedChapter(chapter_number=1, chapter_title="I.", segments=segs, word_count=30)


def _ledger():
    led = L.Ledger()
    led.add_person("Jo", ["Miss Josephine March"], "the second sister.", 1)
    led.add_person("Margaret March", ["Meg"], "the eldest sister.", 1)
    led.rename("Jo", "Josephine March")
    return led


def _assemble(tmp_path, ledger):
    config = Config(book_id="0", cache_dir=tmp_path)
    out = s07_assemble.run(
        config, BookMetadata(title="Little Women"),
        [ChapterInfo(number=1, title="I.", start_line=0, end_line=10)],
        {1: (_chapter(), None)}, ledger.roster(), time.time(),
        client=None, ledger=ledger,
    )
    return json.loads(out.read_text())


def test_the_ledgers_names_are_the_cast_and_labels_follow_its_renames(tmp_path):
    book = _assemble(tmp_path, _ledger())
    assert {c["name"] for c in book["characters"]} == {"Josephine March", "Margaret March"}
    segs = book["chapters"][0]["processed"]["segments"]
    assert segs[3]["speaker"] == "Josephine March"
    assert segs[5]["speaker"] == "Margaret March"
    assert all(s["speaker"] != "Unknown" for s in segs[3:])


def test_an_unknown_line_carries_the_scenes_speakers(tmp_path):
    book = _assemble(tmp_path, _ledger())
    segs = book["chapters"][0]["processed"]["segments"]
    assert segs[1]["speaker"] == "Unknown"
    assert segs[1]["candidates"] == ["Josephine March", "Margaret March"]
    assert segs[3]["candidates"] == [] and segs[0]["candidates"] == []
