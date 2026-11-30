"""Data structures for the gutenberg-reader pipeline."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Segment:
    type: str  # "narration" | "dialogue"
    text: str
    speaker: str | None
    pronunciation_hints: list[str] = field(default_factory=list)
    notes: str | None = None
    # Offsets into the chapter's reading_text. text is always that slice, cut by
    # code — the renderer consumes text, but nothing assembles it, which is what
    # makes coverage an exact property instead of a diff.
    start: int = -1
    end: int = -1
    # Which paragraph of the chapter this came from. Typographic evidence for
    # attribution — narration and a quote sharing a paragraph usually share a
    # subject — and it has to survive the round trip through the cache, or the
    # critic reviews a chapter with every paragraph break erased.
    para: int | None = None
    # How the speaker label was arrived at, so a later pass knows what it may
    # overrule: "tag" (the author named the speaker, "said Mr. Bennet"),
    # "tag-resolved" (a nameless tag, "said her mother", resolved to a name),
    # "inferred" (the free attribution passes), "critic" (a critic correction).
    # A tag is the text's own statement of who spoke; nothing outranks it.
    evidence: str | None = None
    # When the speaker is "Unknown": who else speaks in the surrounding
    # scene, nearest first. A renderer that must pick a voice picks one of
    # these — an unattributed line in a room of four sisters is one of the
    # sisters, not a man — and a listener can see how wide the doubt is.
    # Empty for every attributed line.
    candidates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "text": self.text,
            "speaker": self.speaker,
            "pronunciation_hints": self.pronunciation_hints,
            "notes": self.notes,
            "start": self.start,
            "end": self.end,
            "para": self.para,
            "evidence": self.evidence,
            "candidates": self.candidates,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        return cls(
            type=d["type"],
            text=d["text"],
            speaker=d.get("speaker"),
            pronunciation_hints=d.get("pronunciation_hints", []),
            notes=d.get("notes"),
            start=d.get("start", -1),
            end=d.get("end", -1),
            para=d.get("para"),
            evidence=d.get("evidence"),
            candidates=d.get("candidates", []),
        )


@dataclass
class ChapterInfo:
    number: int
    title: str
    start_line: int
    end_line: int
    word_count: int = 0
    start_marker: str = ""
    kind: str = "body"  # "front" | "body" | "back"

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "title": self.title,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "word_count": self.word_count,
            "start_marker": self.start_marker,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChapterInfo":
        return cls(
            number=d["number"],
            title=d["title"],
            start_line=d["start_line"],
            end_line=d["end_line"],
            word_count=d.get("word_count", 0),
            start_marker=d.get("start_marker", ""),
            kind=d.get("kind", "body"),
        )


@dataclass
class CharacterInfo:
    name: str
    aliases: list[str] = field(default_factory=list)
    pronunciation_hints: list[str] = field(default_factory=list)
    first_appearance_chapter: int = 1
    # Who they are, in a sentence or two, accumulated as the book is read
    # (see ledger.py): relations, what others call them, a marriage. This is
    # what tells "Mrs. Brooke" from a stranger and the grandfather from the
    # grandson, so it rides into every attribution prompt.
    who: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "aliases": self.aliases,
            "pronunciation_hints": self.pronunciation_hints,
            "first_appearance_chapter": self.first_appearance_chapter,
            "who": self.who,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CharacterInfo":
        return cls(
            name=d["name"],
            aliases=d.get("aliases", []),
            pronunciation_hints=d.get("pronunciation_hints", []),
            first_appearance_chapter=d.get("first_appearance_chapter", 1),
            who=d.get("who", ""),
        )


@dataclass
class ProcessedChapter:
    chapter_number: int
    chapter_title: str
    segments: list[Segment]
    discovered_characters: list[CharacterInfo] = field(default_factory=list)
    word_count: int = 0
    is_segment: bool = False
    segment_index: int | None = None
    total_segments: int | None = None

    def to_dict(self) -> dict:
        return {
            "chapter_number": self.chapter_number,
            "chapter_title": self.chapter_title,
            "segments": [s.to_dict() for s in self.segments],
            "discovered_characters": [c.to_dict() for c in self.discovered_characters],
            "word_count": self.word_count,
            "is_segment": self.is_segment,
            "segment_index": self.segment_index,
            "total_segments": self.total_segments,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ProcessedChapter":
        return cls(
            chapter_number=d["chapter_number"],
            chapter_title=d["chapter_title"],
            segments=[Segment.from_dict(s) for s in d.get("segments", [])],
            discovered_characters=[CharacterInfo.from_dict(c) for c in d.get("discovered_characters", [])],
            word_count=d.get("word_count", 0),
            is_segment=d.get("is_segment", False),
            segment_index=d.get("segment_index"),
            total_segments=d.get("total_segments"),
        )


@dataclass
class CriticReport:
    chapter_number: int
    missing_text: list[str] = field(default_factory=list)
    attribution_issues: list[str] = field(default_factory=list)
    name_inconsistencies: list[str] = field(default_factory=list)
    overall_quality: float = 1.0
    needs_reprocessing: bool = False
    fixed_segments: list[Segment] | None = None
    # Windows whose review failed every retry. Recorded because a quality score
    # computed only from the windows that answered is a score for work nobody
    # looked at — invisible while the critic was opt-in, systematic once it is
    # the default.
    unreviewed_windows: list[list[int]] = field(default_factory=list)
    # The chapter has had its one re-attribution pass. A report below the
    # threshold used to trigger that pass on every resume — a --force-stage 7
    # run re-attributed chapters 34 and 41 of PG 37106 again — because
    # nothing recorded that it had already been done.
    second_pass: bool = False

    def to_dict(self) -> dict:
        return {
            "chapter_number": self.chapter_number,
            "missing_text": self.missing_text,
            "attribution_issues": self.attribution_issues,
            "name_inconsistencies": self.name_inconsistencies,
            "overall_quality": self.overall_quality,
            "needs_reprocessing": self.needs_reprocessing,
            "unreviewed_windows": self.unreviewed_windows,
            "second_pass": self.second_pass,
            "fixed_segments": [s.to_dict() for s in self.fixed_segments] if self.fixed_segments else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CriticReport":
        return cls(
            chapter_number=d["chapter_number"],
            missing_text=d.get("missing_text", []),
            attribution_issues=d.get("attribution_issues", []),
            name_inconsistencies=d.get("name_inconsistencies", []),
            overall_quality=d.get("overall_quality", 1.0),
            needs_reprocessing=d.get("needs_reprocessing", False),
            unreviewed_windows=d.get("unreviewed_windows", []),
            second_pass=d.get("second_pass", False),
            fixed_segments=[Segment.from_dict(s) for s in d["fixed_segments"]] if d.get("fixed_segments") else None,
        )


@dataclass
class BookMetadata:
    title: str = ""
    author: str = ""
    language: str = "en"
    gutenberg_id: str = ""
    release_date: str = ""
    credits: str = ""

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "author": self.author,
            "language": self.language,
            "gutenberg_id": self.gutenberg_id,
            "release_date": self.release_date,
            "credits": self.credits,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BookMetadata":
        return cls(
            title=d.get("title", ""),
            author=d.get("author", ""),
            language=d.get("language", "en"),
            gutenberg_id=d.get("gutenberg_id", ""),
            release_date=d.get("release_date", ""),
            credits=d.get("credits", ""),
        )


# Bumped whenever the shape or meaning of discovery.json changes, so
# cached files from an older detector are recomputed instead of trusted.
SCHEMA_VERSION = 2


@dataclass
class DiscoveryResult:
    metadata: BookMetadata
    chapters: list[ChapterInfo]
    body_start_line: int = 0
    body_end_line: int = 0
    # Which detector produced this, so a discovery.json written by an older one
    # is recomputed rather than silently feeding every later stage its verdict.
    # PG 1727 and 2641 both have cached files that disagree with the detector
    # that is supposed to have written them.
    detector: str = "regex-v1"
    schema_version: int = SCHEMA_VERSION
    # What the structure pass concluded about the book as a whole. work_type
    # travels downstream: a history should not be expected to have a cast.
    work_type: str = ""
    has_chapter_structure: bool = True
    # Quote convention is a property of the edition, not of a chapter. Detected
    # per chapter, a chapter whose only quotes are apostrophes flips style, and
    # one containing a single long speech has too few opening quotes to call it.
    quote_open: str = ""
    quote_close: str = ""
    # How the book is told, and the name to file its narrator under. A
    # first-person narrator is a character like any other and needs a roster
    # entry, or their own speech has no label the enum can carry.
    narration_person: str = ""
    narrator_name: str = ""

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "detector": self.detector,
            "metadata": self.metadata.to_dict(),
            "work_type": self.work_type,
            "has_chapter_structure": self.has_chapter_structure,
            "quote_open": self.quote_open,
            "quote_close": self.quote_close,
            "narration_person": self.narration_person,
            "narrator_name": self.narrator_name,
            "chapters": [c.to_dict() for c in self.chapters],
            "body_start_line": self.body_start_line,
            "body_end_line": self.body_end_line,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DiscoveryResult":
        return cls(
            metadata=BookMetadata.from_dict(d["metadata"]),
            chapters=[ChapterInfo.from_dict(c) for c in d["chapters"]],
            body_start_line=d.get("body_start_line", 0),
            body_end_line=d.get("body_end_line", 0),
            detector=d.get("detector", "regex-v1"),
            schema_version=d.get("schema_version", 1),
            work_type=d.get("work_type", ""),
            has_chapter_structure=d.get("has_chapter_structure", True),
            quote_open=d.get("quote_open", ""),
            quote_close=d.get("quote_close", ""),
            narration_person=d.get("narration_person", ""),
            narrator_name=d.get("narrator_name", ""),
        )
