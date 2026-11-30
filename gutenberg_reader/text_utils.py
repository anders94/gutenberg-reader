"""Text processing utilities: boilerplate stripping, chunking, integrity check."""

from __future__ import annotations
import difflib
import re
from typing import Generator


# ── Gutenberg boilerplate markers ────────────────────────────────────────────

START_MARKER_RE = re.compile(
    r"\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE
)
END_MARKER_RE = re.compile(
    r"\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE
)

ILLUSTRATION_RE = re.compile(r"\[Illustration[^\[\]]*\]", re.IGNORECASE)


# Project Gutenberg typography that a voice has to read out loud. All of it is
# markup for a printed page, and a TTS engine either stumbles over it or
# performs it: P&P alone carries 467 italic underscores.
#
# Applied in normalize_chapter, before offsets are taken, because the offsets
# index reading_text and the downstream pacing engine depends on them lining up
# (see UPSTREAM-SUGGESTIONS #6). Normalising anywhere later would shift every
# offset out from under the renderer.
_ITALIC_RE = re.compile(r"(?<!\w)_([^_\n]{1,200})_(?!\w)")
_BOLD_RE = re.compile(r"(?<!\w)=([^=\n]{1,200})=(?!\w)")
# A redacted proper noun: "the ----shire militia", "Colonel F----d". The run is
# attached to the word it hides, so a LOWERCASE letter follows it — which is
# what separates it from an em-dash opening a sentence ("--As he was
# returning") or a run of leader dashes before a line of verse.
_REDACTION_RE = re.compile(r"(?<=\s)-{2,8}(?=[a-z])")
# Eight or more is a printer's rule or a verse indent, not punctuation.
_TYPOGRAPHIC_RULE_RE = re.compile(r"-{8,}")
# Everything else is Gutenberg's ASCII em-dash: "said,--" and "acquainted----".
_ASCII_EM_DASH_RE = re.compile(r"-{2,7}")
# What a redacted name is read as. The alternative is leaving a dash run for the
# engine to guess at, which is the complaint this answers; "blankshire" is the
# established way of saying "----shire" aloud.
REDACTION_WORD = "blank"


def normalize_typography(text: str) -> str:
    """Turn page markup into words a voice can read. Idempotent."""
    text = _ITALIC_RE.sub(r"\1", text)
    text = _BOLD_RE.sub(r"\1", text)
    text = _REDACTION_RE.sub(REDACTION_WORD, text)
    text = _TYPOGRAPHIC_RULE_RE.sub("", text)
    text = _ASCII_EM_DASH_RE.sub("\u2014", text)
    return text


# An illustration's file name on a line of its own, left behind when the
# HTML edition was flattened: PG 1184 prints "0023m" ... "40010m" 92 times.
# Not a caption, not a word — read aloud it is "forty thousand ten m".
IMAGE_MARKER_LINE_RE = re.compile(r"^[ \t]*\d{3,6}[a-z][ \t]*$", re.MULTILINE)


def strip_illustration_blocks(text: str) -> str:
    """Remove [Illustration: ...] blocks (nested brackets handled) and
    illustration file-name lines."""
    text = IMAGE_MARKER_LINE_RE.sub("", text)
    result = []
    depth = 0
    i = 0
    while i < len(text):
        if text[i] == "[":
            # Check if this is an illustration block
            snippet = text[i:i + 15].lower()
            if snippet.startswith("[illustration"):
                depth = 1
                i += 1
                while i < len(text) and depth > 0:
                    if text[i] == "[":
                        depth += 1
                    elif text[i] == "]":
                        depth -= 1
                    i += 1
                continue
        result.append(text[i])
        i += 1
    return "".join(result)


def find_body_bounds(lines: list[str]) -> tuple[int, int]:
    """Return (start_line_idx, end_line_idx) for the body after boilerplate removal.

    Indices are 0-based into the lines list.
    The start is the line after the START marker, end is the line before END marker.
    """
    start_idx = 0
    end_idx = len(lines)

    for i, line in enumerate(lines):
        if START_MARKER_RE.search(line):
            start_idx = i + 1
            break

    for i in range(len(lines) - 1, -1, -1):
        if END_MARKER_RE.search(lines[i]):
            end_idx = i
            break

    return start_idx, end_idx


def extract_preamble_metadata(preamble: str) -> dict[str, str]:
    """Extract metadata fields from the Gutenberg preamble."""
    meta: dict[str, str] = {}

    # Single-line patterns (capture only to end of line)
    single_line_patterns = {
        "title": r"^Title:\s*(.+)$",
        "author": r"^Author:\s*(.+)$",
        "language": r"^Language:\s*(.+)$",
    }
    for key, pattern in single_line_patterns.items():
        m = re.search(pattern, preamble, re.IGNORECASE | re.MULTILINE)
        if m:
            meta[key] = m.group(1).strip()

    # Release date: capture up to first bracket or end of line
    m = re.search(r"^Release [Dd]ate:\s*(.+?)(?:\s*\[|$)", preamble, re.MULTILINE)
    if m:
        meta["release_date"] = m.group(1).strip()

    # Credits: multi-line, from "Produced by" to next blank line
    m = re.search(r"(?:Produced by|Credits?:)\s*(.+?)(?:\n\n|\Z)", preamble, re.IGNORECASE | re.DOTALL)
    if m:
        meta["credits"] = m.group(1).strip().replace("\n", " ")

    return meta


# ── Chapter detection ─────────────────────────────────────────────────────────

# Many books carry the title on the heading line itself ("Chapter 1. Marseilles—The
# Arrival"), so the numeral may be followed by an optional same-line title. Two
# guards keep prose from being mistaken for a heading: the title must begin like a
# title (capital, digit, or opening quote), and after a roman numeral it must be
# introduced by punctuation — otherwise "Chapter I am late" would qualify.
_TITLE_BODY = r"[A-Z0-9“‘\"'(\[].*"
_TITLE_AFTER_PUNCT = rf"(?:\s*[.:—–-]\s*(?:{_TITLE_BODY})?)?"
_TITLE_AFTER_SPACE = rf"(?:\s*[.:—–-]?\s*(?:{_TITLE_BODY})?)?"

# Some books number their divisions with a bare roman numeral and no keyword
# at all ("I. A SCANDAL IN BOHEMIA"). That shape is far weaker evidence than a
# CHAPTER/PART/BOOK line — 'M.' is a roman numeral, so it matches French
# "M. Morrel, and this day and a half was lost..." — so two extra guards apply:
# the title is REQUIRED (bare "I." is a section marker inside a story, not a
# story heading) and must be ALL CAPS, which is what makes such a line read as
# a heading typographically. Without them, PG 1184 gains 8 phantom chapters
# and PG 2701 four.
_ALL_CAPS_TITLE = r"[A-Z][A-Z0-9\s—–\-’'\".,:;!?()]*[A-Z0-9.!?)\"’]"

# A few divisions are named rather than numbered. They are part of the story —
# Moby Dick's Epilogue ("AND I ONLY AM ESCAPED ALONE TO TELL THEE") is where
# Ishmael explains how a drowned crew has a narrator, and a listener expects it
# as its own track — so they are body chapters, not front or back apparatus.
# Deliberately just these two: "Conclusion" and "Afterword" are ordinary enough
# words that matching them costs more than it gains.
_NAMED_DIVISIONS = r"EPILOGUE|PROLOGUE"

CHAPTER_PATTERNS = [
    re.compile(rf"^(CHAPTER\s+[IVXLCDM]+{_TITLE_AFTER_PUNCT})\s*$"),
    re.compile(rf"^(CHAPTER\s+\d+{_TITLE_AFTER_SPACE})\s*$"),
    re.compile(rf"^(Chapter\s+\d+{_TITLE_AFTER_SPACE})\s*$"),
    re.compile(rf"^(Chapter\s+[IVXLCDM]+{_TITLE_AFTER_PUNCT})\s*$"),
    re.compile(rf"^(PART\s+[IVXLCDM]+{_TITLE_AFTER_PUNCT})\s*$"),
    re.compile(rf"^(BOOK\s+[IVXLCDM]+{_TITLE_AFTER_PUNCT})\s*$"),
    re.compile(rf"^([IVXLCDM]+\.\s+{_ALL_CAPS_TITLE})\s*$"),
    re.compile(rf"^((?:{_NAMED_DIVISIONS}){_TITLE_AFTER_PUNCT})\s*$", re.IGNORECASE),
]

# A contents entry for the bare-numeral form above: indented, numeral, then a
# title in any case ("   I.     A Scandal in Bohemia"). The heading pattern
# deliberately will not match these — they are title case — so the front-matter
# walk needs its own way to see them, or a 12-entry contents block reads as
# narrative and becomes a synthetic chapter one.
TOC_NUMERAL_ENTRY_RE = re.compile(r"^\s+[IVXLCDM]+\.\s+\S")

# Editions carry their own apparatus around the story: prefaces and dedications
# before it, footnotes and indexes after. Both read as prose to the chapter
# detector, so they are recognized by their headings instead. Anchored to the
# whole line: a heading is a line that says only this.
FRONT_MATTER_RE = re.compile(
    r"^\s*(PREFACE|INTRODUCTION|DEDICATION|FOREWORD|ETYMOLOGY|EXTRACTS|"
    r"TRANSLATOR.?S?\s+NOTE|CONTENTS?|LIST OF ILLUSTRATIONS|ILLUSTRATIONS)"
    r"\b[\w\s’']*[:.]?\s*$",
    re.IGNORECASE,
)
# A transcriber's note usually carries a qualifier ("Original Transcriber's
# Notes:"), and the heading is anchored, so allow one leading word there.
BACK_MATTER_RE = re.compile(
    r"^\s*(FOOTNOTES?|ENDNOTES?|NOTES?|APPENDIX|APPENDICES|INDEX|GLOSSARY|"
    r"BIBLIOGRAPHY|ERRATA|COLOPHON|(?:\w+\s+)?TRANSCRIBER.?S?\s+NOTES?)\b[:.]?\s*$",
    re.IGNORECASE,
)


# A publisher's catalogue bound in after the last chapter. BACK_MATTER_RE finds
# it only when it carries a heading, and often it does not: Little Women ends
# with 110 segments of advertising that the narrator performs to the listener
# ("A quaint little fable in which the young heroine visits Candy-land"), and
# P&P closes on its printer's imprint. Prices and binding formats are what the
# catalogue has and the story does not.
_CATALOGUE_RE = re.compile(
    r"""( \$\s?\d+\.\d{2} | \b\d{1,2}mo\b | \b\d{1,3}\s+cents\b
        | \bIllustrated\. | \buniformly\s+bound\b | \bIn\s+box,
        | \bnew\s+plates\b | \bcloth,\s+gilt\b )""",
    re.IGNORECASE | re.VERBOSE,
)
_IMPRINT_RE = re.compile(
    r"""( \bPRESS: | \bPRINTED\s+BY\b | \bPublishers?\b\s*[,.]?\s*$
        | ^\s*[A-Z][A-Za-z.]*(?:,\s*[A-Z][A-Za-z.]*)*\s*&\s*(?:CO|COMPANY)\b )""",
    re.IGNORECASE | re.VERBOSE,
)
_PG_MARKER_RE = re.compile(r"^\s*\*\*\*")
# Five hits at a third of the lines is a catalogue; one or two is a novel that
# mentions a publisher. Measured across the library, the loose pattern alone
# fires four times in 60,000 segments of ordinary prose, and never in a run.
CATALOGUE_MIN_HITS = 5
CATALOGUE_MIN_DENSITY = 0.30
# How far back to reach for the heading that introduces the block
# ("Louisa M. Alcott's Writings"), which carries no price of its own.
CATALOGUE_HEADING_LOOKBACK = 3
CATALOGUE_HEADING_CHARS = 60


def _is_heading_shaped(line: str) -> bool:
    """Short, and capitalised like a title rather than written like a sentence."""
    t = line.strip()
    if not t or len(t) > CATALOGUE_HEADING_CHARS:
        return False
    letters = [c for c in t if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return True
    words = [w for w in t.split() if len(w) >= 4]
    return bool(words) and all(w[:1].isupper() for w in words)


def find_publisher_matter(lines: list[str], start: int, end: int) -> int | None:
    """Index where a trailing publisher's catalogue or printer's imprint begins.

    None when the range ends in the book. Deliberately restricted to a trailing
    run: the same patterns appear once or twice mid-book in ordinary prose ("he
    hastened to the publisher's office") and must not trim a chapter there.
    """
    idx = [
        i for i in range(start, end + 1)
        if lines[i].strip() and not _PG_MARKER_RE.match(lines[i])
    ]
    if not idx:
        return None
    hits = {
        i for i in idx
        if _CATALOGUE_RE.search(lines[i]) or _IMPRINT_RE.search(lines[i])
    }
    if not hits:
        return None

    first = None
    for i in sorted(hits):
        rest = [j for j in idx if j >= i]
        n = len(hits.intersection(rest))
        if n >= CATALOGUE_MIN_HITS and n / len(rest) >= CATALOGUE_MIN_DENSITY:
            first = i
            break
    if first is None:
        # A printer's colophon is one line, not a block: "CHISWICK PRESS:--".
        tail = idx[-CATALOGUE_HEADING_LOOKBACK:]
        imprints = [j for j in tail if _IMPRINT_RE.search(lines[j])]
        if not imprints:
            return None
        first = min(imprints)

    # Reach back over the heading that introduces the block.
    pos = idx.index(first)
    for _ in range(CATALOGUE_HEADING_LOOKBACK):
        if pos == 0:
            break
        if not _is_heading_shaped(lines[idx[pos - 1]]):
            break
        pos -= 1
    return idx[pos]


def classify_heading(title: str) -> str:
    """Classify a chapter heading as "front", "body", or "back" matter."""
    stripped = title.strip()
    if BACK_MATTER_RE.match(stripped):
        return "back"
    if FRONT_MATTER_RE.match(stripped):
        return "front"
    return "body"


# A table of contents lists every heading a line or two apart; real chapters are
# hundreds of lines apart. Any run of at least TOC_MIN_RUN headings packed within
# TOC_MAX_GAP lines of each other is a contents listing, not the body.
TOC_MAX_GAP = 4
TOC_MIN_RUN = 3


def looks_like_chapter_heading(stripped: str) -> bool:
    """True if an already-stripped line has the shape of a chapter heading."""
    return any(p.match(stripped) for p in CHAPTER_PATTERNS)


def drop_toc_clusters(matches: list[dict]) -> list[dict]:
    """Drop headings belonging to densely packed runs (table-of-contents listings).

    Takes and returns dicts carrying a 0-based "line_idx". If filtering would
    discard everything, the input is returned unchanged — better to over-detect
    than to report a book with no chapters at all.
    """
    n = len(matches)
    if n < TOC_MIN_RUN:
        return matches

    close_to_next = [
        matches[i + 1]["line_idx"] - matches[i]["line_idx"] <= TOC_MAX_GAP
        for i in range(n - 1)
    ]

    keep = [True] * n
    i = 0
    while i < n - 1:
        if not close_to_next[i]:
            i += 1
            continue
        # Walk to the end of the cluster; the final member has no close successor
        # of its own but still belongs to the run.
        j = i
        while j < n - 1 and close_to_next[j]:
            j += 1
        if j - i + 1 >= TOC_MIN_RUN:
            for k in range(i, j + 1):
                keep[k] = False
        i = j + 1

    filtered = [m for m, k in zip(matches, keep) if k]
    return filtered or matches


BARE_NUMERAL_RE = re.compile(r"^[IVXLCDM]+\.?$")
# Lines from a two-line heading's numeral to its title, at most.
TWO_LINE_HEADING_SPAN = 4

# How many blank lines may sit between the numeral and its title before they
# stop reading as one heading. Editions centre them a line or two apart.
_TWO_LINE_HEADING_GAP = 3


def _two_line_heading(lines: list[str], i: int) -> tuple[str, int] | None:
    """Recognize a numeral line whose title sits on the next non-blank line.

    Returns (combined title, index of the title line), or None. The numeral
    must be alone on its line and the title must be ALL CAPS — a bare numeral
    followed by prose is an in-story section marker, not a chapter heading.
    """
    if not BARE_NUMERAL_RE.match(lines[i].strip()):
        return None

    j = i + 1
    while j < len(lines) and not lines[j].strip() and j - i <= _TWO_LINE_HEADING_GAP:
        j += 1
    if j >= len(lines) or j == i + 1:  # title must be separated by a blank line
        return None

    title = lines[j].strip()
    if not re.fullmatch(_ALL_CAPS_TITLE, title):
        return None
    # A heading stands alone; a caps line opening a paragraph does not.
    if j + 1 < len(lines) and lines[j + 1].strip():
        return None
    return f"{lines[i].strip().rstrip('.')}. {title}", j


def detect_chapters_regex(lines: list[str]) -> list[dict]:
    """Detect chapter boundaries using ordered regex patterns.

    Returns list of dicts with keys: number, title, start_line (1-indexed), start_marker.
    Numbering is positional rather than parsed from the heading, so books that
    restart their count per part cannot produce duplicate chapter numbers.
    """
    matches = []
    for i, line in enumerate(lines):
        stripped = line.strip()

        # Two-line form: a numeral alone, then the title on its own line.
        #     I.
        #
        #     PLAYING PILGRIMS.
        # Neither line is a heading by itself, so PG 37106 matched none of its
        # 47 body headings and fell back to its contents listing. Bare numerals
        # are also in-story section markers (PG 1661 has "I." mid-story), so the
        # all-caps title on the next non-blank line is what separates the two.
        pair = _two_line_heading(lines, i)
        if pair is not None:
            title, end_idx = pair
            matches.append({"line_idx": i, "title": title, "block_len": 1})
            continue

        for pattern in CHAPTER_PATTERNS:
            if pattern.match(stripped):
                # How far the contiguous non-blank block starting here runs: a
                # heading stands alone (1) or wraps its title once (2), while a
                # prose line that merely starts like one ("BOOK I. (_Folio_),
                # CHAPTER I. (_Sperm Whale_).—This whale, among the") opens a
                # full paragraph.
                j = i
                while j + 1 < len(lines) and lines[j + 1].strip():
                    j += 1
                matches.append({
                    "line_idx": i,  # 0-based
                    "title": stripped,
                    "block_len": j - i + 1,
                })
                break

    # TOC filtering first: contents entries sit inside one long non-blank block,
    # so the block-length filter would eat most of a TOC run and leave its tail
    # looking like sparse (real) headings.
    matches = drop_toc_clusters(matches)
    matches = [m for m in matches if m["block_len"] <= 2]

    # Number them sequentially
    result = []
    for idx, m in enumerate(matches):
        result.append({
            "number": idx + 1,
            "title": m["title"],
            "start_line": m["line_idx"] + 1,  # 1-indexed
            "start_marker": m["title"],
        })
    return result


def collapse_blank_lines(text: str, max_blank: int = 2) -> str:
    """Collapse runs of more than max_blank blank lines."""
    pattern = re.compile(r"\n{" + str(max_blank + 2) + r",}")
    return pattern.sub("\n" * (max_blank + 1), text)
def build_segment_windows(segments: list[dict], word_budget: int) -> list[tuple[int, int]]:
    """Split segment indices into [start, end) windows of ~word_budget words.

    Every LLM pass over a chapter's segments goes window by window: a chapter is
    not bounded in length (Moby Dick's "The Town-Ho's Story" runs 7,900 words) and
    a whole-chapter prompt overruns the server's context window.
    """
    windows: list[tuple[int, int]] = []
    start = 0
    words = 0
    for i, seg in enumerate(segments):
        w = len(seg["text"].split())
        if words + w > word_budget and i > start:
            windows.append((start, i))
            start = i
            words = 0
        words += w
    windows.append((start, len(segments)))
    return windows


# ── Who an unattributed line could belong to ─────────────────────────────────

# Narration this long with no speech in it ends the scene the line is in.
SCENE_GAP_WORDS = 150
# Attributed lines looked at on each side of the unknown one.
SCENE_REACH = 8


def candidate_speakers(segments: list[dict], index: int) -> list[str]:
    """The people speaking around segments[index], nearest first.

    "Christmas won't be Christmas without any presents" opens Little Women
    with no tag the extractor knew, and shipped as Unknown; a renderer that
    picks a voice for Unknown at random may give it a man, when the next
    three lines are Meg, Amy and Beth and the room holds four girls. This
    is the set a renderer may choose from: whoever is attributed within the
    scene, out to SCENE_REACH lines each way, stopping where SCENE_GAP_WORDS
    of narration passes without speech. Unknown and reserved labels are not
    candidates. Does not read segments[index] itself.
    """
    found: list[tuple[int, int, str]] = []  # (distance, side, name)
    for step in (-1, 1):
        gap = 0
        seen = 0
        j = index + step
        while 0 <= j < len(segments) and seen < SCENE_REACH:
            seg = segments[j]
            if seg.get("type") == "dialogue":
                gap = 0
                speaker = seg.get("speaker")
                if speaker and speaker != "Unknown" and not is_reserved_character_name(speaker):
                    seen += 1
                    found.append((abs(j - index), step, speaker))
            else:
                gap += len(seg.get("text", "").split())
                if gap > SCENE_GAP_WORDS:
                    break
            j += step
    out: list[str] = []
    for _, _, name in sorted(found):
        if name not in out:
            out.append(name)
    return out


# ── Integrity verification ────────────────────────────────────────────────────

def normalize_whitespace(text: str) -> str:
    """Normalize whitespace for comparison.

    Also treats Gutenberg dashes (-- and em-dash —) as whitespace separators,
    since the model often converts them to spaces and TTS treats them as pauses.
    """
    text = re.sub(r"-{2,}|\u2014", " ", text)  # --, ---, em-dash → space
    return re.sub(r"\s+", " ", text).strip()


def verify_reading_text(chapter_text: str, reading_text: str) -> tuple[bool, list[str]]:
    """reading_text must be the chapter with nothing but whitespace and page
    markup changed.

    Pure word-sequence equality — no diff heuristics, no tolerance. Unwrapping
    Gutenberg's line breaks and normalising its typography are the only
    transformations allowed, so anything else is a bug in normalisation rather
    than something to report and continue past. The comparison applies the same
    typography pass to the original, which keeps the check exact: it still
    catches a dropped or altered word, it simply no longer counts an italic
    underscore as one.
    """
    original = normalize_typography(strip_illustration_blocks(chapter_text)).split()
    reading = reading_text.split()
    if original == reading:
        return True, []

    issues = []
    matcher = difflib.SequenceMatcher(None, reading, original)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        issues.append(
            f"{tag}: reading_text has {' '.join(reading[i1:i2])[:60]!r} "
            f"where the chapter has {' '.join(original[j1:j2])[:60]!r}"
        )
    return False, issues[:5]


def verify_span_coverage(
    reading_text: str, segments: list[dict]
) -> tuple[bool, list[str]]:
    """Segment spans must be ordered, non-overlapping, and cover every word.

    This replaces reconstructing the chapter from segment strings and diffing it.
    That reconstruction joined segments with a space, so a quoted word segmented
    on its own came back as '"Deserters" :' against an original '"Deserters":'
    and was reported as altered text — a defect in the check, not in the data.
    Gaps between spans are allowed only where the source has whitespace.
    """
    issues: list[str] = []
    pos = 0
    for i, seg in enumerate(segments):
        a, b = seg["start"], seg["end"]
        if a < pos:
            issues.append(f"segment {i} starts at {a}, inside the previous span")
        elif reading_text[pos:a].strip():
            issues.append(
                f"text before segment {i} is in no segment: "
                f"{reading_text[pos:a].strip()[:60]!r}"
            )
        if b <= a:
            issues.append(f"segment {i} spans nothing ({a}, {b})")
        if seg.get("text") is not None and seg["text"] != reading_text[a:b]:
            issues.append(
                f"segment {i} text is not its own span: {seg['text'][:40]!r}"
            )
        pos = max(pos, b)

    if reading_text[pos:].strip():
        issues.append(
            f"text after the last segment is in no segment: "
            f"{reading_text[pos:].strip()[:60]!r}"
        )
    return not issues, issues[:5]

def word_count(text: str) -> int:
    return len(text.split())


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for c1 in s1:
        curr = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def find_closest_character(name: str, known_chars: list[str], max_distance: int = 2) -> str | None:
    """Find the closest matching character name within edit distance."""
    best = None
    best_dist = max_distance + 1
    name_lower = name.lower()
    for char in known_chars:
        dist = levenshtein_distance(name_lower, char.lower())
        if dist < best_dist:
            best_dist = dist
            best = char
    return best if best_dist <= max_distance else None


# ── Speaker attribution anchor propagation ────────────────────────────────────

_SPEECH_VERBS = (
    r"said|replied|answered|cried|asked|returned|exclaimed|whispered|remarked|"
    r"continued|added|observed|repeated|murmured|laughed|called|declared|"
    r"interposed|interrupted|rejoined|responded|urged|insisted|demanded|"
    r"admitted|confessed|agreed|protested|pleaded|began|concluded|sighed|"
    r"shouted|screamed|muttered|stammered|faltered|ventured|suggested|told|"
    r"addressed|inquired|enquired|retorted|pursued|resumed|persisted|spoke|"
    # "grumbled Jo, lying on the rug" is the first tag in Little Women, and
    # without its verb the line went through free attribution and came back
    # Unknown. Verbs that only ever report speech when a name follows them.
    r"grumbled|growled|snapped|groaned|chuckled|giggled|sobbed|gasped|"
    r"drawled|mumbled|mused|moaned|wailed|roared|scolded|coaxed|assented|"
    r"queried|announced|explained|assured|warned|snarled|whined|sniffed|"
    r"panted|echoed|pouted|bawled|hinted|commanded|ordered|begged|implored|"
    r"entreated|soothed|grunted|hissed|croaked|teased|prompted|objected|"
    r"proposed|remonstrated|sneered|snorted|sputtered|stuttered|whimpered|"
    r"yelled|bellowed|lisped|piped|quoth"
)

SPEECH_VERB_RE = re.compile(r"\b(" + _SPEECH_VERBS + r")\b", re.IGNORECASE)

# "said Lydia," / "cried Miss Bingley" — a proper name directly after a speech
# verb, for anchoring speakers not (yet) in the known character list.
_NAME_PATTERN = (
    r"((?:(?:Mr|Mrs|Dr|St|Mme|Mlle)\.\s+|(?:Miss|Lady|Sir|Lord|Madame|Colonel|Captain)\s+)?"
    r"[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)"
)
_TAG_NAME_RE = re.compile(
    r"(?i:\b(?:" + _SPEECH_VERBS + r"))\s+" + _NAME_PATTERN
)
# "Mrs. Bennet said only," / "Miss Bartlett continued;" — subject-first order.
_NAME_TAG_RE = re.compile(
    _NAME_PATTERN + r"\s+(?i:\b(?:" + _SPEECH_VERBS + r")\b)"
)

_REPORTED_SPEECH_RE = re.compile(
    r"\b(said|replied|answered|cried|asked|returned|exclaimed|told|informed|"
    r"acknowledged|admitted)\s+that\b",
    re.IGNORECASE,
)


# Sentence split that doesn't break on honorific abbreviations
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!Mr\.)(?<!Mrs\.)(?<!Dr\.)(?<!St\.)(?<!Mme\.)(?<=[.!?])\s+"
)

# A speech verb this deep into a sentence ("...unable to contain herself,
# began scolding...") is not an attribution-tag construction.
_TAG_VERB_LEAD_WORDS = 6

# A tag that leaves its speech open: "said Mr. Bennet," / "Mrs. Bennet said
# only," / "he suddenly addressed her with,—". A comma, semicolon or colon,
# with or without a dash after it, hands the sentence on to the quote that
# follows; a period closes it, and the next quote may belong to anyone.
_ENDS_OPEN_RE = re.compile(r"(?:[,;:]\s*(?:\u2014|--|-)?|\u2014|--)\s*$")

# How far from the speech verb a lone mention still reads as its subject:
# "The Signora then said" before it, "said the Signora, smiling," after.
_TAG_MENTION_CHARS_BEFORE = 24
_TAG_MENTION_CHARS_AFTER = 32

# The sentence that introduces a quote can be longer than a tag that follows
# one: "Observing his second daughter employed in trimming a hat, he suddenly
# addressed her with,—" is an attribution, and the verb sits ten words in.
_INTRODUCER_MAX_WORDS = 30


def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s]


def _has_lead_speech_verb(sentence: str) -> bool:
    """True if a speech verb appears in the sentence's first few words
    ("said his lady...", "Mrs. Bennet said only,")."""
    lead = " ".join(sentence.split()[:_TAG_VERB_LEAD_WORDS])
    return bool(SPEECH_VERB_RE.search(lead)) and not _REPORTED_SPEECH_RE.search(sentence)


def ends_open(text: str) -> bool:
    """True when the narration hands its sentence on to the quote that follows."""
    return bool(_ENDS_OPEN_RE.search(text.strip()))


def _introduces_speech(sentence: str) -> bool:
    """True if this sentence, ending open, is introducing the quote after it.

    Where a tag that follows speech leads with its verb ("said she,"), the
    sentence that introduces speech can put the verb anywhere: "he suddenly
    addressed her with,—". Ending open, directly before a quote, with a speech
    verb in it, is the construction; the verb's position is not.
    """
    if len(sentence.split()) > _INTRODUCER_MAX_WORDS or not ends_open(sentence):
        return False
    return bool(SPEECH_VERB_RE.search(sentence)) and not _REPORTED_SPEECH_RE.search(sentence)


def _tag_directions(segments: list[dict], i: int) -> tuple[str | None, str | None]:
    """The tag sentences of narration segment i: (backward, forward).

    backward is the first sentence when it attributes the dialogue before it
    ("said Mr. Bennet; and, as he spoke, he left the room..."); forward is the
    last sentence when it introduces the dialogue after it ("The girls stared at
    their father. Mrs. Bennet said only,"). Either is None when the construction
    is not there.
    """
    seg = segments[i]
    if seg.get("type") != "narration":
        return None, None
    text = seg.get("text", "")
    sentences = _split_sentences(text)
    if not sentences:
        return None, None
    backward = forward = None
    if (i > 0 and segments[i - 1].get("type") == "dialogue"
            and len(text.split()) <= 20
            and _has_lead_speech_verb(sentences[0])):
        backward = sentences[0]
    if (i < len(segments) - 1 and segments[i + 1].get("type") == "dialogue"
            and ends_open(text)
            and _introduces_speech(sentences[-1])):
        forward = sentences[-1]
    return backward, forward


# ── The author's own delivery directions ─────────────────────────────────────

# Speech verbs that say someone spoke and nothing about how. Stored as cues
# all the same (cheap, deterministic), but not evidence of a manner.
NEUTRAL_VERBS = frozenset({
    "said", "replied", "answered", "asked", "returned", "added", "continued",
    "began", "observed", "remarked", "spoke", "told", "repeated", "resumed",
    "inquired", "enquired", "pursued", "concluded", "responded", "rejoined",
    "called", "addressed",
})

# -ly words that are not adverbs of manner, met in the tags of the library.
_NOT_MANNER = frozenset({
    "only", "early", "family", "presently", "immediately", "nearly", "really",
    "chiefly", "evidently", "lively", "melancholy", "likely", "lovely", "ugly",
    "holy", "reply", "apply", "supply", "merely", "finally", "suddenly",
    "hardly", "scarcely", "usually", "generally", "exactly", "certainly",
    "probably", "possibly", "actually", "simply", "directly", "instantly",
    "shortly", "lately", "daily", "nightly", "wholly", "fully", "partly",
})
# A new clause after the verb is no longer the tag's own manner: "he said as
# he turned hungrily on the simple fare" is not "said hungrily".
_CLAUSE_BREAK = frozenset({"as", "and", "while", "but", "when", "who", "which",
                           "that", "then", "till", "until", "because", "though"})
_ADVERB_AFTER = 4
_ADVERB_BEFORE = 2
_MANNER_RE = re.compile(
    r"\b(?:in|with) (?:(?:a|an|the|his|her|their|my|its) )?"
    r"(?:[a-z][a-z\-]* ){0,3}?"
    r"(?:tone|voice|whisper|manner|air|accent|laugh|sigh|smile|frown|shudder|"
    r"sob|groan|sneer|gasp|drawl|growl|giggle|chuckle|shriek|scream|yawn|"
    r"tones|undertone)\b"
)


def _manner_adverb(tokens: list[str]) -> str | None:
    for raw in tokens:
        word = raw.strip(".,;:!?’'\"“”()—-")
        if not word:
            continue
        low = word.lower()
        if low in _CLAUSE_BREAK:
            return None
        if (low.endswith("ly") and len(low) >= 5 and low not in _NOT_MANNER
                and not word[:1].isupper()):
            return low
        if raw.rstrip().endswith((".", ";", "!", "?")):
            return None
    return None


def tag_cue_parts(sentence: str, introducing: bool = False) -> tuple[str, str, str] | None:
    """(verb, adverb, manner phrase) of a tag sentence; "" where absent.

    "cried his wife, impatiently." -> ("cried", "impatiently", "")
    "Meg said in an altered tone,—" -> ("said", "", "in an altered tone")
    A tag that follows speech leads with its verb; one that introduces speech
    ends with it ("Nobody spoke for a minute; then Meg said in an altered
    tone,—" is "said", not "spoke"). The adverb is looked for within a few
    words of the verb, not across the sentence: the action after a tag ("as
    he turned hungrily on the simple fare") describes the eater, not the
    speech.
    """
    matches = list(SPEECH_VERB_RE.finditer(sentence))
    if not matches:
        return None
    m = matches[-1] if introducing else matches[0]
    verb = m.group(1).lower()
    before = sentence[:m.start()].split()
    after = sentence[m.end():].split()
    adverb = (_manner_adverb(after[:_ADVERB_AFTER])
              or _manner_adverb(list(reversed(before[-_ADVERB_BEFORE:]))) or "")
    # The manner phrase, like the adverb, belongs to the verb only when it
    # is next to it: "said Jo, examining the heels of her shoes in a
    # gentlemanly manner" describes the shoes.
    manner = ""
    for m2 in _MANNER_RE.finditer(sentence, m.end()):
        if len(sentence[m.end():m2.start()].split()) < _ADVERB_AFTER:
            manner = m2.group(0)
        break
    return verb, adverb, manner


def format_cue(parts: tuple[str, str, str]) -> str:
    return " ".join(p for p in parts if p)


def tag_cue_details(segments: list[dict]) -> dict[int, tuple[str, str, str]]:
    """The author's direction for each dialogue segment that has one:
    {dialogue index: (verb, adverb, manner)}, from the adjacent tag, with the
    same adjacency rules the speaker anchors use.

    Only lines the text itself attributes (evidence "tag"/"tag-resolved")
    take a cue: "Nobody spoke for a minute" leads with a speech verb and sits
    after a quote, and is a tag for nobody.
    """
    out: dict[int, tuple[str, str, str]] = {}
    for i in range(len(segments)):
        backward, forward = _tag_directions(segments, i)
        if backward is not None and is_tag_evidence(segments[i - 1].get("evidence")):
            parts = tag_cue_parts(backward)
            if parts:
                out[i - 1] = parts
        if forward is not None and is_tag_evidence(segments[i + 1].get("evidence")):
            parts = tag_cue_parts(forward, introducing=True)
            if parts:
                out.setdefault(i + 1, parts)
    return out


def tag_cues(segments: list[dict]) -> dict[int, str]:
    """{dialogue index: "cried impatiently"} — tag_cue_details, formatted."""
    return {i: format_cue(p) for i, p in tag_cue_details(segments).items()}


def _is_attribution_narration(seg: dict) -> bool:
    """Return True if this narration segment could be a speech attribution tag.

    Attribution tags are short narration segments where some sentence LEADS
    with a speech verb ("said she,", "he continued,", "Mrs. Bennet said only,"),
    or narration of any length whose last sentence introduces the quote after it
    ("...he suddenly addressed her with,—"). A speech verb buried mid-sentence
    is otherwise action/beat narration, not a tag, and reported-speech
    constructions ("replied that he had not") never qualify.
    """
    if seg.get("type") != "narration":
        return False
    text = seg.get("text", "")
    sentences = _split_sentences(text)
    if len(text.split()) <= 20 and any(_has_lead_speech_verb(s) for s in sentences):
        return True
    return bool(sentences) and ends_open(text) and _introduces_speech(sentences[-1])


def _name_tokens(name: str) -> set[str]:
    return {t.strip(".").lower() for t in name.split()}


# Titles and particles are shared by half a cast and corroborate nothing:
# "the turnkey" and "The Jailer" have "the" in common and are not obviously one
# person, while "Mrs. Honeychurch" and "Lucy Honeychurch" share a real name and
# are still two.
_WEAK_NAME_TOKENS = frozenset({
    "the", "a", "an", "of", "and", "de", "du", "da", "di", "la", "le", "von",
    "van", "d", "m", "mm", "mr", "mrs", "ms", "miss", "master", "sir", "lady",
    "lord", "dr", "st", "count", "countess", "baron", "baroness", "madame",
    "monsieur", "signor", "captain", "colonel", "major", "general", "old",
    "young", "little", "uncle", "aunt", "father", "mother",
})


def _strong_tokens(name: str) -> set[str]:
    return _name_tokens(name) - _WEAK_NAME_TOKENS


def _corroborated(surface: str, target_name: str) -> bool:
    """True when the thing that matched shares a real name word with the target.

    An alias is taken entirely on trust, and one wrong alias out of a chapter's
    discovery is enough to swallow a protagonist for good: on PG 1184
    "M. de Monte Cristo" was absorbed into "Countess G——", carrying 2,878 lines
    onto a minor character, and no later pass separates them again. The merge is
    also order-dependent — run on either finished roster it does nothing, so the
    damage was done by an intermediate state during the rolling build. Requiring
    the match to share a name word with the target is what makes a single bad
    alias insufficient.
    """
    # Only between two proper names. A description does not collide the way a
    # name does: "Jane's mother" with the alias "Mrs. Bennet" is the entry the
    # promotion step exists to fix, and "the turnkey" really is "The Jailer".
    if is_descriptive_name(surface) or is_descriptive_name(target_name):
        return True
    return bool(_strong_tokens(surface) & _strong_tokens(target_name))


def _merge_target(i: int, chars: list) -> int | None:
    """Index of the unique roster entry that entry i duplicates, or None."""
    c = chars[i]
    alias_targets = [
        j for j, d in enumerate(chars)
        if j != i and c.name.lower() in (a.lower() for a in d.aliases)
        and _corroborated(c.name, d.name)
    ]
    if len(alias_targets) == 1:
        return alias_targets[0]
    c_tokens = _name_tokens(c.name)
    subset_targets = [
        j for j, d in enumerate(chars)
        if j != i and any(
            (c_tokens < s or c_tokens == s) and _corroborated(surface, d.name)
            for surface, s in [(d.name, _name_tokens(d.name)),
                               *((a, _name_tokens(a)) for a in d.aliases)]
        )
    ]
    if len(subset_targets) == 1:
        return subset_targets[0]
    return None


PLACEHOLDER_NAME_RE = re.compile(
    r"^\s*(n/?a|none|unknown|nobody|no\b.*\bcharacters?\b.*)\s*$",
    re.IGNORECASE,
)


def is_placeholder_name(name: str) -> bool:
    """True for non-names a model emits when a chapter has no characters.

    A chapter of pure exposition tempts discovery into answering "N/A" or
    "No named characters found" rather than an empty list; such an entry then
    becomes a legal speaker for the whole rest of the book. "Unknown" is also
    a placeholder: it is the attribution fallback, never a character.
    """
    return bool(PLACEHOLDER_NAME_RE.match(name))


# The role the story is told from, and the pronouns a first-person narrator
# refers to themselves by. Leading qualifiers are absorbed: told plainly not to
# emit "Narrator", the model answered "Unnamed narrator" instead, so the role
# noun is what matters, not what decorates it. Still whole-name only —
# "Narrator's Wife" is a real person described by relation, and ends on the
# noun that names her.
NARRATOR_ROLE_RE = re.compile(
    r"^\s*(?:(?:the|a|an|our|its|this|unnamed|anonymous|unidentified|main|primary"
    r"|first[-\s]person)\s+)*"
    r"(?:narrator|storyteller|author|writer|speaker|self)\s*$",
    re.IGNORECASE,
)
# Compounds get past a whole-name test: barred from answering "Narrator", the
# model offered "Self/Narrator" on PG 3296 and it absorbed 109 attributions that
# belonged to Augustine or to nobody. A name every part of which is a role is
# still a role, whatever joins them.
# Parentheses join a role to a role as readily as a slash does: barred from
# "Self/Narrator", the model returned "Self (Narrator)" on the next run of PG
# 3296 and it took 77 lines. is_descriptive_name misses it because the last
# word starts with "(" rather than a lowercase letter.
_ROLE_SEPARATOR_RE = re.compile(
    r"\s*[/\\|()\[\]]\s*|\s+(?:and|or)\s+", re.IGNORECASE)
# Pronouns stay strict — no qualifiers — so "Mary" and "Io" are untouched.
NARRATOR_PRONOUN_RE = re.compile(r"^\s*(?:i|me|myself|my)\s*$", re.IGNORECASE)


def is_descriptive_name(name: str) -> bool:
    """True for a description standing in for a name: "Wise man", "The builder".

    A proper name ends on a capitalised word. "Joan of Arc" and "de Winter" do;
    "Wise man" does not, and it became a legal speaker for a whole book. The
    prompt has asked for proper names since the roster work, and PG 3296 shows
    asking is not enough — the same lesson as "Unnamed narrator".
    """
    words = name.split()
    return len(words) > 1 and words[-1][:1].islower()


def is_narrator_role(name: str) -> bool:
    """True for "Narrator", "The Narrator", "I" and friends.

    A first-person book invites discovery to file its teller under the role
    rather than the name, so PG 1661 carried "The Narrator" (aliases: I,
    Narrator, my patient) beside "Dr. Watson" — one person, two entries, with
    106 of Watson's lines on the wrong one. The two never merge lexically:
    "The Narrator" and "Dr. Watson" share no tokens.

    "Narrator" is also this pipeline's reserved label for narration, so a
    character by that name is ambiguous by construction.
    """
    return bool(NARRATOR_ROLE_RE.match(name) or NARRATOR_PRONOUN_RE.match(name))


# Quoted text that nobody in the scene is speaking: an oracle, an inscription,
# a letter read out, a line of Homer the historian is citing. It is still quoted
# text and still wants a distinct reading voice, but it has no speaker to find,
# so forcing it through attribution only ever produces "Unknown".
CITATION_SPEAKER = "Citation"


# God addressed as an interlocutor, and personified abstractions given a line to
# say, are rhetorical devices rather than people in a scene. The span classifier
# already demotes the ones it recognises (see the "rhetorical" label), but the
# ones that reach attribution need a speaker, and the model reaches for the
# nearest plausible name. On PG 3296 that made "The Lord" the sink Augustine had
# been: 28 lines, most of them fragments of Augustine's own reasoning in quotes.
#
# Whole-name only, and every token must be divine or abstract. "Lord Wilmore",
# "Lord Ingram", "Lord Backwater" and "Godfrey Norton" are real people whose
# names merely contain one of these words, and all of them survive: checked
# against every roster in the library, this matches three names in one book.
_DIVINE_QUALIFIER = (
    r"(?:the|a|an|thy|thine|my|our|your|his|its|o|good|great|most|high"
    r"|almighty|holy|eternal|unchangeable|blessed|true|living|very|own"
    r"|same|one|only|dear|sweet|mighty)"
)
_DIVINE_NOUN = (
    r"(?:god|godhead|lord|christ|jesus|saviour|savior|redeemer|creator"
    r"|almighty|providence|deity|trinity|ghost|spirit|word|heaven|heavens"
    r"|truth|wisdom|mercy|justice|conscience|memory|reason|nature|soul"
    r"|flesh|beauty|law|life|death|time|eternity|fortune|fate|love"
    r"|habit|light|darkness|world|earth|air|sea|sky|creation|voice"
    r"|sense|senses|things)"
)
RHETORICAL_SPEAKER_RE = re.compile(
    rf"^\s*(?:{_DIVINE_QUALIFIER}\s+)*(?:{_DIVINE_NOUN}\s*)+$", re.IGNORECASE
)


def is_rhetorical_speaker(name: str) -> bool:
    """True for a deity or personified abstraction addressed as a speaker.

    Not a reserved name: it stays in the roster, because the text really does
    put words in its mouth and a reader may want to know that. It is simply
    never on offer as an answer, for the same reason the narrator is not —
    giving an abstraction its own voice confuses a listener rather than helping,
    which is the same judgment the "rhetorical" span label already encodes.
    """
    return bool(RHETORICAL_SPEAKER_RE.match(name))


# Whether a book names its speakers at all. Withholding the narrator is right
# for a meditation and wrong for a novel, and the difference is measurable: a
# book that writes "said Elizabeth" gives attribution evidence to work from, so
# the narrator is one answer among many; a book that never does makes the
# narrator the only plausible answer for everything, and offered in the enum
# they take it. Measured per 10,000 words across the library:
#
#     PG 3296 Confessions   2.0     PG 1260 Jane Eyre    11.4
#     PG 6400 Suetonius     1.6     PG 2701 Moby Dick    12.8
#     PG 2131 Herodotus     4.0     PG 1661 Holmes       21.1
#                                   PG 1184 Monte Cristo 66.1
#
# Withholding cost PG 1260 dearly — 1,082 of Jane Eyre's lines moved onto
# "Jane Leaven" and "Jane Elliott", which is worse than the Unknowns it was
# meant to prevent — while on PG 3296 it is the difference between the narrator
# holding 9 lines and holding 119, of which 110 belonged to his mother, a
# quotation, or the Manichees.
_SPEECH_TAG_VERB = (
    r"(?:said|says|saith|replied|answered|cried|asked|exclaimed|returned"
    r"|continued|added|whispered|murmured|shouted)"
)
NAMED_SPEECH_TAG_RE = re.compile(
    rf"\b{_SPEECH_TAG_VERB}\b\s+(?:the\s+|his\s+|her\s+)?[A-Z][a-z]+"
    rf"|\b[A-Z][a-z]+\s+{_SPEECH_TAG_VERB}\b"
)
# Between 4.0 and 11.4 with nothing in between, so the threshold sits in a gap
# rather than on a knife edge.
NAMES_ITS_SPEAKERS_PER_10K = 8.0


def named_speech_tag_rate(text: str) -> float:
    """Named speech tags per 10,000 words."""
    words = len(text.split())
    if not words:
        return 0.0
    return 10000.0 * len(NAMED_SPEECH_TAG_RE.findall(text)) / words


def names_its_speakers(text: str) -> bool:
    """True when the book attributes speech to people by name often enough that
    the narrator is one answer among many rather than the only one."""
    return named_speech_tag_rate(text) >= NAMES_ITS_SPEAKERS_PER_10K


def attributable_names(
    char_names: list[str], narrator_name: str = "", withhold: bool = True
) -> list[str]:
    """The roster names a free attribution pass may actually choose from.

    One function rather than a filter repeated at each call site: the narrator
    exclusion was written into stage 05 and not into the critic, and the critic
    quietly handed back 61 of the 64 lines stage 05 had just withheld. Every
    pass that offers a speaker enum goes through here.
    """
    withheld = narrator_name if withhold else ""
    return [
        n for n in char_names
        if n != withheld and not is_rhetorical_speaker(n)
    ]


def is_reserved_character_name(name: str) -> bool:
    """True for names that must never become roster entries."""
    parts = [p for p in _ROLE_SEPARATOR_RE.split(name) if p.strip()]
    if len(parts) > 1 and all(is_narrator_role(p) for p in parts):
        return True
    return (
        is_placeholder_name(name)
        or is_narrator_role(name)
        or is_descriptive_name(name)
        or name.strip().casefold() == CITATION_SPEAKER.casefold()
    )


def merge_rosters(roster: list, found: list) -> list:
    """Fold newly found characters into a roster, deduplicating by name and aliases.

    A found entry whose name matches a roster entry's name (case-insensitive)
    contributes its aliases to that entry; one whose name matches a roster
    entry's alias is dropped as already known. Only genuinely new names are
    appended. Deeper reconciliation ('Peleg' vs 'Captain Peleg') is
    merge_duplicate_characters' job, once, at assembly.
    """
    by_name = {c.name.lower(): c for c in roster}

    for char in found:
        key = char.name.lower()
        if key in by_name:
            existing = by_name[key]
            for alias in char.aliases:
                if all(alias.lower() != a.lower() for a in existing.aliases):
                    existing.aliases.append(alias)
        else:
            known_alias = any(
                any(a.lower() == key for a in existing.aliases)
                for existing in by_name.values()
            )
            if not known_alias:
                by_name[key] = char

    return list(by_name.values())


def merge_duplicate_characters(characters: list) -> list:
    """Merge roster entries that name the same person.

    Discovery routinely emits the same character several ways ('Lucy',
    'Lucy Honeychurch'), which splits attributions across identities and
    doubles the LLM's speaker enum. Two deterministic signals identify a
    duplicate:

      1. An entry's name appears among another entry's aliases
         ('Lucy' vs 'Lucy Honeychurch' [aliases: Lucy]).
      2. An entry's name tokens are a subset of exactly ONE other entry's
         name or alias tokens ('Sir Harry' ⊂ 'Sir Harry Otway'; 'Charlotte'
         ⊂ alias 'Charlotte Bartlett' of 'Miss Bartlett'). Titles compare
         like any other token, so 'Mrs. Honeychurch' never merges into
         'Lucy Honeychurch', and a subset with two possible supersets
         ('John' vs 'John Smith' and 'John Brown') merges into neither.

    The surviving entry absorbs the duplicate's name and aliases and keeps
    the earliest first_appearance_chapter. Idempotent.
    """
    chars = list(characters)
    merged = True
    while merged:
        merged = False
        for i in range(len(chars)):
            j = _merge_target(i, chars)
            if j is None:
                continue
            c, t = chars[i], chars[j]
            for alias in [c.name, *c.aliases]:
                if alias.lower() != t.name.lower() and all(
                    alias.lower() != a.lower() for a in t.aliases
                ):
                    t.aliases.append(alias)
            for hint in c.pronunciation_hints:
                if hint not in t.pronunciation_hints:
                    t.pronunciation_hints.append(hint)
            t.first_appearance_chapter = min(
                t.first_appearance_chapter, c.first_appearance_chapter
            )
            del chars[i]
            merged = True
            break

    # Canonical must be a proper name, not a description. Discovery sometimes
    # emits the descriptive entry as primary ("Jane's mother", aliases:
    # ["Mrs. Bennet"]); the absorb above keeps the target's name, so 125 P&P
    # segments once shipped labeled "Jane's mother". Promote the best alias
    # when it outranks the name.
    for c in chars:
        best = max(c.aliases, key=_name_quality, default=None)
        if best is not None and _name_quality(best) > _name_quality(c.name):
            c.aliases = [a for a in c.aliases if a.lower() != best.lower()] + [c.name]
            c.name = best
    return chars


def _name_quality(name: str) -> int:
    """Rank how much a string looks like a proper name.

    Capitalized tokens score up; lowercase tokens and possessives score down,
    so "Mrs. Bennet" (2) outranks "Jane's mother" (-2) and "his wife" (-2),
    while "Captain Ahab" (2) keeps its title over plain "Ahab" (1).
    """
    score = 0
    if re.search(r"[’']s\b", name):
        score -= 2
    for token in name.split():
        if token[0].isupper():
            score += 1
        elif token[0].isalpha():
            score -= 1
    return score


def _build_alias_map(characters: list) -> dict[str, str]:
    """Build alias → canonical_name lookup from CharacterInfo-like objects."""
    alias_map: dict[str, str] = {}
    for char in characters:
        name = char.name if hasattr(char, "name") else char["name"]
        aliases = char.aliases if hasattr(char, "aliases") else char.get("aliases", [])
        alias_map[name.lower()] = name
        for alias in aliases:
            alias_map[alias.lower()] = name
    return alias_map


def _find_chars_in_text(text: str, alias_map: dict[str, str]) -> list[str]:
    """Return canonical names of all known characters mentioned in text
    (word-boundary match), longest-alias first."""
    text_lower = text.lower()
    found: dict[str, int] = {}
    for alias, canonical in alias_map.items():
        if len(alias) < 3:
            continue
        if re.search(r"\b" + re.escape(alias) + r"\b", text_lower):
            found[canonical] = max(found.get(canonical, 0), len(alias))
    return sorted(found, key=found.get, reverse=True)


def _find_char_in_text(text: str, alias_map: dict[str, str]) -> str | None:
    """Return canonical character name if a known alias appears in text (word-boundary)."""
    matches = _find_chars_in_text(text, alias_map)
    return matches[0] if matches else None


def extract_attribution_anchors(
    segments: list[dict],
    characters: list,
) -> dict[int, str]:
    """Find dialogue segments directly confirmed by adjacent attribution narration.

    When narration says "said Mr. Bennet" (contains a character name), the
    immediately adjacent dialogue segments are mapped to that character.
    The preceding dialogue is always anchored; the following dialogue only when
    the tag ends with continuation punctuation (",", ";", ":") — a tag ending
    with a period ("cried his wife, impatiently.") closes the speech, and the
    next quote may belong to anyone.

    Returns: dict mapping dialogue segment index → canonical character name.
    """
    alias_map = _build_alias_map(characters)
    named_anchors: dict[int, str] = {}

    for i in range(len(segments)):
        backward, forward = _tag_directions(segments, i)
        # Backward anchor: the tag's FIRST sentence attributes the preceding
        # dialogue ("said Mr. Bennet; and, as he spoke, he left the room...")
        if backward is not None:
            canonical = _tag_speaker(backward, alias_map)
            if canonical:
                named_anchors[i - 1] = canonical
        # Forward anchor: the tag's LAST sentence introduces the following
        # dialogue ("The girls stared at their father. Mrs. Bennet said only,").
        # Requires an open ending — a tag ending with a period ("cried his
        # wife, impatiently.") closes the speech, and the next quote may
        # belong to anyone.
        if forward is not None:
            canonical = _tag_speaker(forward, alias_map)
            if canonical:
                named_anchors[i + 1] = canonical

    return named_anchors


def is_tag_evidence(evidence: str | None) -> bool:
    """Whether a speaker label rests on an attribution tag in the text.

    "tag" is the author naming the speaker outright; "tag-resolved" is the
    author naming them by role or pronoun ("said her mother") and a model
    resolving who that is. Both are the text's own statement of who spoke, and
    no free attribution or review pass may overrule them.
    """
    return evidence in ("tag", "tag-resolved")


def nameless_tag_targets(
    segments: list[dict],
    characters: list,
) -> dict[int, list[int]]:
    """Attribution tags that name nobody, and the dialogue each one governs.

    "said her mother, resentfully," and "he suddenly addressed her with,—" are
    as decisive as "said Mrs. Bennet" once the referring expression is resolved,
    which is a question for a model. This finds the question: {tag segment
    index: [adjacent dialogue indices it anchors]}, judged on the tag sentence
    itself. Judged on the whole segment, a long paragraph that mentions Mr.
    Bennet in its first sentence and ends "he suddenly addressed her with,—"
    looks named, and the quote it introduces is left to free attribution.
    """
    alias_map = _build_alias_map(characters)
    out: dict[int, list[int]] = {}
    for i in range(len(segments)):
        backward, forward = _tag_directions(segments, i)
        targets = []
        if backward is not None and _tag_speaker(backward, alias_map) is None:
            targets.append(i - 1)
        if forward is not None and _tag_speaker(forward, alias_map) is None:
            targets.append(i + 1)
        if targets:
            out[i] = targets
    return out


# "I answered", "said I", "we asked" — the narrator attributing speech to
# themselves. A first-person narrator is never named by a tag in their own
# narration, so the named-anchor path cannot see them at all.
FIRST_PERSON_TAG_RE = re.compile(
    r"^\s*(?:and\s+|but\s+|so\s+|then\s+)?"
    r"(?:I|we)\b[^.;:!?]{0,28}?\b(?:said|answered|replied|asked|cried|"
    r"exclaimed|added|returned|rejoined|urged|objected|say|answer|ask|reply|"
    r"cry|add|return|demand|demanded|enquired|inquired)\b"
    r"|\b(?:said|answered|replied|asked|cried|exclaimed|rejoined)\s+(?:I|we)\b",
    re.IGNORECASE,
)


def extract_first_person_anchors(
    segments: list[dict],
    narrator_name: str,
) -> dict[int, str]:
    """Anchor dialogue that the narrator attributes to themselves.

    Same adjacency rules as the named anchors: the preceding dialogue is always
    taken, the following only when the tag ends on continuation punctuation.

    This is deliberately the *only* way the narrator becomes a speaker. Put into
    the attribution enum instead, a first-person narrator becomes a sink for
    everything unattributable: on PG 3296, "Augustine" collected 105 lines of
    which roughly seventy belonged to a personified abstraction, a quoted term or
    to his mother. A tag is evidence; being plausible is not.
    """
    if not narrator_name:
        return {}

    anchors: dict[int, str] = {}
    for i, seg in enumerate(segments):
        # Its own gate rather than _is_attribution_narration, which wants a
        # sentence LEADING with a speech verb. A first-person tag often puts the
        # verb further in — "I was wont to ask them", "I could only answer" —
        # and that path is tuned for the named anchors it serves.
        if seg.get("type") != "narration":
            continue
        text = seg.get("text", "")
        if len(text.split()) > 20:
            continue
        sentences = _split_sentences(text)

        if (i > 0 and segments[i - 1].get("type") == "dialogue"
                and FIRST_PERSON_TAG_RE.search(sentences[0])):
            anchors[i - 1] = narrator_name

        if (i < len(segments) - 1
                and segments[i + 1].get("type") == "dialogue"
                and ends_open(text)
                and FIRST_PERSON_TAG_RE.search(sentences[-1])):
            anchors[i + 1] = narrator_name

    return anchors


def _tag_speaker(sentence: str, alias_map: dict[str, str]) -> str | None:
    """Resolve an attribution-tag sentence to a speaker name.

    The name adjacent to the speech verb is the speaker — "said Lucy, who had
    been further saddened by the Signora's unexpected accent." attributes to
    Lucy; Signora is merely mentioned. Only when no name sits next to the verb
    does the whole sentence get scanned, and then only an unambiguous single
    mention counts; with several characters named, guessing (e.g. by longest
    alias) is worse than deferring to the LLM tier, so return None.
    """
    m = _TAG_NAME_RE.search(sentence)
    if m:
        name = m.group(1).strip()
        return alias_map.get(name.lower(), name)
    # Subject-first order ("Miss Bartlett continued;"). Sentence-initial
    # capitals also catch pronouns ("She said") and determiners ("The girls
    # cried"), so only a name the alias map recognizes counts here.
    m = _NAME_TAG_RE.search(sentence)
    if m:
        canonical = alias_map.get(m.group(1).strip().lower())
        if canonical:
            return canonical
    # A lone mention counts only near the verb: "said the Signora," names her,
    # but "he looked for a moment at Elizabeth, till catching her eye, he
    # withdrew his own and coldly said," names the person looked at, and that
    # sentence anchored Darcy's line to Elizabeth when the whole of it was
    # scanned. A name that far from the verb is someone in the scene, not the
    # subject of the verb.
    v = SPEECH_VERB_RE.search(sentence)
    if v is None:
        return None
    near = sentence[max(0, v.start() - _TAG_MENTION_CHARS_BEFORE):
                    v.end() + _TAG_MENTION_CHARS_AFTER]
    matches = _find_chars_in_text(near, alias_map)
    return matches[0] if len(matches) == 1 else None




# ── Chapter titles as spoken ──────────────────────────────────────────────────

# A bare numeral opening a title: "II. A MERRY CHRISTMAS.", "I. A SCANDAL IN
# BOHEMIA", "1. Loomings". The chapter's number is a field of its own, and a
# performer that announces "Chapter 2" and then the title said "Chapter two,
# two, A Merry Christmas" for every chapter of Little Women.
_BARE_NUMERAL_PREFIX_RE = re.compile(r"^\s*(?:[IVXLCDM]+|\d+)\.?[\s\u2014\u2013:-]+(?=\S)", re.IGNORECASE)


def spoken_title(title: str) -> str:
    """The title without a leading bare numeral. Labelled headings ("CHAPTER
    II.", "BOOK I", "Chapter 1. Marseilles") are left alone: the label says
    what the number is, and a performer may want "Book 1" over "Chapter 1"."""
    stripped = _BARE_NUMERAL_PREFIX_RE.sub("", title, count=1)
    return stripped.strip() if stripped.strip() else title.strip()


_HEADING_KEY_RE = re.compile(r"[\s/]+")


def _heading_key(text: str) -> str:
    # Punctuation goes: "II." joined to "A MERRY CHRISTMAS." must equal
    # "II. A MERRY CHRISTMAS.", and source line breaks arrive as " / ".
    return _HEADING_KEY_RE.sub(" ", re.sub(r"[.:;,]", "", text)).strip().casefold()


# Leading segments looked at for the printed heading. A part title can sit
# above it ("PART ONE" over "Chapter I The Bertolini").
HEADING_LOOKAHEAD = 4
HEADING_SKIP_MAX_WORDS = 6

HEADING_NOTE = "heading"


def mark_heading_segments(segments: list[dict], heading: str) -> int:
    """Note the segments that are the chapter's printed heading.

    The heading is in the text — chapters start at their heading line — and a
    two-line heading ("II." over "A MERRY CHRISTMAS.") is two narration
    segments there. A performer announcing the chapter itself needs to know
    which segments those are, so it does not read them a second time. Leading
    narration segments are consumed while they build up a prefix of the
    heading, and no further: PG 1661's "I. A SCANDAL IN BOHEMIA" is followed
    by a bare "I." that is a section of the story. Returns how many were
    marked; nothing is marked unless the whole heading was found.
    """
    target = _heading_key(heading)
    if not target:
        return 0
    acc = ""
    marked: list[int] = []
    for i, seg in enumerate(segments[:HEADING_LOOKAHEAD]):
        if seg.get("type") != "narration":
            break
        piece = _heading_key(seg.get("text", ""))
        cand = (acc + " " + piece).strip()
        if target.startswith(cand):
            marked.append(i)
            acc = cand
            if cand == target:
                break
        elif not acc and len(piece.split()) <= HEADING_SKIP_MAX_WORDS:
            continue       # a part title or the like, above the heading
        else:
            break
    if acc != target:
        return 0
    for i in marked:
        segments[i]["notes"] = HEADING_NOTE
    return len(marked)
