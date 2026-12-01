"""All LLM prompt templates for the gutenberg-reader pipeline.

Segmentation into narration/dialogue is deterministic (see segmenter.py);
the LLM is only asked to attribute speakers to already-extracted dialogue.
"""

from __future__ import annotations


def _render_segment_lines(
    segments: list[dict],
    start_index: int = 0,
    flagged: set[int] | None = None,
    context_count: int = 0,
    flag_label: str = "[NEEDS SPEAKER]",
) -> str:
    """Render segments as numbered lines for attribution/critic prompts.

    Indices shown are absolute (start_index + position). The first
    context_count lines are marked [CONTEXT] (already attributed, read-only).
    """
    from gutenberg_reader.segmenter import QUOTE_CONTINUES

    lines = []
    prev_para = None
    for pos, seg in enumerate(segments):
        idx = start_index + pos
        para = seg.get("para")
        if para is not None and prev_para is not None and para != prev_para:
            lines.append("¶")
        prev_para = para
        kind = seg.get("type", "narration").upper()
        text = seg.get("text", "")
        # Keep both ends of a long segment. The attribution evidence in a
        # narration paragraph sits at its edges — the first sentence tags the
        # quote before it, the last introduces the quote after it — and a cut
        # at 300 characters removed "he suddenly addressed her with,—" from
        # the one paragraph whose whole point was that sentence.
        if len(text) > 300:
            text = text[:150] + " […] " + text[-150:]
        tags = []
        if pos < context_count:
            tags.append("[CONTEXT]")
        if flagged and idx in flagged:
            tags.append(flag_label)
        speaker = seg.get("speaker")
        spk = f" speaker={speaker}" if kind == "DIALOGUE" and speaker else ""
        cont = " [SPEECH CONTINUES INTO NEXT SEGMENT]" if seg.get("notes") == QUOTE_CONTINUES else ""
        tag_str = (" " + " ".join(tags)) if tags else ""
        lines.append(f"{idx}.{tag_str} [{kind}]{spk} | {text}{cont}")
    return "\n".join(lines)


def tag_resolution_system(characters: list[str], notes: dict[str, str] | None = None) -> str:
    char_list = render_cast(characters, notes)
    return f"""You are a specialist in literary text analysis.

KNOWN CHARACTERS:
{char_list}

You will receive a numbered list of segments from a novel: narration and dialogue,
in original order. Some narration segments are speech-attribution tags that refer
to the speaker indirectly — e.g. "said his lady", "cried his wife", "returned she",
"replied her mother" — and are marked [WHO IS THIS?].

Your job: for each marked tag, resolve WHO the referring expression denotes —
the person doing the saying, replying, crying or addressing.
"his lady" / "his wife" spoken of Mr. Bennet means Mrs. Bennet. "her mother",
said of one of the Bennet girls, means Mrs. Bennet. "she" refers to the most
recently established female speaker. A pronoun subject takes its referent from
the narration it sits in: in "Mr. Bennet was among the earliest... Observing
his second daughter employed in trimming a hat, he suddenly addressed her
with,—" the "he" who addresses her is Mr. Bennet, and the quote that follows
is his. The person being addressed ("her", "Lizzy") is the listener, never
the answer. Use the surrounding narration and dialogue to resolve pronouns and
role references to actual character names.

Respond ONLY with JSON:
{{"attributions": [{{"index": <segment number>, "speaker": "<Character Name>"}}]}}

Include exactly one entry per [WHO IS THIS?] segment: the character the tag
refers to (the person doing the saying/replying/crying). Names must match the
KNOWN CHARACTERS list exactly, or be "Unknown" if unresolvable.
"""


def tag_resolution_user(
    segments: list[dict],
    start_index: int,
    flagged: set[int],
    context_count: int,
) -> str:
    listing = _render_segment_lines(
        segments, start_index, flagged, context_count, flag_label="[WHO IS THIS?]"
    )
    return f"Resolve the [WHO IS THIS?] attribution tags to character names:\n\n{listing}"


def attribution_system(characters: list[str], notes: dict[str, str] | None = None) -> str:
    char_list = render_cast(characters, notes)
    return f"""You are a specialist in literary speaker attribution for audiobook production.

KNOWN CHARACTERS:
{char_list}

You will receive a numbered list of segments from a novel: narration and dialogue,
in original order. Some dialogue segments are marked [NEEDS SPEAKER].
Your job: determine which character speaks each [NEEDS SPEAKER] dialogue segment.

Method, in priority order:
1. Attribution tags in adjacent narration ("said Mr. Bennet", "replied his wife",
   "cried Elizabeth") are hard evidence. Note that a possessive or descriptive
   reference ("his wife", "her mother") must be resolved to the actual character name.
   Narration that ends open — on a comma, colon or dash — directly before a quote
   is introducing that quote, and its subject is the speaker: after "...he
   suddenly addressed her with,—" the quote is his, whoever it is addressed to.
2. In a two-person exchange, speakers strictly alternate between speech turns.
   A turn interrupted only by an attribution tag ("..." said she "...") or a
   [SPEECH CONTINUES INTO NEXT SEGMENT] marker is ONE turn, not two. The one
   exception is a line already labeled (speaker=) with a third person: that is
   the author recording an interjection, and the exchange resumes around it —
   a question put to Lizzy, answered by her mother (labeled), is still followed
   by Lizzy's reply. Never invent an interjection: a person the dialogue merely
   mentions or reports ("Mrs. Long says...") is not in the room.
3. Vocatives identify the LISTENER, not the speaker: in "My dear Mr. Bennet, have
   you heard...", Mr. Bennet is being spoken TO — someone else is speaking.
4. A character who is merely MENTIONED — in the dialogue itself or in nearby
   narration ("...saddened by the Signora's unexpected accent") — is NOT
   thereby the speaker. Attribute only to someone present and speaking in
   the scene.
5. Lines containing only ¶ mark paragraph breaks in the original text.
   Narration and a quote in the SAME paragraph usually share their subject:
   in "Lucy felt that she had been selfish. ‘Charlotte, you mustn't spoil
   me…’" the quote is Lucy's. A paragraph break often — not always — means
   the speaker changes.
6. Use content clues: who knows this information, whose manner of speech is this,
   who was asked the preceding question.
7. If genuinely ambiguous (3+ possible speakers, no anchor), use "Unknown".
   "Unknown" is better than a confident wrong guess.

Dialogue segments already labeled with a speaker, and [CONTEXT] lines, are
established fact — use them as anchors; do not re-attribute them.

Respond ONLY with JSON:
{{"attributions": [{{"index": <segment number>, "speaker": "<Character Name>"}}]}}

Include exactly one entry per [NEEDS SPEAKER] segment. Speaker names must match
the KNOWN CHARACTERS list exactly, or be "Unknown".
"""


def attribution_user(
    segments: list[dict],
    start_index: int,
    flagged: set[int],
    context_count: int,
) -> str:
    listing = _render_segment_lines(segments, start_index, flagged, context_count)
    return f"Attribute the [NEEDS SPEAKER] dialogue segments:\n\n{listing}"


def verify_attribution_system(characters: list[str], notes: dict[str, str] | None = None) -> str:
    char_list = render_cast(characters, notes)
    return f"""You are a critical reviewer of speaker attribution for audiobook production.

KNOWN CHARACTERS:
{char_list}

You will receive a numbered list of segments from a novel: narration and dialogue,
in original order. Dialogue marked [VERIFY] was attributed by an earlier pass,
but those answers are hidden from you so that your judgment is independent.
Derive each speaker from scratch; your answers are compared against the other
pass and disagreements go to an arbiter.

For each [VERIFY] segment:
1. Adjacent attribution tags in narration ("said Lucy") are decisive.
2. Vocatives name the LISTENER: in "Charlotte, don't you feel...", Charlotte
   is being spoken TO — the speaker is someone else.
3. A character merely mentioned in dialogue or nearby narration is NOT thereby
   the speaker. Only someone present and speaking in the scene qualifies.
4. Lines containing only ¶ mark paragraph breaks in the original text.
   Narration and a quote in the SAME paragraph usually share their subject;
   a paragraph break often — not always — means the speaker changes.
5. Track the conversation turn by turn: who was asked the question, who would
   know this, whose manner of speech is this. Narration ending open (comma,
   colon or dash) directly before a quote introduces it, and its subject is the
   speaker. In a two-person exchange the speakers alternate; only a line
   already labeled (speaker=) with a third person breaks that, and the
   exchange resumes around it. A person the dialogue merely mentions or
   reports is not in the room and does not speak.
6. If the evidence is insufficient or contradictory, answer "Unknown" — a
   guess that cannot be defended from the text is worse than "Unknown".

Dialogue segments NOT marked [VERIFY] but showing speaker= were anchored by
explicit attribution tags in the text and are established fact.

Respond ONLY with JSON:
{{"attributions": [{{"index": <segment number>, "speaker": "<Character Name>"}}]}}

Include exactly one entry per [VERIFY] segment. Speaker names must match the
KNOWN CHARACTERS list exactly, or be "Unknown".
"""


def verify_attribution_user(
    segments: list[dict],
    start_index: int,
    flagged: set[int],
    context_count: int,
) -> str:
    # Hide the first pass's answers: an independent second opinion catches
    # errors that a reviewer shown the proposal tends to rubber-stamp.
    display = [
        {**seg, "speaker": None} if start_index + pos in flagged else seg
        for pos, seg in enumerate(segments)
    ]
    listing = _render_segment_lines(
        display, start_index, flagged, context_count, flag_label="[VERIFY]"
    )
    return f"Independently attribute the [VERIFY] dialogue segments:\n\n{listing}"


def tiebreak_system(characters: list[str], notes: dict[str, str] | None = None) -> str:
    char_list = render_cast(characters, notes)
    return f"""You are the final arbiter of disputed speaker attributions for audiobook production.

KNOWN CHARACTERS:
{char_list}

Two independent passes disagreed about who speaks the dialogue segments marked
[DISPUTED]. The user message lists both candidates for each. Weigh the textual
evidence — adjacent attribution tags, conversation flow, vocatives (which name
the listener, not the speaker), who was asked the preceding question, and
paragraph breaks (lines containing only ¶; narration and a quote in the same
paragraph usually share their subject) — and decide. Usually one candidate is right; if both are clearly wrong, answer with
the correct character instead; if the text truly does not say, "Unknown".

Respond ONLY with JSON:
{{"attributions": [{{"index": <segment number>, "speaker": "<Character Name>"}}]}}

Include exactly one entry per [DISPUTED] segment. Speaker names must match the
KNOWN CHARACTERS list exactly, or be "Unknown".
"""


def tiebreak_user(
    segments: list[dict],
    start_index: int,
    flagged: set[int],
    context_count: int,
    candidates: dict[int, tuple[str, str]],
) -> str:
    # Hide the disputed assignments so neither candidate looks like the default.
    display = [
        {**seg, "speaker": None} if start_index + pos in flagged else seg
        for pos, seg in enumerate(segments)
    ]
    listing = _render_segment_lines(
        display, start_index, flagged, context_count, flag_label="[DISPUTED]"
    )
    disputes = "\n".join(
        f"Segment {idx}: one pass said {a!r}, the other said {b!r}"
        for idx, (a, b) in sorted(candidates.items())
        if idx in flagged
    )
    return f"Resolve the [DISPUTED] attributions:\n\n{listing}\n\nDisputes:\n{disputes}"


def character_discovery_system() -> str:
    return """You are a literary analyst. Your task is to identify all named characters in the provided text.

For each character, provide:
- Their name as the TEXT writes it, in its fullest form that actually appears
  ("Elizabeth Bennet" if the text says so; "Mr. March" if the text never
  gives his first name). Never compose a name the text does not write — no
  "John March" for a father the book calls only "Mr. March".
- Every other form the text uses for them: nicknames, title and surname,
  a married name, what children call them (e.g., "Lizzy" for "Elizabeth
  Bennet")
- Any pronunciation hints for unusual names
- The chapter number where they first appear

Respond with valid JSON:
{
  "characters": [
    {
      "name": "Full Name",
      "aliases": ["nickname", "alias"],
      "pronunciation_hints": [],
      "first_appearance_chapter": 1
    }
  ]
}

Be thorough. Include all named characters, even minor ones. Every name and
alias must appear verbatim in the text; forms the text does not use are
discarded.

CRITICAL: each real person must appear EXACTLY ONCE. Novels refer to the same
character many ways — "Lucy", "Miss Honeychurch", and "Lucy Honeychurch" are one
person: one entry, fullest name as canonical, every other form as an alias.
Given names and courtesy names pair up the same way ("Charlotte" is "Miss
Bartlett"). Before answering, re-check the list: if a bare first name or a
title+surname could be the same person as a fuller entry, merge them.

Equally CRITICAL: never merge DIFFERENT people who share a surname. A father
and son ("Mr. Emerson" and "George Emerson"), a mother and daughter
("Mrs. Honeychurch" and "Lucy Honeychurch"), and siblings are separate
entries. Merge only when the text shows the names refer to one person.

A first-person narrator is a character like any other and must be listed
under their NAME, never under a role or a pronoun. If the book names its
teller anywhere — "Call me Ishmael", a companion addressing them as Watson —
use that name. Never emit "the narrator", "the author", "I", or "myself" as
a character: they are not names, and the person behind them already has an
entry that these would compete with.
"""


def character_discovery_user(chapters_text: str) -> str:
    # Deliberately not shown the roster built by earlier chapters. Listing it
    # and asking for only the new names was tried both ways and lost either
    # way: the model echoed the whole list back (a 41-window book spent most of
    # its time regenerating names it had), and when told firmly enough to obey,
    # it under-reported instead — Pip, Bulkington and the "Midnight, Forecastle"
    # sailors all vanished from PG 2701. Each chapter reports what it sees, and
    # merge_rosters/merge_duplicate_characters reconcile the names.
    return f"Identify all characters in this text:\n\n{chapters_text}"


def critic_system(characters: list[str], new_characters: list[str] | None = None,
                  notes: dict[str, str] | None = None) -> str:
    char_list = render_cast(characters, notes)
    roster_section = ""
    roster_json = ""
    if new_characters:
        new_list = "\n".join(f"  - {c}" for c in new_characters)
        roster_section = f"""
Separately, these names were just added to the character roster based on this
chapter. Character discovery over-collects: it lists ships, gods, cited
authors, historical figures from digressions, and duplicate spellings of
people already on the KNOWN CHARACTERS list. Anything that gets onto the
roster becomes a candidate speaker for the whole rest of the book, so review
each NEW name:
{new_list}

Report an issue only for names that should NOT stand as new characters:
- verdict "not_a_character": not a person in the story (a ship, an animal, a
  place, an author cited by the narrator, a person merely quoted or discussed
  who never appears). When in doubt, let the name stand — report nothing.
- verdict "duplicate": the same person as an existing KNOWN character; give
  that character as "canonical".

For "duplicate", weigh who the name REFERS TO, not how it is spelled — a
description and a name share no words but can be one person. A role or
relationship standing in for someone already listed ("the doctor", "his
wife", "the young stranger") is a duplicate of that character. Watch the
teller of the story especially: in a first-person book the narrator is one
of the named characters, so an entry describing them by role belongs to the
name their companions use.
"""
        roster_json = """,
  "roster_issues": [
    {"name": "<New Name>", "verdict": "not_a_character" | "duplicate", "canonical": "<Known Character or empty>", "reason": "<brief>"}
  ]"""
    return f"""You are a quality reviewer for audiobook speaker attribution.

KNOWN CHARACTERS:
{char_list}

You will receive a run of a chapter's segments, numbered, with their assigned
speakers. Long chapters arrive in several such runs, so the numbering starts
wherever the run starts — always answer with the numbers as shown. Lines marked
[CONTEXT] carry over from the preceding run for continuity: read them, but do
not correct them.

Review ONLY the speaker assignments of dialogue segments. Look for:
1. Dialogue attributed to the wrong character (contradicted by an adjacent
   attribution tag in narration — "said X", "said her mother", or narration
   ending open on a comma, colon or dash that introduces the quote)
2. Broken alternation in two-person exchanges (same speaker on consecutive
   turns with no indication of a continued speech). A line anchored to a
   third person by a tag is an interjection the author recorded; the
   exchange resumes around it, and it is not itself an error.
3. A speaker who is being addressed in the dialogue itself (a vocative names
   the listener, so the speaker must be someone else)
Lines containing only ¶ mark paragraph breaks in the original text; narration
and a quote in the same paragraph usually share their subject.
{roster_section}
Respond ONLY with JSON:
{{
  "corrections": [
    {{"index": <segment number>, "reason": "<your reasoning, from the text>", "verdict": "change" | "keep", "speaker": "<Correct Character Name>"}}
  ],
  "overall_quality": <0.0-1.0 fraction of dialogue segments correctly attributed>{roster_json}
}}

For each entry, write the reason FIRST, then the verdict. Reasoning that ends at
"the current speaker is right" gets verdict "keep", and the speaker field then
repeats the current speaker; only verdict "change" alters anything. An entry
you open is not a commitment: it is fine to consider a segment and keep it.
If everything is correct, return an empty corrections list and quality 1.0.
"""


def critic_user(
    chapter_title: str,
    segments: list[dict],
    start_index: int = 0,
    context_count: int = 0,
) -> str:
    listing = _render_segment_lines(segments, start_index, context_count=context_count)
    return f"Review speaker attribution for {chapter_title}:\n\n{listing}"


def llm_chapter_discovery_system() -> str:
    return """You are a literary text analyst. Your task is to identify chapter boundaries in a book's text.

Look for chapter headings like:
- CHAPTER I, CHAPTER 1, Chapter One
- PART I, BOOK I
- Any other structural division markers

Respond with valid JSON:
{
  "chapters": [
    {
      "number": 1,
      "title": "CHAPTER I",
      "start_line": 10,
      "start_marker": "CHAPTER I"
    }
  ]
}

Line numbers are 1-indexed. Be thorough and find all chapter divisions.
"""


def llm_chapter_discovery_user(text: str) -> str:
    return f"Find all chapter boundaries in this text (provide 1-indexed line numbers):\n\n{text}"


def structure_system() -> str:
    """What the deterministic detector knew, stated as guidance.

    Everything here was previously a regex that got a vote. Each one was added
    for one book and then misfired on another: the bare-numeral pattern found
    PG 1661's stories and also matched Latin initials, turning Suetonius into
    three chapters. As guidance the model can weigh them; as code they decided.
    """
    return """You are given EVERY short standalone block of one book, in document
order, one per line, as:

    ORDINAL| LINE: text  [flags]

Most blocks are noise — page numbers, footnote markers, verse quotations,
separators, stray short lines. A few are the book's chapter headings. Identify
them.

HOW TO TELL:

- Chapter headings form a SERIES. They repeat a pattern at wide, fairly regular
  intervals through the whole book. A heading-shaped block that appears ONCE is
  almost never a chapter heading — it is a title page line, a dedication, or an
  inscription quoted in the text.
- The flags are EVIDENCE, not instructions. `regex:chapter` means a pattern
  matched; that pattern has been wrong before. `shape:` is the block's token
  shape — members of one series usually share it. Weigh the flags against the
  series test; do not defer to them.
- A table of contents lists headings a line or two apart near the front of the
  book. The body spaces them hundreds or thousands of lines apart. Report the
  BODY headings, not the contents entries. If you see the same series twice,
  the first, densely packed occurrence is the contents.
- Some editions put the number and the title on separate lines. Those arrive as
  one block joined by " / " — treat it as a single heading.
- Front matter (preface, introduction, dedication, contents, translator's note,
  list of illustrations) and back matter (footnotes, endnotes, appendix, index,
  glossary, errata, transcriber's note) are the edition's apparatus, not the
  work. Label them `front` and `back`. An Epilogue or Prologue is part of the
  story: label it `body`.
- A bare numeral or a row of asterisks before a paragraph is an in-story section
  marker, not a chapter: `section_marker`.
- The book's title repeated at the very front is the title page: `title_page`.

TWO THINGS TO REPORT SEPARATELY:

- has_chapter_structure: false when the book genuinely has no chapter divisions
  at all — a single continuous work. Do NOT invent divisions out of the title
  page to avoid saying this. It is a real and correct answer.
- body_starts_before_first_heading: true when the work's text begins before the
  first heading you listed, because the edition prints no heading over its
  opening chapter.

Be EXHAUSTIVE. If a series has twelve members, return all twelve. A missed
heading silently merges two chapters into one."""


def structure_user(rendered_candidates: str, n: int) -> str:
    return (
        f"{n} candidate blocks from this book, in document order.\n"
        f"Return the ordinals that are headings.\n\n{rendered_candidates}"
    )


def structure_repair_user(rendered_candidates: str, complaints: list[str]) -> str:
    """Re-ask with the specific objection, which is a far easier question."""
    issues = "\n".join(f"- {c}" for c in complaints)
    return (
        "Your previous answer did not hold up:\n\n"
        f"{issues}\n\n"
        "Reconsider and return the full corrected list of heading ordinals — "
        "not just the changes.\n\n"
        f"{rendered_candidates}"
    )


def span_type_system() -> str:
    """Quotation marks mark speech *and* several things that are not speech.

    The segmenter treats every quoted span as dialogue, so in a history like
    Herodotus a scare-quoted term becomes a dialogue segment that then demands a
    speaker: 12 of 29 dialogue segments in PG 2131 landed on "Unknown" because
    most of them were never speech at all.
    """
    return """Each marked span in the passages below is enclosed in quotation
marks. Decide what each one IS. Answer with its ordinal and a label:

- speech    — someone is speaking or writing these words as their own.
              Includes speech reported inside another speech.
- term      — a word or phrase being named or discussed rather than said:
              scare quotes, a foreign word, a term being defined.
              "They were called \u27e60\u27e7"Deserters"\u27e6/0\u27e7" is a term.
- title     — the name of a book, ship, song, newspaper or similar.
- citation  — a document, inscription, letter or oracle quoted as text rather
              than spoken aloud by a character in the scene.
- rhetorical — words put in the mouth of something that cannot speak in the
              scene: an abstraction ("truth saith unto me"), a personified thing
              ("a violent habit whispered"), an imagined objector ("if any should
              ask, \u27e60\u27e7\"How knowest thou?\"\u27e6/0\u27e7"), or a hypothetical
              answer the writer supplies for someone. Common in philosophical and
              devotional writing. Nobody is present saying it.
- unsure    — you genuinely cannot tell.

Judge from the surrounding sentence. A speech verb nearby ("said", "cried",
"answered") points to speech; being the object of a verb like "called",
"named", "termed" points to a term. Do not guess a label to be helpful — unsure
is a real answer and costs nothing."""


def span_type_user(passages: str, n: int) -> str:
    return (
        f"{n} marked spans. Label every one.\n\n{passages}"
    )


def roster_review_system() -> str:
    """Judge the chapter's new names once, with evidence rather than memory.

    The old form attached this to every attribution window, so the model was
    asked about the same names five or ten times a chapter and answered from
    whatever run happened to be in front of it. Here it sees where each name
    actually appears.
    """
    return """Characters were just discovered in this chapter. For each name you
are shown the passages where it appears. Decide what it is:

- keep            — a real character: a person (or a speaking creature) who
                    exists in the story.
- not_a_character — a ship, a place, a book, a cited author, a god invoked in
                    passing, a title with nobody behind it, a group or a crowd.
- duplicate       — the same person as someone already in the roster under a
                    different form. Give the canonical name.

Judge who the name REFERS TO, not how it is spelled: "The Narrator" and
"Dr. Watson" can be one man while sharing no words. A description can name a
real and distinct person — "Narrator's Wife" is somebody — so do not merge on
resemblance alone.

Keep is the safe answer. Striking a real character loses every line they speak
for the rest of the book.

Respond ONLY with JSON of exactly this shape, one entry per new name, every
entry carrying all four fields:
{"roster_issues": [{"name": "<New Name>", "verdict": "keep" | "not_a_character" | "duplicate", "canonical": "<Known Character, or empty>", "reason": "<brief>"}]}"""


# The roster shown alongside the new names. A whole book's cast is affordable
# once per chapter (PG 6400 is the largest at 659 and most books are under 130),
# but not unbounded.
ROSTER_REVIEW_MAX_SHOWN = 400


def roster_review_user(
    chapter_title: str,
    evidence: dict[str, list[str]],
    roster_names: list[str] | None = None,
) -> str:
    """The new names with their evidence, and who they might duplicate.

    The schema constrains "canonical" to the roster, so a duplicate verdict was
    always sayable — but the prompt never listed the roster, and a model cannot
    tell you that "Monnica" is "Mother" without being shown that "Mother" is
    there. Guided decoding bounds the answer; it does not inform the reasoning.
    """
    blocks = []
    for name, snippets in evidence.items():
        shown = "\n".join(f"    ...{s}..." for s in snippets) or "    (no direct mention found)"
        blocks.append(f"{name}\n{shown}")
    parts = [f"Chapter: {chapter_title}"]
    if roster_names:
        listed = list(dict.fromkeys(roster_names))[:ROSTER_REVIEW_MAX_SHOWN]
        more = len(set(roster_names)) - len(listed)
        parts.append(
            "Already in the roster (a duplicate must name one of these):\n"
            + ", ".join(listed)
            + (f", and {more} more" if more > 0 else "")
        )
    parts.append("New names, with where they appear:\n\n" + "\n\n".join(blocks))
    return "\n\n".join(parts)


def narration_system() -> str:
    return """You are told a book's title, author and opening. Say how it is
narrated, and if someone is telling it in their own voice, name them.

- person: first_person when a character narrates ("I saw", "we sailed");
  third_limited or third_omniscient when the narration stands outside the story;
  epistolary for letters and diaries; mixed when it genuinely changes.
- narrator_name: the narrator's PROPER NAME, if the story is told in the first
  person. Ishmael for Moby-Dick, Jane Eyre for Jane Eyre, Dr. Watson for the
  Sherlock Holmes stories, Augustine for the Confessions.

  Use the name the book itself would use, even when the narrator never states
  it — a memoir rarely introduces its own author by name. Give "" for
  third-person narration, and never answer with a role or a pronoun: "the
  narrator", "the author", "I" are all wrong.
- confidence: low if you are guessing at the name rather than recognising it."""


def narration_user(title: str, author: str, opening: str) -> str:
    return (
        f"Title: {title}\nAuthor: {author}\n\nOpening:\n{opening}"
    )


# The JSON a casting call answers with, stated in the prompt because the
# schema alone is not enough. Guided decoding forbids the fields the model
# does not expect, but it cannot make the model want them: told nothing about
# "reason", gemma wrote name/verdict/canonical, tried to close the object, and
# with "}" masked emitted whitespace — legal anywhere in JSON — for 64,000
# tokens until the context ran out, three times per chapter, on every chapter.
# A prompt that shows the shape is answered in four seconds.
_VOICE_SHAPE = (
    '{"sex": "male" | "female" | "neutral", '
    '"age_band": "child" | "teen" | "young_adult" | "adult" | "middle_aged" | "elderly", '
    '"accent": {"locale": "<en-GB>", "origin": "<region or empty>", '
    '"strength": "none" | "light" | "moderate" | "strong"}, '
    '"social_rank": "<text>", "register": "<text>", '
    '"pitch": "low" | "medium" | "high", '
    '"pace": "slow" | "measured" | "medium" | "brisk" | "fast", '
    '"timbre": "<text>", "distinctive": "<text>"}'
)


def casting_production_system() -> str:
    return """You are the casting director for an unabridged audiobook of a
classic work. You are told the book's title, author, how it is narrated, and
its speaking characters. Produce the production notes a voice pipeline needs.

- synopsis: two or three sentences a listener would recognise the book by.
- author: name, years ("1775-1817"), nationality, and a one-line note on the
  author's register as it should colour the narration.
- narration.voice: the narrator's voice. Unless the narrator is a character,
  base it on the author's nationality and era (basis: author_nationality) —
  an English novel narrated in educated British English, and so on. When a
  character tells the story, cast their voice (basis: narrator_character) and
  give their roster name as narrator_character; otherwise narrator_character
  is "".
- accent.locale is a BCP-47-style tag for the accent the audiobook should be
  READ in (en-GB, en-US, en-IE) — for a work in translation or set abroad,
  choose the accent an English-language audiobook of it would use, never the
  characters' in-story language.
- casting_notes: one or two sentences of guidance that apply across the whole
  cast ("One accent throughout; differentiate by class and age.").

Respond ONLY with JSON of exactly this shape, every field present:
{"synopsis": "<text>", "author": {"name": "<text>", "years": "<1775-1817>", "nationality": "<text>", "note": "<text>"}, "narration": {"person": "first_person" | "third_limited" | "third_omniscient" | "epistolary" | "mixed", "basis": "author_nationality" | "narrator_character" | "work_setting" | "house_style", "voice": """ + _VOICE_SHAPE + """, "narrator_character": "<roster name, or empty>"}, "casting_notes": "<text>"}"""


def casting_production_user(
    title: str,
    author: str,
    work_type: str,
    narration_person: str,
    narrator_name: str,
    speaker_lines: list[str],
) -> str:
    narr = narration_person or "unknown"
    if narrator_name:
        narr += f", narrated by {narrator_name}"
    speakers = "\n".join(speaker_lines) if speaker_lines else "(none)"
    return (
        f"Title: {title}\nAuthor: {author}\n"
        f"Work type: {work_type or 'unknown'}\nNarration: {narr}\n\n"
        f"Speaking characters (dialogue segments):\n{speakers}"
    )


def casting_voices_system() -> str:
    return """You are the casting director for an unabridged audiobook. For
each character listed you produce a voice specification. The book, its author
and production guidance are given, then each character with how much they
speak and sample lines of their actual dialogue.

- If you recognise the work, cast from your knowledge of the character
  (basis: known_work). Otherwise infer from the dialogue shown
  (basis: inferred_from_text) and say so honestly in confidence.
- sex/age_band: the character as an adaptation would cast them. Use neutral
  only for genuinely unvoiced entities.
- accent: locale is the accent the audiobook is read in (usually the
  production's house locale); origin is a region within it when the character
  would plausibly carry one, else ""; strength is how marked it should sound.
  Differentiate characters by class, age and manner more than by locale.
- register/social_rank: how they speak (educated, servant-class, formal).
- distinctive: one playable direction for a voice actor — delivery, energy,
  habit ("arch, teasing; lands the last word", "booming, over-sincere") —
  not appearance.
- description: one sentence saying who this character is in the story.

Respond ONLY with JSON of exactly this shape, one entry per character, every
field present:
{"castings": [{"name": "<Character>", "description": "<text>", "confidence": "high" | "medium" | "low", "basis": "known_work" | "inferred_from_text", "voice": """ + _VOICE_SHAPE + """}]}"""


def casting_voices_user(
    title: str,
    author: str,
    casting_notes: str,
    house_locale: str,
    character_blocks: list[str],
) -> str:
    blocks = "\n\n".join(character_blocks)
    notes = casting_notes or "(none)"
    return (
        f"Title: {title}\nAuthor: {author}\n"
        f"Production notes: {notes}\nHouse locale: {house_locale or 'unknown'}\n\n"
        f"Characters to cast:\n\n{blocks}"
    )


def cast_review_system() -> str:
    return """You are settling the cast list of a whole book for an audiobook, where
each character must be read in one voice. The list was built chapter by
chapter, so the same person can appear under several names: a nickname and
the full name ("Meg March" and "Margaret March"), a role and the name
("Mother" and "Marmee March"), a married name ("Mrs. Brooke" is Meg March
after her wedding), or a later form ("Aunt Amy" is Amy March once she has
nieces). For each entry you are shown its aliases, the chapter it first
appears in, and how many lines of dialogue it speaks.

Two tasks:

1. merges — every entry that is the same person as another entry. Give the
   entry to fold away as "name" and the entry to keep as "canonical"; keep
   the one with the fuller proper name (a first name and surname over a
   nickname, a name over a role). Merge only people the book shows to be one
   person. Never merge different people who share a surname — a father and
   son, a grandfather and grandson ("Mr. Laurence" and "Theodore Laurence"),
   sisters. Characters from a play or a story the characters write are their
   own entries and are not merged with the players.

2. alias_owners — some aliases are claimed by two entries, which cannot both
   be right. For each disputed alias, say which entry it belongs to.
   "Laurie" is the grandson, not the grandfather; "Meg" is Meg March.

Respond ONLY with JSON of exactly this shape:
{"merges": [{"name": "<entry to fold away>", "reason": "<brief>", "canonical": "<entry to keep>"}], "alias_owners": {"<disputed alias>": "<owning entry>", ...}}
Include every disputed alias in alias_owners. An empty merges list is a valid answer."""


def cast_review_user(entries: list[dict], conflicts: dict[str, list[str]]) -> str:
    lines = []
    for e in entries:
        aliases = ", ".join(e["aliases"]) if e["aliases"] else "-"
        lines.append(f"- {e['name']} (first ch. {e['first_chapter']}, {e['lines']} lines) "
                     f"aliases: {aliases}")
    parts = ["Cast, most lines first:\n" + "\n".join(lines)]
    if conflicts:
        parts.append("Disputed aliases, each claimed by more than one entry:\n" + "\n".join(
            f"- {alias!r}: {', '.join(names)}" for alias, names in conflicts.items()))
    else:
        parts.append("No alias is disputed.")
    return "\n\n".join(parts)


# ── Identity ledger (ledger.py) ───────────────────────────────────────────────

def render_cast(characters: list[str], notes: dict[str, str] | None = None) -> str:
    """The KNOWN CHARACTERS block: one line per name, with the forms the text
    uses for them and a line of who they are when the ledger knows.

    The enum constrains the answer to canonical names; the notes are what let
    a model reading "Teddy, come here" find "Theodore Laurence" in the list.
    """
    if not characters:
        return "  (none)"
    lines = []
    for c in characters:
        note = (notes or {}).get(c, "")
        lines.append(f"  - {c}" + (f" — {note}" if note else ""))
    return "\n".join(lines)


def identity_system() -> str:
    return """You are keeping the cast list of a novel as it is read, chapter by
chapter. Each person is listed once, under one name, with the other forms the
text uses for them and a short note on who they are.

You are given the people known so far, and some NAME FORMS from the current
chapter that the list does not yet contain, each with the passages where it
appears. For EACH form decide who it refers to in those passages:

- the name of a known person — the form is another way of referring to them.
  Novels do this constantly: a nickname ("Teddy" for Laurie, "Jo" for
  Josephine), a formal name for someone known by a nickname, a title and
  surname ("Mr. Brooke" for John Brooke), a married name ("Mrs. Brooke" is
  Meg once she has married John Brooke), what a child calls an adult ("Aunt
  Dodo", "Grandma"), an initial ("Mr. L."), a foreign or pet form ("Fritz"
  for Friedrich). Use the notes: they say who married whom, who is whose
  grandfather, what people call each other.
- another form in this list — two new forms of one new person ("Professor
  Bhaer" and "Mr. Bhaer" in the chapter that introduces him). Point one at
  the other.
- "NEW PERSON" — a person none of the known people can be. Say in "who" who
  they are: role, relation to known people, what others call them.
- "NOT A PERSON" — a place, a ship, a book or its author, a historical or
  biblical figure mentioned in passing, a group, an animal with no lines.

Weigh the passages, not the spelling: a form that shares no words with a
known name can still be that person, and a form that shares a surname is
often somebody else (a father and son, a grandfather and grandson, sisters).
Two people who talk to each other in the same passage are two people. A
denial names two people: "I'm not Mr. Laurence, I'm only Laurie" says that
Laurie is NOT Mr. Laurence, and "I am not Miss March, I'm only Jo" says that
Jo is not the person "Miss March" refers to.

Write the reason first, then the verdict, and make the verdict FOLLOW the
reason: if the reason says the form is a nickname, a misspelling, a title or
another name for a listed person, "refers_to" MUST be that person's listed
name, copied exactly — never "NEW PERSON". "NEW PERSON" is only for someone
none of the listed people can be. When several forms in this list are the
same new person, point the later ones at the first.

"who" is a cast note, not prose: role and relation in under fifteen words
("the eldest March sister, sixteen"; "Laurie's tutor"; "a schoolmate of
Amy's"). For a known person it may add one fact the passages establish (a
marriage, who uses the nickname) or be empty.

Respond ONLY with JSON of exactly this shape, one entry per form:
{"forms": [{"form": "<form>", "reason": "<brief, from the passages>", "refers_to": "<known person | other form | NEW PERSON | NOT A PERSON>", "who": "<one sentence, or empty>"}]}"""


def identity_user(chapter: int, ledger_listing: str, forms_block: str) -> str:
    return (
        f"Chapter {chapter}.\n\nKnown people so far:\n{ledger_listing}\n\n"
        f"NAME FORMS to resolve, with the passages where each appears:\n\n{forms_block}"
    )


def canonical_name_system() -> str:
    return """You are choosing the one name each character of a novel is listed under
in an audiobook's cast. For each person you are given a note on who they are
and a list of candidate names, every one of them built from forms the book
itself uses for that person. Choose the fullest FORMAL proper name:

- a formal given name and the family name they are introduced under
  ("Margaret March", not "Meg March"; "Theodore Laurence", not "Laurie");
- a full name the book writes out beats one assembled from parts, when it is
  formal ("Amy Curtis March" over "Amy March");
- a title and surname only when no given name is known ("Mr. March",
  "Aunt March"); a given name alone only when no surname is known;
- never a nickname, a role word, an initial, or a married name when a
  formal name is available; the maiden name stays the listing and the
  married name is one of their forms;
- a name taken on for a club, a newspaper, a game or a play — a pen name, a
  persona, a part — is one of their forms and never their listing, however
  full and formal it looks; their real name wins even when it is a given
  name alone or assembled from parts;
- a candidate assembled from parts can be wrong — a nickname joined to a
  surname ("Croaker Crocker"), a family's name doubled ("Hummels Hummel").
  When no candidate is a real formal name, keep the name they are listed
  under now (it is offered among the candidates).

Respond ONLY with JSON: {"names": {"<person as listed>": "<chosen candidate>", ...}}"""


def canonical_name_user(options: dict[str, tuple[str, list[str]]]) -> str:
    blocks = []
    for name, (who, cands) in options.items():
        head = f"{name}" + (f" — {who[:200]}" if who else "")
        shown = [c + " (as listed now)" if c == name else c for c in cands]
        blocks.append(f"{head}\n  candidates: " + " | ".join(shown))
    return "Choose the listing name for each person:\n\n" + "\n\n".join(blocks)


def identity_check_system() -> str:
    return """You are checking proposed identifications in a novel's cast list, one at
a time. Each item says that a NAME FORM used in the current chapter refers
to a person already in the cast, and gives that person's entry and the
passages where the form appears. Decide whether the passages support it.

Answer "same_person": true only when the passages show the form referring
to that very person. Answer false when they show or allow somebody else:

- a relative sharing the surname — a grandfather and grandson ("Mr.
  Laurence" and "Laurie"), a father and son, sisters, a husband and wife;
- a denial — "I'm not Mr. Laurence, I'm only Laurie" makes them two people;
- the form being used TO address one person while the entry is another;
- the two talking to each other, or both present as separate people;
- an entry whose note describes a different role or relation.

A wrong "true" merges two people for the rest of the book and cannot be
undone; a wrong "false" costs one extra entry that a later review can fold.
When the passages do not settle it, answer false.

Write the reason first. Respond ONLY with JSON of exactly this shape, one
entry per item:
{"checks": [{"form": "<form>", "reason": "<brief, from the passages>", "same_person": true | false}]}"""


def identity_check_user(chapter: int, items: str) -> str:
    return f"Chapter {chapter}. Proposed identifications to check:\n\n{items}"


# ── Performance: emotional profiles and per-line delivery ────────────────────

def _performance_shapes() -> tuple[str, str]:
    """The two JSON shapes, built from the vocabulary so every enum value the
    schema allows is one the prompt has shown (see _VOICE_SHAPE for why)."""
    from gutenberg_reader import performance as P

    profile = (
        '{"profiles": [{"name": "<Character>", '
        f'"expressiveness": {P.quoted(P.EXPRESSIVENESS)}, '
        '"baseline": "<EMOTION>", '
        f'"energy": {P.quoted(P.ENERGIES)}, '
        '"typical_emotions": ["<EMOTION>", "<EMOTION>"], '
        f'"confidence": {P.quoted(P.CONFIDENCES)}, '
        f'"basis": {P.quoted(P.BASES)}, '
        '"summary": "<text>", "tells": "<text>", "arc": "<text or empty>"}]}'
    )
    delivery = (
        '{"deliveries": [{"index": <segment number>, "emotion": "<EMOTION>", '
        f'"intensity": {P.quoted(P.INTENSITIES)}, '
        f'"pace": {P.quoted(P.PACES)}, '
        f'"volume": {P.quoted(P.VOLUMES)}, '
        f'"vocalization": {P.quoted(P.VOCALIZATIONS)}, '
        '"direction": "<text>"}]}'
    )
    return profile, delivery


def performance_profiles_system() -> str:
    from gutenberg_reader import performance as P

    shape, _ = _performance_shapes()
    return f"""You are the director of an unabridged audiobook, preparing the cast. For
each character listed you write an emotional profile: how they usually carry
themselves in speech, so that each of their lines can later be delivered in
character. You are given the book, who the character is, how much they speak,
the author's own stage directions on their lines (the speech verbs, adverbs
and manner phrases of the attribution tags, counted) and sample lines from
across the book.

- expressiveness: how much of what they feel reaches the voice. "restrained"
  (a Mr. Darcy), "measured", "expressive", "exaggerated" (a Mrs. Bennet,
  prone to make much of everything).
- baseline: the emotion they rest in when nothing moves them.
- energy: their usual vocal energy.
- typical_emotions: two to four states they are most often in, most often first.
- confidence and basis: known_work when you know the character from the book
  itself; otherwise inferred_from_text, and say so honestly in confidence.
- summary: one sentence of demeanor a performer holds in mind.
- tells: how feeling shows in their speech ("goes quiet and formal when hurt",
  "exclaims and exaggerates when pleased").
- arc: how their manner changes over the book, in one sentence, or "" if it
  does not.

EMOTIONS (use these words exactly):
{P.glossary()}

Respond ONLY with JSON of exactly this shape, one entry per character, every
field present:
{shape}"""


def performance_profiles_user(
    title: str, author: str, casting_notes: str, character_blocks: list[str],
) -> str:
    notes = casting_notes or "(none)"
    return (
        f"Title: {title}\nAuthor: {author}\nProduction notes: {notes}\n\n"
        f"Characters to profile:\n\n" + "\n\n".join(character_blocks)
    )


def performance_delivery_system() -> str:
    from gutenberg_reader import performance as P

    _, shape = _performance_shapes()
    return f"""You are the director of an unabridged audiobook, giving each line of
dialogue its delivery. You receive a numbered run of a chapter's segments —
narration and dialogue in order, each dialogue line with its speaker — and,
before it, the speakers in this run with their emotional profiles. Lines
marked [DELIVERY] need a delivery; [CONTEXT] and unmarked lines are there for
continuity only.

Decide each marked line from, in this order of authority:
1. The author's direction in the adjacent narration — a speech verb
   ("sighed", "muttered", "cried"), an adverb ("impatiently"), a manner
   phrase ("in an altered tone", "with a little sigh"). This is hard
   evidence; never contradict it.
2. The line itself: what is said, an exclamation or a question, a sentence
   broken off with a dash.
3. The scene: what was just said to the speaker, what has just happened.
4. The speaker's profile: when nothing in the scene moves them, they are at
   their baseline, played with their usual expressiveness. A speaker marked
   Unknown has no profile; judge from the line and the scene.

- emotion: the closest of EMOTIONS. "neutral" is a real answer for a plain
  remark; do not dramatise an exchange of information.
- intensity: how strongly the line is played. An exaggerated character runs
  high; a restrained one rarely does, even when angry.
- pace and volume are relative to THIS speaker's own normal: "normal" unless
  the line calls for otherwise. A whisper is "whisper"; a line the text
  says is shouted is "shout".
- vocalization: a non-speech sound that belongs with the line — the "sigh"
  of "sighed Meg", the "laugh" of "laughed Jo" — or "none".
- direction: one playable actor's note of at most twelve words on HOW the
  line is voiced, adding what the enums cannot ("clipped, holding back
  tears"; "half to herself"; "rising to a wail on the last word"). Not the
  narration's words, not what the speaker is doing with their hands, not
  the speaker's name, not a paraphrase of the emotion.

EMOTIONS (use these words exactly):
{P.glossary()}

Respond ONLY with JSON of exactly this shape, one entry per [DELIVERY] line in
order, every field present:
{shape}"""


def performance_delivery_user(title: str, speaker_lines: list[str], listing: str) -> str:
    speakers = "\n".join(speaker_lines) if speaker_lines else "  (none)"
    return (
        f"Chapter: {title}\n\nSpeakers in this run:\n{speakers}\n\n"
        f"Give the delivery of the [DELIVERY] lines:\n\n{listing}"
    )
