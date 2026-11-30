"""Stage 07 — Assemble final output JSON."""

from __future__ import annotations
import time
from pathlib import Path

from rich.console import Console

from gutenberg_reader import cast, library
from gutenberg_reader.cache import atomic_write_json
from gutenberg_reader.config import Config
from gutenberg_reader.ledger import Ledger
from gutenberg_reader import text_utils
from gutenberg_reader.models import (
    BookMetadata,
    CharacterInfo,
    ChapterInfo,
    CriticReport,
    ProcessedChapter,
)

console = Console()

# 1.1.0: output may carry a "production" block and per-character voice specs
# (stage 08 casting).
# 1.2.0: characters may carry "emotional_profile" and dialogue segments
# "delivery" (stage 09 performance); segments carry "candidates".
PIPELINE_VERSION = "1.2.0"


def _output_path(config: Config) -> Path:
    """Where the final JSON goes.

    A --chapters run holds only part of the book, so it gets its own file:
    writing it to the canonical path would replace a complete book with a
    fragment, and the next full run would happily serve that fragment.
    """
    if config.output_file:
        return config.output_file

    stage_dir = config.stage_dir(7)
    if not config.chapters_only:
        return stage_dir / f"{config.book_id}.json"

    nums = sorted(config.chapters_only)
    span = "-".join(str(n) for n in nums) if len(nums) <= 6 else f"{nums[0]}_{nums[-1]}"
    return stage_dir / f"{config.book_id}-ch{span}.json"


def run(
    config: Config,
    metadata: BookMetadata,
    chapter_infos: list[ChapterInfo],
    accepted: dict[int, tuple[ProcessedChapter, CriticReport | None]],
    characters: list[CharacterInfo],
    start_time: float,
    client=None,
    ledger: Ledger | None = None,
) -> Path:
    """Assemble and save final JSON. Returns path to output file.

    client: the LLM router, for the whole-book cast review; None skips it.
    ledger: the cast as stage 05 built it — people, dated form ownership,
    renames. With it, labels are remapped through the renames and tag-backed
    lines are re-anchored against the ownership in force in their chapter.
    """
    out_path = _output_path(config)

    # Assembly is always re-run: it takes milliseconds, and its inputs (stages
    # 05/06) change on every resumed run. Skipping it when the file merely
    # exists would keep serving an output assembled from fewer chapters.

    if config.verbose:
        console.print("[cyan]Stage 07:[/cyan] Assembling final output...")

    # Build chapter_info lookup
    info_by_num = {ci.number: ci for ci in chapter_infos}

    chapters_out = []
    total_words = 0
    total_segments = 0
    quality_scores: list[float] = []

    needs_review: list[int] = []
    unreviewed_windows = 0

    for num in sorted(accepted.keys()):
        processed, report = accepted[num]
        ci = info_by_num.get(num)

        # Stage 02 is the authority on titles; a chapter processed before
        # that was threaded through stage 05 carries whatever its first
        # non-blank line said ("I." for a two-line heading). The title is
        # given as it is spoken — the chapter's number is its own field —
        # and start_marker keeps the heading as printed.
        printed = ci.title if ci else processed.chapter_title
        title = text_utils.spoken_title(printed)
        processed_out = processed.to_dict()
        processed_out["chapter_title"] = title
        # The heading is in the text too. Note which segments it is, so a
        # performer that announces the chapter does not read it twice.
        text_utils.mark_heading_segments(
            processed_out["segments"], ci.start_marker if ci else printed)
        chapter_entry = {
            "chapter": {
                "number": processed.chapter_number,
                "title": title,
                "text": "",  # raw text omitted from final output
                "word_count": processed.word_count,
                "start_marker": ci.start_marker if ci else printed,
            },
            "processed": processed_out,
            "validation": report.to_dict() if report else None,
            # Visible in the output rather than only in a log line: a chapter the
            # critic scored poorly, or only partly saw, is the one worth listening
            # to before it becomes an hour of synthesis.
            "needs_review": bool(report and report.needs_reprocessing),
        }
        chapters_out.append(chapter_entry)

        # Accumulate stats
        total_words += processed.word_count
        total_segments += len(processed.segments)

        if report:
            quality_scores.append(report.overall_quality)
            if report.needs_reprocessing:
                needs_review.append(num)
            unreviewed_windows += len(report.unreviewed_windows)

    # The ledger (or, without one, the rolling roster) is authoritative —
    # per-chapter discovered_characters are provenance only. Re-adding them
    # here would resurrect every entry struck as not a person (90 of them on
    # PG 2701). Regularize, then remap every segment speaker to its listing
    # name: forward-only naming means early chapters carry whatever name was
    # known at the time ("Meg March" before "Margaret March" was chosen), and
    # this is the backward fix-up.
    final_chars = [c for c in characters if not text_utils.is_reserved_character_name(c.name)]
    # The string heuristics (merge entries whose names overlap, promote the
    # most title-laden alias to the name) are for a roster discovery built.
    # Run over the ledger's people they wreck what the ledger decided: on
    # PG 37106 they listed Jo under "Miss Josephine March" and the Laurences
    # under "Old Mr. Laurence", and the 1,400 lines labelled with the names
    # the ledger had chosen matched nothing and shipped as Unknown.
    if ledger is None:
        final_chars = text_utils.merge_duplicate_characters(final_chars)
    # Labels follow the ledger's renames: a label is always a listing name as
    # of its chapter, never a form, so a form that changed hands ("Miss March")
    # cannot drag the lines of its earlier owner along with it.
    relabel: dict[str, str] = {}
    if ledger is not None:
        relabel = {old: ledger.current(old) for old in ledger.renames}
    # Without a ledger, the judgment the deterministic rules cannot make:
    # which entries are one person ("Meg March" / "Margaret March"), and who
    # owns an alias two entries claim ("Laurie"). Asked once, for the whole
    # book, with the line counts in front of the model. The ledger settles
    # identities chapter by chapter with the text as evidence, and a review
    # of names and counts knows less than that: the one run over PG 37106's
    # ledger proposed folding all 83 other people into Jo, and the name-in-
    # common guard still let the Marches and Professor Bhaer through.
    moved: list[tuple[str, str, str]] = []
    if config.cast_review and client is not None and ledger is None:
        counts = cast.line_counts(chapters_out)
        shared = ledger.shared_forms() if ledger is not None else set()
        merges, owners = cast.review(config, client, final_chars, counts, ignore=shared)
        final_chars, merged, log, moved = cast.apply(
            final_chars, merges, owners, cast.conversing_pairs(chapters_out))
        for old, new in merged.items():
            relabel[old] = new
        for old in list(relabel):
            relabel[old] = merged.get(relabel[old], relabel[old])
        for line in log:
            console.print(f"  [dim]cast: {line}[/dim]")
    alias_map = text_utils._build_alias_map(final_chars)
    names = {c.name for c in final_chars}
    n_remapped = 0
    n_orphaned = 0
    for entry in chapters_out:
        for seg in entry["processed"]["segments"]:
            speaker = seg.get("speaker")
            if speaker and speaker not in (
                    "Unknown", "Narrator", text_utils.CITATION_SPEAKER):
                target = relabel.get(speaker, speaker)
                if ledger is not None:
                    canonical = target if target in names else None
                else:
                    canonical = alias_map.get(target.lower())
                if canonical is None:
                    # Attributed to a name later struck from the cast (a ship,
                    # an epitaph): the judgment "not a character" applies to
                    # these labels too.
                    seg["speaker"] = "Unknown"
                    n_orphaned += 1
                elif canonical != speaker:
                    seg["speaker"] = canonical
                    n_remapped += 1
    # With the aliases settled, the text's own attributions ("said Laurie")
    # name the same owner everywhere; labels that rest on a tag follow it.
    # Against the ledger, "everywhere" is per chapter: "said Miss March" is
    # Meg in chapter 3 and Jo in chapter 30.
    n_reanchored = 0
    if relabel or config.cast_review:
        roster_for = (lambda n: ledger.roster_at(n)) if ledger is not None else None
        n_reanchored = cast.reanchor(chapters_out, final_chars, roster_for=roster_for, relabel=relabel)
    # An alias that changed hands leaves guesses behind it: the loser's
    # inferred lines from before the owner was on the roster. Ask again about
    # those, with the settled cast on offer and the re-anchored tag lines
    # around them as anchors.
    n_reasked = 0
    if moved and client is not None:
        suspects = cast.suspect_lines(chapters_out, final_chars, moved)
        n_suspect = sum(len(v) for v in suspects.values())
        if n_suspect:
            n_reasked = cast.reattribute(
                config, client, chapters_out, final_chars, suspects,
                notes=ledger.notes() if ledger is not None else None)
            console.print(
                f"  [dim]cast: {n_suspect} inferred line(s) guessed before the "
                f"right name was on the roster — re-attributed {n_reasked}[/dim]"
            )
    if config.verbose and (n_remapped or n_orphaned or n_reanchored):
        console.print(
            f"  [dim]Regularized to {len(final_chars)} characters, remapped "
            f"{n_remapped} speaker labels, {n_orphaned} orphaned -> Unknown, "
            f"{n_reanchored} tag-backed lines re-anchored[/dim]"
        )
    # A label that matches nobody is a bug somewhere upstream, and the cost
    # is a line with no voice. Said out loud, not only under --verbose.
    if n_orphaned:
        console.print(
            f"  [yellow]{n_orphaned} dialogue line(s) were labelled with a name "
            f"that is not in the cast and are now Unknown[/yellow]"
        )

    # Whoever is left Unknown gets the company it is in: the people speaking
    # around it, for a renderer to choose a voice from. Computed last, over
    # the settled labels.
    for entry in chapters_out:
        segs = entry["processed"]["segments"]
        for i, seg in enumerate(segs):
            if seg.get("type") == "dialogue" and seg.get("speaker") == "Unknown":
                seg["candidates"] = text_utils.candidate_speakers(segs, i)
            else:
                seg["candidates"] = []

    elapsed = time.time() - start_time
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 1.0
    min_quality = min(quality_scores) if quality_scores else 1.0

    output = {
        "metadata": metadata.to_dict(),
        "chapters": chapters_out,
        "characters": [c.to_dict() for c in final_chars],
        "statistics": {
            "total_chapters": len(chapters_out),
            "total_words": total_words,
            "total_segments": total_segments,
            "total_characters": len(final_chars),
            "processing_time_seconds": round(elapsed, 2),
            "validation_performed": config.critic,
            # A quality figure means nothing without saying what it covers.
            "chapters_needing_review": needs_review,
            "unreviewed_critic_windows": unreviewed_windows,
            "pipeline_version": PIPELINE_VERSION,
            "discovery_confidence": {
                "avg_confidence": avg_quality,
                "min_confidence": min_quality,
            },
        },
        "processing_config": {
            "processing_model": config.processing_model,
            "validation_model": config.validation_model,
            "dual_llm_validation": config.processing_model != config.validation_model,
            "chunk_size": config.chunk_size,
        },
    }

    atomic_write_json(out_path, output)
    # Library install happens in the pipeline, after stage 08 has enriched
    # this file — installing here would file an uncast copy.

    if config.verbose:
        console.print(
            f"[green]Stage 07:[/green] Saved {len(chapters_out)} chapters, "
            f"{total_words:,} words, {total_segments:,} segments → {out_path}"
        )

    return out_path


def _install_to_library(config: Config, out_path: Path) -> None:
    """File a completed book under library/ for committing.

    Only a complete run: a --chapters run is a fragment, and installing it would
    overwrite a whole book with a piece of one.

    Nothing here may raise. This runs at the end of a job that can take hours,
    and a filename or a permission problem must not be able to throw away the
    result that is already safely written to cache/.
    """
    if not config.install_to_library or config.chapters_only:
        return
    try:
        installed = library.install(out_path, config.library_dir)
        console.print(f"  [dim]installed → {installed}[/dim]")
    except Exception as e:  # never lose a finished book to a bookkeeping step
        console.print(
            f"  [yellow]could not install into {config.library_dir}: {e}[/yellow]"
        )
