"""Configuration dataclass for the pipeline."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    book_id: str
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    processing_model: str = ""  # empty = auto-detect from the server
    validation_model: str = ""
    # Judgment work — verify, tie-break, critic, structure — can run on another
    # box entirely. Empty inherits from the endpoint above it.
    validator_base_url: str = ""
    structure_base_url: str = ""
    structure_model: str = ""
    cache_dir: Path = field(default_factory=lambda: Path("./cache"))
    output_file: Path | None = None
    chunk_size: int = 1000
    max_retries: int = 3
    verbose: bool = False
    # On by default: the critic is where a wrong speaker gets caught before it
    # becomes a voice in an audiobook. Point --validator at a larger model.
    critic: bool = True
    force_stage: int | None = None
    chapters_only: list[int] | None = None
    include_front_matter: bool = False
    include_back_matter: bool = False
    # Whether a first-person narrator is withheld from the free attribution
    # passes, reachable only through a first-person tag. Right for a meditation
    # (PG 3296, where the narrator otherwise collected 105 lines of which ~70
    # were a personified abstraction or a quoted term) and wrong for a novel
    # whose narrator is a scene participant (PG 1260, where withholding moved
    # 1082 of Jane Eyre's lines onto "Jane Leaven" and "Jane Elliott").
    withhold_narrator: bool | None = None
    accept_structure_warnings: bool = False
    # Where a finished book is filed for committing. Only a complete run
    # installs; a --chapters run is a fragment and stays in cache/.
    library_dir: Path = field(default_factory=lambda: Path('./library'))
    install_to_library: bool = True
    structure_detector: str = "llm"   # "llm" | "regex"
    # Chain-of-thought is waste on the structure pass and costs an order of
    # magnitude. Measured on goldberry (DeepSeek-V4-Flash) for PG 2641: with
    # thinking 5,131 completion tokens in 157s, without 316 tokens in 8s — the
    # same correct 19 chapters. Identifying a series in a list is recognition,
    # not deduction. Servers ignore template keys they do not declare.
    structure_thinking: bool = False
    # Ask what an ambiguous quoted span actually is before treating it as
    # speech. Off, every scare-quoted term is dialogue needing a speaker.
    span_review: bool = True
    # Settle the whole cast once at assembly: which roster entries are one
    # person, who owns a disputed alias, then re-anchor tag-backed lines.
    cast_review: bool = True
    # On by default: the production block and per-character voice specs are
    # the half of this project's stated purpose ("so TTS engines can apply
    # per-character voices automatically") that lives after assembly.
    casting: bool = True
    # On by default: an emotional profile per character and a delivery per
    # spoken line, for a TTS that can play a line angry or tender. Cached per
    # chapter, so a resumed run pays nothing.
    performance: bool = True
    processing_timeout: float = 300.0
    judgment_timeout: float = 1800.0

    def __post_init__(self):
        if not self.validation_model:
            self.validation_model = self.processing_model
        if not self.validator_base_url:
            self.validator_base_url = self.base_url
        if not self.structure_base_url:
            self.structure_base_url = self.validator_base_url
        if not self.structure_model:
            self.structure_model = self.validation_model
        self.cache_dir = Path(self.cache_dir)
        self.library_dir = Path(self.library_dir)

    @property
    def book_cache_dir(self) -> Path:
        return self.cache_dir / self.book_id

    @property
    def stage_dirs(self) -> dict[int, Path]:
        base = self.book_cache_dir
        return {
            1: base / "01-raw",
            2: base / "02-discovery",
            3: base / "03-chapters",
            4: base / "04-characters",
            5: base / "05-segments",
            6: base / "06-critic",
            7: base / "07-final",
            8: base / "08-casting",
            9: base / "09-performance",
        }

    def stage_dir(self, stage: int) -> Path:
        return self.stage_dirs[stage]
