"""Who's who — a ledger of the book's people, built while reading.

The roster used to be a list of name strings reconciled by string rules: an
entry whose name was an alias of another, a name whose tokens were a subset of
another's. Those rules cannot know that "Mrs. Brooke" is Meg March after her
wedding, that "Aunt Dodo" is what Demi calls Jo, that "Fritz" is Professor
Bhaer or that "Mr. L." is Mr. Laurence — and on PG 37106 every one of those
shipped as a separate character, read in its own voice. Nor could they stop
discovery from inventing "John March" and "Hannah March": names the book
never uses, composed by a model asked for "the most formal version".

The ledger separates the two things a roster conflates:

  - a *form* is a referring expression the text actually uses — "Meg",
    "Margaret", "Miss March", "Mrs. Brooke". Every form in the ledger is
    attested: it appears verbatim in the chapter that introduced it.
  - a *person* is who those forms refer to, with a canonical name, the
    chapter they entered, and a short dossier — who they are, how they are
    related, what others call them — accumulated as the book is read.

Each chapter contributes forms, and a form the ledger has not seen is
*resolved* against the people it knows, with the passages where the form
appears as evidence and the dossiers as knowledge. A form resolves to a known
person, to another new form (two forms of one new person), to a new person,
or to nothing (a ship, a place, a cited author). That is the question the
critic's roster review was asking with a flat list of names and no memory;
asked with the dossiers in front of it, "Mrs. Brooke, in a chapter where Meg's
dossier says she married John Brooke" has one answer.

Ownership of a form is dated. "Miss March" is Meg while she is the eldest
unmarried daughter and Jo afterwards; the ledger records each resolution with
its chapter, and the alias map for chapter N is the ownership in force at N.

Canonical names are chosen from an enum of candidates built from the person's
attested forms: the forms themselves, and compositions of an attested given
name with an attested family name ("Margaret" + "March"). The model picks the
fullest formal one; it cannot pick a name the text never supports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rich.console import Console

from gutenberg_reader import prompts, schemas, text_utils
from gutenberg_reader.models import CharacterInfo

console = Console()

# A judgment about identity; sampled, it changed its mind between runs.
RESOLUTION_TEMPERATURE = 0.0

# Passages shown per form, and how much text either side of the mention. The
# sentence around a mention settles who it refers to; a paragraph does not add
# to that and a chapter of them would crowd out the ledger itself.
EVIDENCE_SNIPPETS = 3
EVIDENCE_CHARS = 140

# Forms resolved per call. A chapter introduces a handful; a first chapter of
# a big novel can introduce forty, and that is still one call.
RESOLUTION_BATCH = 40

# People listed in the resolution prompt. Every one, up to a cap: the whole
# point is that the model sees who is already known.
LEDGER_MAX_SHOWN = 400

# A dossier is a few sentences, not a biography. Notes append until this.
DOSSIER_MAX_CHARS = 360

# Candidate canonical names offered per person.
CANDIDATE_MAX = 12

NEW_PERSON = "NEW PERSON"
NOT_A_PERSON = "NOT A PERSON"

# Role words that are used as names by a family — "Mother", "Grandpa",
# "Aunt" — are legitimate forms (the text says "said Mother") but never a
# canonical name, and never a given name to compose one from.
_ROLE_WORD_RE = re.compile(
    r"^(?:mother|father|mamma|mama|papa|marmee|grandfather|grandmother|grandpa|"
    r"grandma|granny|uncle|aunt|auntie|aunty|sister|brother|cousin|nurse|cook|doctor|"
    r"professor|captain|colonel|major|general|master|mistress|madam|madame|"
    r"monsieur|mademoiselle|sir|lady|lord|miss|mr|mrs|ms|dr|mme|mlle|m|st|"
    r"the|old|young|little|poor|dear)$",
    re.IGNORECASE,
)

# Capitalised words that open a sentence before a speech verb and are not
# names: "She said", "Then cried", "But Jo" is fine because Jo is checked too.
_NOT_A_NAME = frozenset({
    "i", "he", "she", "it", "we", "they", "you", "the", "a", "an", "then",
    "but", "and", "so", "no", "yes", "oh", "ah", "well", "there", "here",
    "this", "that", "these", "those", "what", "who", "when", "where", "how",
    "why", "all", "some", "one", "every", "each", "nobody", "somebody",
    "everybody", "someone", "none", "both", "neither", "either", "which",
    "while", "as", "if", "though", "although", "because", "yet", "still",
    "now", "once", "soon", "never", "ever", "again", "thus", "thereupon",
    "whereupon", "meanwhile", "presently", "suddenly", "instead", "mother",
    "father", "mamma", "papa", "grandfather", "grandmother", "grandpa",
    "grandma", "uncle", "aunt", "sister", "brother", "cousin", "doctor",
    "dear", "poor", "little", "old", "young", "miss", "mr", "mrs", "sir",
    "lady", "lord", "master", "god", "heaven", "lord",
})

# Titles that precede a FAMILY name: "Mrs. Brooke" names the Brookes, while
# "Aunt Dodo" and "Uncle Teddy" put a kinship word before a given name.
_HONORIFICS = frozenset({
    "mr", "mrs", "ms", "miss", "master", "sir", "lady", "lord", "dr", "st",
    "mme", "mlle", "m", "madame", "monsieur", "signor", "signora", "count",
    "countess", "baron", "baroness", "captain", "colonel", "major", "general",
    "professor", "prof", "doctor",
})

_TITLE_TOKENS = frozenset({
    "mr", "mrs", "ms", "miss", "master", "sir", "lady", "lord", "dr", "st",
    "mme", "mlle", "m", "madame", "monsieur", "signor", "signora", "count",
    "countess", "baron", "baroness", "captain", "colonel", "major", "general",
    "professor", "prof", "doctor", "aunt", "auntie", "aunty", "uncle", "cousin",
    "father", "mother", "brother", "sister", "old", "young", "little", "the",
})


def form_key(form: str) -> str:
    """The identity of a form: case- and whitespace-insensitive."""
    return " ".join(form.lower().split())


def _tokens(form: str) -> list[str]:
    return [t.strip(".,;:!?’'\"“”()").lower() for t in form.split()]


def _strong(form: str) -> list[str]:
    """Name words: everything that is not a title or particle."""
    return [t for t in _tokens(form) if t and t not in _TITLE_TOKENS
            and t not in text_utils._WEAK_NAME_TOKENS]


def is_name_like(form: str) -> bool:
    """A form worth carrying: a proper-name word somewhere in it, and not a
    description, a placeholder, or a role for the narrator."""
    form = form.strip()
    if not form or text_utils.is_reserved_character_name(form):
        return False
    if len(form) > 48 or len(form.split()) > 5:
        return False
    # At least one capitalised word; "the old gentleman" has none and is a
    # description, which the nameless-tag pass handles.
    if not any(t[:1].isupper() for t in form.split()):
        return False
    return bool(_tokens(form))


def is_role_form(form: str) -> bool:
    """A form that is only a role or kinship word: "Mother", "Grandpa", "Aunt"."""
    return all(_ROLE_WORD_RE.match(t) for t in _tokens(form) if t)


# ── Grounding ────────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    return " ".join(text.split())


def _form_regex(form: str, flags: int = 0) -> re.Pattern:
    """The form as a whole-word match, tolerant of line wrapping and of
    typographic apostrophes; a possessive after it still counts."""
    parts = [re.escape(p) for p in form.split()]
    body = r"\s+".join(parts).replace(r"\'", "['’]")
    return re.compile(r"(?<![\w’'])" + body + r"(?![\w])", flags)


def attest(form: str, text: str) -> str | None:
    """The form as the text spells it, or None if the text never uses it.

    Case-sensitive first, so a form the model lower-cased ("grandpa") is
    returned as the text writes it ("Grandpa"); case-insensitive only as a
    fallback, and the match's own spelling is what is kept.
    """
    form = form.strip()
    if not form:
        return None
    flat = _normalize(text)
    m = _form_regex(form).search(flat)
    if m is None:
        m = _form_regex(form, re.IGNORECASE).search(flat)
    if m is None:
        return None
    return _normalize(m.group(0))


def evidence(form: str, text: str, limit: int = EVIDENCE_SNIPPETS) -> list[str]:
    """Where the form appears, with the sentence around it, cut by code."""
    flat = _normalize(text)
    out: list[str] = []
    for m in _form_regex(form, re.IGNORECASE).finditer(flat):
        a = max(0, m.start() - EVIDENCE_CHARS)
        b = min(len(flat), m.end() + EVIDENCE_CHARS)
        snippet = flat[a:b]
        snippet = ("…" if a > 0 else "") + snippet + ("…" if b < len(flat) else "")
        out.append(snippet)
        if len(out) >= limit:
            break
    return out


# "said Teddy", "cried Mrs. Brooke", "Aunt March replied" — names the text
# itself attaches to speech. These are the forms attribution needs most, and
# a speaker the author names is a person whatever discovery thinks.
_TAG_FORMS_RE = re.compile(
    r"\b(?:" + text_utils._SPEECH_VERBS + r")\s+" + text_utils._NAME_PATTERN
    + r"|" + text_utils._NAME_PATTERN + r"\s+(?:" + text_utils._SPEECH_VERBS + r")\b"
)


def tag_forms(text: str) -> list[str]:
    """Forms the text uses as speaker tags, in order of first appearance."""
    flat = _normalize(text)
    seen: dict[str, str] = {}
    for m in _TAG_FORMS_RE.finditer(flat):
        name = (m.group(1) or m.group(2) or "").strip()
        if not name:
            continue
        words = name.split()
        if words[0].lower().strip(".") in _NOT_A_NAME and len(words) == 1:
            continue
        # "She said Teddy" is not a tag; drop a leading non-name word.
        while words and words[0].lower().strip(".") in _NOT_A_NAME \
                and words[0].lower().strip(".") not in _TITLE_TOKENS:
            words = words[1:]
        if not words:
            continue
        name = " ".join(words)
        if is_name_like(name):
            seen.setdefault(form_key(name), name)
    return list(seen.values())


# ── The ledger ───────────────────────────────────────────────────────────────

# What resolution says about a form when the form is a name the person
# takes on rather than their own: Little Women's Pickwick Club chapter gives
# every sister a Dickens name ("Beth ... Tracy Tupman"), and the verdicts
# read "Beth's Pickwick Club persona", "Meg's club title as president",
# "Jo's signature in the club paper". Such a form stays attested — the
# attribution needs "said Snodgrass" to land on Jo — but is never a listing.
_PERSONA_NOTE_RE = re.compile(
    r"\b(?:persona|pseudonym|pen[- ]name|nom de (?:plume|guerre)|alias(?:es)?"
    r"|stage name|assumed name|club (?:name|persona|role|title|paper)"
    r"|(?:part|role|character) (?:in|of) (?:the|a|their|her|his) "
    r"(?:play|game|charade|tableau|paper|newspaper))\b", re.IGNORECASE)


def is_persona_note(note: str) -> bool:
    return bool(_PERSONA_NOTE_RE.search(note or ""))


@dataclass
class Person:
    name: str
    forms: list[str] = field(default_factory=list)
    who: str = ""
    first_chapter: int = 1
    pronunciation_hints: list[str] = field(default_factory=list)
    # Forms resolution called a persona, a pen name, a part: attested, and
    # never offered as the listing name.
    personas: list[str] = field(default_factory=list)

    def has_form(self, form: str) -> bool:
        key = form_key(form)
        return key == form_key(self.name) or any(form_key(f) == key for f in self.forms)

    def add_form(self, form: str) -> bool:
        if self.has_form(form):
            return False
        self.forms.append(form.strip())
        return True

    def mark_persona(self, form: str) -> None:
        key = form_key(form)
        if not any(form_key(f) == key for f in self.personas):
            self.personas.append(form.strip())

    def is_persona(self, form: str) -> bool:
        key = form_key(form)
        return any(form_key(f) == key for f in self.personas)

    def note(self, text: str) -> None:
        """Append to the dossier, once, within the cap."""
        text = " ".join((text or "").split()).strip()
        if not text or text.lower() in self.who.lower():
            return
        joined = f"{self.who} {text}".strip()
        self.who = joined[:DOSSIER_MAX_CHARS]

    def to_dict(self) -> dict:
        d = {"name": self.name, "forms": self.forms, "who": self.who,
             "first_chapter": self.first_chapter,
             "pronunciation_hints": self.pronunciation_hints}
        if self.personas:
            d["personas"] = self.personas
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Person":
        return cls(name=d["name"], forms=list(d.get("forms", [])), who=d.get("who", ""),
                   first_chapter=d.get("first_chapter", 1),
                   pronunciation_hints=list(d.get("pronunciation_hints", [])),
                   personas=list(d.get("personas", [])))


class Ledger:
    """The people of a book, their forms, and who owned each form when."""

    def __init__(self) -> None:
        self.people: dict[str, Person] = {}
        # form key -> [(chapter, person name)], ascending by chapter
        self.owners: dict[str, list[tuple[int, str]]] = {}
        # former canonical name -> current canonical name
        self.renames: dict[str, str] = {}

    # -- queries -------------------------------------------------------------

    def names(self) -> list[str]:
        return list(self.people)

    def current(self, name: str) -> str:
        """Follow renames to the name a person goes by now."""
        seen = {name}
        while name in self.renames:
            name = self.renames[name]
            if name in seen:
                break
            seen.add(name)
        return name

    def owner_at(self, form: str, chapter: int) -> str | None:
        """Who a form refers to in a given chapter: the latest resolution at or
        before it, else the earliest (a form is its first owner's until the
        text says otherwise)."""
        history = self.owners.get(form_key(form))
        if not history:
            return None
        owner = None
        for ch, name in history:
            if ch <= chapter:
                owner = name
        if owner is None:
            owner = history[0][1]
        return self.current(owner) if owner in self.people or owner in self.renames else None

    def knows(self, form: str) -> bool:
        return form_key(form) in self.owners

    def shared_forms(self) -> set[str]:
        """Forms the text gives to more than one person over the book."""
        out: set[str] = set()
        for key, history in self.owners.items():
            if len({self.current(n) for _, n in history}) > 1:
                out.add(key)
        return out

    def alias_map_at(self, chapter: int) -> dict[str, str]:
        out: dict[str, str] = {}
        for name in self.people:
            out[name.lower()] = name
        for key in self.owners:
            owner = self.owner_at(key, chapter)
            if owner:
                out[key] = owner
        return out

    def roster_at(self, chapter: int) -> list[CharacterInfo]:
        """The cast as chapter N knows it: every person entered by then, with
        the forms they own at N."""
        amap = self.alias_map_at(chapter)
        aliases: dict[str, list[str]] = {n: [] for n in self.people}
        surface = {form_key(f): f for p in self.people.values() for f in p.forms}
        for key, owner in amap.items():
            if owner in aliases and key != owner.lower():
                aliases[owner].append(surface.get(key, key))
        return [
            CharacterInfo(name=p.name, aliases=aliases[p.name],
                          pronunciation_hints=list(p.pronunciation_hints),
                          first_appearance_chapter=p.first_chapter, who=p.who)
            for p in self.people.values() if p.first_chapter <= chapter
        ]

    def roster(self) -> list[CharacterInfo]:
        """The final cast, every form listed under everyone who ever owned it."""
        return [
            CharacterInfo(name=p.name,
                          aliases=[f for f in p.forms if form_key(f) != form_key(p.name)],
                          pronunciation_hints=list(p.pronunciation_hints),
                          first_appearance_chapter=p.first_chapter, who=p.who)
            for p in self.people.values()
        ]

    def notes(self) -> dict[str, str]:
        """Per person: forms and dossier, for the attribution prompts."""
        out: dict[str, str] = {}
        for p in self.people.values():
            others = [f for f in p.forms if form_key(f) != form_key(p.name)]
            parts = []
            if others:
                parts.append("also " + ", ".join(others[:8]))
            if p.who:
                parts.append(p.who[:160])
            out[p.name] = "; ".join(parts)
        return out

    # -- mutation ------------------------------------------------------------

    def add_person(self, name: str, forms: list[str], who: str, chapter: int,
                   hints: list[str] | None = None) -> Person:
        name = name.strip()
        if name in self.people:
            person = self.people[name]
        else:
            person = Person(name=name, first_chapter=chapter,
                            pronunciation_hints=list(hints or []))
            self.people[name] = person
        self.attach(name, name, chapter)
        for f in forms:
            self.attach(name, f, chapter)
        if who:
            person.note(who)
        return person

    def attach(self, name: str, form: str, chapter: int) -> bool:
        """Record that `form` refers to `name` from `chapter` on. Returns
        whether anything changed."""
        name = self.current(name)
        person = self.people.get(name)
        if person is None:
            return False
        key = form_key(form)
        if not key:
            return False
        history = self.owners.setdefault(key, [])
        changed = person.add_form(form) if key != form_key(person.name) else False
        if not history or self.current(history[-1][1]) != name:
            history.append((chapter, name))
            history.sort(key=lambda e: e[0])
            changed = True
        return changed

    def rename(self, old: str, new: str) -> None:
        """The person called `old` is listed under `new` from now on. The old
        name stays attested as one of their forms."""
        old, new = self.current(old), new.strip()
        if old == new or old not in self.people or not new:
            return
        if new in self.people:
            return  # a name two people cannot share
        person = self.people.pop(old)
        person.name = new
        person.add_form(old)
        person.forms = [f for f in person.forms if form_key(f) != form_key(new)]
        self.people[new] = person
        self.renames[old] = new
        for k, v in list(self.renames.items()):
            if v == old:
                self.renames[k] = new
        # A former name taken back again ("Elizabeth" after a spell as
        # "Tracy Tupman") would otherwise map to itself.
        self.renames.pop(new, None)
        self.owners.setdefault(form_key(new), []).append((person.first_chapter, new))
        self.owners[form_key(new)].sort(key=lambda e: e[0])

    def drop(self, name: str) -> None:
        name = self.current(name)
        person = self.people.pop(name, None)
        if person is None:
            return
        for key in [form_key(person.name), *map(form_key, person.forms)]:
            history = [(c, n) for c, n in self.owners.get(key, []) if self.current(n) != name]
            if history:
                self.owners[key] = history
            else:
                self.owners.pop(key, None)

    # -- persistence ---------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "people": [p.to_dict() for p in self.people.values()],
            "owners": {k: [[c, n] for c, n in v] for k, v in self.owners.items()},
            "renames": dict(self.renames),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Ledger":
        led = cls()
        for p in d.get("people", []):
            person = Person.from_dict(p)
            led.people[person.name] = person
        led.owners = {k: [(int(c), n) for c, n in v] for k, v in d.get("owners", {}).items()}
        led.renames = dict(d.get("renames", {}))
        return led

    @classmethod
    def from_roster(cls, roster: list[CharacterInfo]) -> "Ledger":
        """A ledger from a plain roster — for callers that have one and no
        ledger (tests, older caches)."""
        led = cls()
        for c in roster:
            led.add_person(c.name, c.aliases, getattr(c, "who", ""),
                           c.first_appearance_chapter, c.pronunciation_hints)
        return led


# ── Candidate canonical names ────────────────────────────────────────────────

def _is_title_led(form: str) -> bool:
    toks = _tokens(form)
    return bool(toks) and toks[0] in _TITLE_TOKENS


def candidate_names(person: Person) -> list[str]:
    """Names this person could be listed under, every one grounded in the text.

    Attested proper-name forms first (the fuller first), then compositions of
    an attested given name with an attested family name — "Margaret" + "March"
    gives "Margaret March" though the book never writes the two together.
    Role words compose nothing: "Mother March" is not a name. A persona
    ("Tracy Tupman" for Beth) is neither offered nor composed from.
    """
    forms = [person.name, *person.forms]
    seen: dict[str, str] = {}
    proper = [f for f in forms if is_name_like(f) and not is_role_form(f)
              and _strong(f) and _is_bare_name(f) and not person.is_persona(f)]
    # Attested multi-word names (and single names) as they stand.
    for f in sorted(proper, key=lambda f: (-len(_strong(f)), -len(f))):
        seen.setdefault(form_key(f), " ".join(f.split()))
    # Given names: a form with one name word and no title ("Meg", "Margaret",
    # "Teddy"). Family names: the last name word of a titled form ("Mrs.
    # Brooke" -> Brooke) or of a multi-word name ("Meg March" -> March).
    givens: list[str] = []
    families: list[str] = []

    def name_words(f: str) -> list[str]:
        # A lowercase word is never a name word: "timid Beth" has one name
        # in it, not a given name and a family name ("Elizabeth Beth").
        strong = _strong(f)
        return [w for w in f.split()
                if w[:1].isupper() and w.strip(".,;:!?’'\"").lower() in strong]

    for f in proper:
        words = name_words(f)
        if words and not _is_title_led(f) and words[0] not in givens:
            givens.append(words[0])
    given_keys = {g.lower() for g in givens}
    for f in proper:
        words = name_words(f)
        honorific = _tokens(f)[0] in _HONORIFICS
        if not words or not ((honorific and len(words) >= 1) or len(words) >= 2):
            continue
        # "Miss Josephine", "Master Demi": a title before a GIVEN name is a
        # Victorian habit, so a titled single word that is also attested as
        # this person's given name is not their family name.
        if len(words) == 1 and words[0].lower() in given_keys:
            continue
        # "Topsy-turvy Jo", "Aunty Beth": the last word of a form that is
        # this person's own given name is not a family name either, or
        # "Josephine Jo" and "Bethy Beth" get composed.
        if words[-1].lower() in given_keys:
            continue
        if words[-1] not in families:
            families.append(words[-1])
    for g in givens:
        for fam in families:
            if g.lower() == fam.lower():
                continue
            composed = f"{g} {fam}"
            seen.setdefault(form_key(composed), composed)
    # Only the fullest tier is offered: a given name and a family name beat
    # any single word, titled or not, so "Miss Josephine" is never chosen over
    # "Josephine March", and "Mrs. March" is the answer only while no given
    # name is attested. Within a tier the model chooses (formal over pet
    # form, written-out over composed).
    def tier(c: str) -> int:
        n = len(_strong(c))
        if n >= 2 and not _is_title_led(c):
            return 0
        if n >= 2:
            return 1
        return 2
    out = [_listing_case(c) for c in seen.values()]
    best = min((tier(c) for c in out), default=2)
    out = [c for c in out if tier(c) == best]
    return out[:CANDIDATE_MAX]


def _is_bare_name(form: str) -> bool:
    """A form that is only a name: every name word capitalised and none of
    them a describing word. "timid Beth", "my boy Teddy", "faithful Hannah"
    and "MY DEAR MENTOR" are what the text calls a person, and legitimate
    forms, but not names to list them under or to build one from."""
    for w in form.split():
        t = w.strip(".,;:!?’'\"“”()").lower()
        if not t or t in _TITLE_TOKENS or t in text_utils._WEAK_NAME_TOKENS:
            continue
        if not w[:1].isupper() or t in _NOT_A_NAME:
            return False
    return True


def _listing_case(name: str) -> str:
    """A name as a cast list prints it. A letter's signature is set in
    capitals — "AMY CURTIS MARCH" — and is still the fullest name the book
    gives; the listing is "Amy Curtis March". Initials ("A. S.") and words
    already in mixed case are left alone."""
    return " ".join(w.capitalize() if w.isupper() and len(w.strip(".")) > 1 else w
                    for w in name.split())


def attested_names(person: Person) -> set[str]:
    """Keys of the forms the text writes for this person, the name included."""
    return {form_key(f) for f in [person.name, *person.forms]}


# ── Resolution ───────────────────────────────────────────────────────────────

def ground_discovery(found: list[CharacterInfo], text: str) -> list[list[str]]:
    """Discovery's entries as groups of attested forms, in the text's spelling.

    An entry whose name the chapter never writes ("John March", "Hannah
    March") contributes only the forms it does write; an entry with none is
    dropped. The grouping — which forms discovery put together — survives as a
    hint for resolution, not as a verdict.
    """
    groups: list[list[str]] = []
    for c in found:
        forms: list[str] = []
        for raw in [c.name, *c.aliases]:
            if not is_name_like(raw):
                continue
            got = attest(raw, text)
            if got and is_name_like(got) and form_key(got) not in map(form_key, forms):
                forms.append(got)
        if forms:
            groups.append(forms)
    return groups


def _render_ledger(ledger: Ledger) -> str:
    people = list(ledger.people.values())[:LEDGER_MAX_SHOWN]
    if not people:
        return "(nobody yet)"
    lines = []
    for p in people:
        others = [f for f in p.forms if form_key(f) != form_key(p.name)]
        line = f"- {p.name}"
        if others:
            line += f" (also: {', '.join(others[:10])})"
        if p.who:
            line += f" — {p.who[:220]}"
        lines.append(line)
    more = len(ledger.people) - len(people)
    if more > 0:
        lines.append(f"- and {more} more")
    return "\n".join(lines)


def _union(rows: dict[str, str], forms: list[str]) -> dict[str, str]:
    """Follow refers_to chains among new forms to a representative form."""
    keys = {form_key(f): f for f in forms}

    def root(f: str, seen: set[str]) -> str:
        target = rows.get(f, NEW_PERSON)
        if form_key(target) in keys and form_key(target) != form_key(f) and form_key(target) not in seen:
            seen.add(form_key(f))
            return root(keys[form_key(target)], seen)
        return f

    return {f: root(f, set()) for f in forms}


def resolve_chapter(
    ledger: Ledger,
    chapter: int,
    text: str,
    found: list[CharacterInfo],
    config,
    client,
    protected: set[str] | None = None,
) -> list[str]:
    """Bring the ledger up to date with one chapter. Returns log lines.

    1. Ground discovery's names in the text; collect the speaker-tag forms the
       text itself uses.
    2. Ask, once, who each unknown form refers to — with the passages where
       it appears and the ledger in front of the model — and apply the
       verdicts: attach, create, or discard.
    3. For every person whose forms changed, choose the canonical name from
       the attested candidates.
    """
    log: list[str] = []
    protected = protected or set()
    groups = ground_discovery(found, text)
    hints: dict[str, list[str]] = {}
    for g in groups:
        for f in g:
            hints[form_key(f)] = [x for x in g if form_key(x) != form_key(f)]

    tagged = tag_forms(text)
    tagged_keys = {form_key(f) for f in tagged}

    # Unknown forms, plus known forms discovery grouped with someone else's
    # forms — the text may have moved them ("Miss March" after Meg's wedding).
    rows: dict[str, str] = {}
    for g in groups:
        owners = {ledger.owner_at(f, chapter) for f in g if ledger.knows(f)}
        owners.discard(None)
        for f in g:
            if not ledger.knows(f):
                rows.setdefault(form_key(f), f)
            elif len(owners) > 1:
                rows.setdefault(form_key(f), f)
    for f in tagged:
        if not ledger.knows(f):
            rows.setdefault(form_key(f), f)
    forms = list(rows.values())

    touched: set[str] = set()
    verdicts: dict[str, dict] = {}
    checks: dict[str, dict] = {}
    if forms:
        for start in range(0, len(forms), RESOLUTION_BATCH):
            batch = forms[start:start + RESOLUTION_BATCH]
            verdicts.update(_ask_identities(ledger, chapter, text, batch, hints, tagged_keys, config, client))
        # The costly verdict — this form IS that known person — gets a second,
        # focused look before it is applied. In a batch of ten, "I'm not Mr.
        # Laurence, I'm only Laurie" was read as Laurie being Mr. Laurence;
        # asked about that one identification alone, with the same passages,
        # the model reads the denial.
        checks = _check_attachments(ledger, chapter, text, forms, verdicts, config, client)
        for f, check in checks.items():
            if check.get("same_person") is False and form_key(f) in verdicts:
                was = verdicts[form_key(f)].get("refers_to")
                log.append(f"ch{chapter}: {f!r} is not {was!r} on a second look"
                           + (f" \u2014 {check.get('reason', '')[:100]}" if check.get("reason") else ""))
                verdicts[form_key(f)] = {**verdicts[form_key(f)], "refers_to": NEW_PERSON,
                                         "rejected": was}
        touched |= _apply_verdicts(ledger, chapter, forms, verdicts, hints, tagged_keys, protected, log)

    # Names for the people whose forms changed.
    if touched:
        log.extend(_settle_names(ledger, chapter, touched, config, client))
    _audit(config, chapter, forms, verdicts, checks, log)
    return log


def _audit(config, chapter: int, forms: list[str], verdicts: dict[str, dict],
           checks: dict[str, dict], log: list[str]) -> None:
    """Write what was asked and answered, so a wrong identity can be traced
    to its reason rather than reconstructed from the roster it produced."""
    try:
        stage_dir = config.stage_dir(4)
    except Exception:
        return
    if not stage_dir.exists():
        return
    from gutenberg_reader.cache import atomic_write_json
    atomic_write_json(stage_dir / "identity" / f"chapter-{chapter:02d}.json", {
        "forms": forms,
        "verdicts": [verdicts[form_key(f)] for f in forms if form_key(f) in verdicts],
        "checks": list(checks.values()),
        "log": log,
    })


def _check_attachments(
    ledger: Ledger, chapter: int, text: str, forms: list[str],
    verdicts: dict[str, dict], config, client,
) -> dict[str, dict]:
    """Second opinion on every 'form refers to known person' verdict.

    Returns {form: check row}. A missing answer leaves the verdict standing.
    """
    from gutenberg_reader.llm import call_json_with_retries

    proposed = []
    for f in forms:
        row = verdicts.get(form_key(f))
        if row is None:
            continue
        target = ledger.current((row.get("refers_to") or "").strip())
        if target in ledger.people:
            proposed.append((f, target))
    if not proposed:
        return {}

    items = []
    for f, target in proposed:
        p = ledger.people[target]
        others = [x for x in p.forms if form_key(x) != form_key(p.name)]
        entry = p.name + (f" (also: {', '.join(others[:10])})" if others else "") \
            + (f" \u2014 {p.who[:220]}" if p.who else "")
        shown = "\n".join(f"    {s}" for s in evidence(f, text)) or "    (no passage found)"
        items.append(f"{f!r} is said to be: {entry}\n{shown}")
    data = call_json_with_retries(
        client, config.validation_model,
        [{"role": "system", "content": prompts.identity_check_system()},
         {"role": "user", "content": prompts.identity_check_user(chapter, "\n\n".join(items))}],
        schema=schemas.identity_check_schema([f for f, _ in proposed]),
        retries=config.max_retries, what=f"identity check (chapter {chapter})",
        console=console, temperature=RESOLUTION_TEMPERATURE,
    )
    out: dict[str, dict] = {}
    if data is None:
        return out
    keys = {form_key(f): f for f, _ in proposed}
    for row in data.get("checks", []):
        if isinstance(row, dict) and form_key(row.get("form", "")) in keys:
            out.setdefault(keys[form_key(row["form"])], row)
    return out


def _ask_identities(
    ledger: Ledger, chapter: int, text: str, forms: list[str],
    hints: dict[str, list[str]], tagged: set[str], config, client,
) -> dict[str, dict]:
    from gutenberg_reader.llm import call_json_with_retries

    blocks = []
    for f in forms:
        snippets = evidence(f, text)
        shown = "\n".join(f"    …{s}…" if not s.startswith("…") else f"    {s}"
                          for s in snippets) or "    (no passage found)"
        extra = []
        if hints.get(form_key(f)):
            extra.append("discovery grouped it with: " + ", ".join(hints[form_key(f)]))
        if form_key(f) in tagged:
            extra.append("used as a speaker tag in this chapter")
        head = f"{f}" + (f"  [{'; '.join(extra)}]" if extra else "")
        blocks.append(f"{head}\n{shown}")
    known = ledger.names()
    data = call_json_with_retries(
        client, config.validation_model,
        [{"role": "system", "content": prompts.identity_system()},
         {"role": "user", "content": prompts.identity_user(
             chapter, _render_ledger(ledger), "\n\n".join(blocks))}],
        schema=schemas.identity_schema(forms, known),
        retries=config.max_retries, what=f"identity resolution (chapter {chapter})",
        console=console, temperature=RESOLUTION_TEMPERATURE,
    )
    out: dict[str, dict] = {}
    if data is None:
        return out
    for row in data.get("forms", []):
        if isinstance(row, dict) and row.get("form"):
            out.setdefault(form_key(row["form"]), row)
    return out


def _apply_verdicts(
    ledger: Ledger, chapter: int, forms: list[str], verdicts: dict[str, dict],
    hints: dict[str, list[str]], tagged: set[str], protected: set[str], log: list[str],
) -> set[str]:
    """Apply resolution verdicts. Returns the names of the people touched."""
    refers: dict[str, str] = {}
    who: dict[str, str] = {}
    for f in forms:
        row = verdicts.get(form_key(f))
        if row is None:
            # Unanswered: fall back to discovery's grouping — the form goes
            # with a grouped form that was answered, else stands as new.
            target = NEW_PERSON
            for h in hints.get(form_key(f), []):
                if ledger.knows(h):
                    target = ledger.owner_at(h, chapter) or NEW_PERSON
                    break
                if form_key(h) in verdicts:
                    target = h
                    break
            refers[f] = target
            continue
        target = (row.get("refers_to") or NEW_PERSON).strip()
        # A name the text has already attached to speech ("said Hugo" in an
        # earlier chapter) is a person, whatever the verdict says. This
        # chapter's own tags are judged after segmentation, where the anchor
        # pass enters any speaker the ledger lacks.
        if target == NOT_A_PERSON and f.lower() in protected:
            target = NEW_PERSON
        refers[f] = target
        if row.get("who"):
            who[f] = row["who"]

    # Discovery read the chapter and grouped these forms as one person. When
    # the model agrees nobody known is meant but fails to link them ("Laurie",
    # "Laurie Laurence" and "Theodore" came back as three new people), the
    # grouping stands: one person. A group touching a known person is left
    # to the verdicts — that is where discovery's grouping goes wrong.
    verdict_before = dict(refers)
    for f in forms:
        if verdict_before.get(f) != NEW_PERSON:
            continue
        group = [f, *hints.get(form_key(f), [])]
        if all(verdict_before.get(g) == NEW_PERSON for g in group):
            head = min(group, key=lambda g: forms.index(g))
            if head != f:
                refers[f] = head

    reps = _union(refers, forms)
    touched: set[str] = set()
    created: dict[str, str] = {}   # representative form -> person name

    for f in forms:
        target = refers[f]
        if target == NOT_A_PERSON:
            log.append(f"ch{chapter}: {f!r} is not a person")
            continue
        rep = reps[f]
        rep_target = refers.get(rep, NEW_PERSON)
        if rep_target == NOT_A_PERSON:
            log.append(f"ch{chapter}: {f!r} is not a person (with {rep!r})")
            continue
        if rep_target in ledger.people or ledger.current(rep_target) in ledger.people:
            name = ledger.current(rep_target)
            if ledger.attach(name, f, chapter):
                log.append(f"ch{chapter}: {f!r} is {name!r}")
            if who.get(f):
                ledger.people[name].note(who[f])
                if is_persona_note(who[f]):
                    ledger.people[name].mark_persona(f)
            touched.add(name)
            continue
        # New person: the representative form's group, one entry.
        if rep not in created:
            dossier = who.get(rep) or next((who[x] for x in forms if reps[x] == rep and who.get(x)), "")
            person = ledger.add_person(rep, [], dossier, chapter)
            created[rep] = person.name
            log.append(f"ch{chapter}: new person {rep!r}" + (f" — {dossier[:80]}" if dossier else ""))
        name = created[rep]
        ledger.attach(name, f, chapter)
        if who.get(f) and f != rep:
            ledger.people[name].note(who[f])
        if who.get(f) and is_persona_note(who[f]):
            ledger.people[name].mark_persona(f)
        touched.add(name)
    return touched


def _settle_names(ledger: Ledger, chapter: int, touched: set[str], config, client) -> list[str]:
    """Choose each touched person's canonical name from their attested candidates."""
    from gutenberg_reader.llm import call_json_with_retries

    log: list[str] = []
    options: dict[str, list[str]] = {}
    for name in touched:
        name = ledger.current(name)
        person = ledger.people.get(name)
        if person is None:
            continue
        cands = candidate_names(person)
        if not cands or all(form_key(c) == form_key(person.name) for c in cands):
            continue
        attested = attested_names(person)
        if len(cands) == 1 and form_key(cands[0]) in attested:
            # One attested name and it is not the one they are listed under
            # ("Mother" whose only proper form is "Mrs. March"): no judgment
            # to ask for.
            if cands[0] not in ledger.people:
                ledger.rename(name, cands[0])
                log.append(f"ch{chapter}: {name!r} is listed as {cands[0]!r}")
            continue
        # A composed candidate is a construction, even when it is the only
        # one: "Croaker" + "Miss Crocker" composes "Croaker Crocker", and
        # "Hummels" + "Mrs. Hummel" composes "Hummels Hummel". The model
        # sees the dossier and may keep the name as listed instead.
        if form_key(name) not in {form_key(c) for c in cands}:
            cands = [*cands, name]
        options[name] = cands
    if not options:
        return log

    data = call_json_with_retries(
        client, config.validation_model,
        [{"role": "system", "content": prompts.canonical_name_system()},
         {"role": "user", "content": prompts.canonical_name_user(
             {n: (ledger.people[n].who, cands) for n, cands in options.items()})}],
        schema=schemas.canonical_name_schema(options),
        retries=config.max_retries, what=f"canonical names (chapter {chapter})",
        console=console, temperature=RESOLUTION_TEMPERATURE,
    )
    if data is None:
        return log
    for name, chosen in (data.get("names") or {}).items():
        if name not in options or chosen not in options[name]:
            continue
        if form_key(chosen) == form_key(name):
            continue
        if chosen in ledger.people:
            continue
        ledger.rename(name, chosen)
        log.append(f"ch{chapter}: {name!r} is listed as {chosen!r}")
    return log
