"""The identity ledger (PG 37106: one person, many forms; names from the text).

What the roster-of-names could not do: know that "Mrs. Brooke" is Meg once
she has married John Brooke, that "Aunt Dodo" is what Demi calls Jo, that
"Mr. L." is Mr. Laurence; refuse a name the book never writes ("John March");
and let "Miss March" be Meg in chapter 3 and Jo in chapter 30.
"""

from __future__ import annotations

from gutenberg_reader import ledger as L, prompts, schemas
from gutenberg_reader.config import Config
from gutenberg_reader.models import CharacterInfo


class _Client:
    """Answers the identity and canonical-name calls from scripted tables."""

    def __init__(self, identities=None, names=None, checks=None):
        self.identities = identities or {}
        self.names = names or {}
        self.checks = checks or {}
        self.calls: list[tuple[str, dict]] = []

    def chat_json(self, model, messages, schema=None, **kw):
        system = messages[0]["content"]
        if "cast list of a novel as it is read" in system:
            forms = schema["properties"]["forms"]["items"]["properties"]["form"]["enum"]
            rows = []
            for f in forms:
                verdict = self.identities.get(f)
                if verdict is None:
                    continue
                target, who = verdict if isinstance(verdict, tuple) else (verdict, "")
                rows.append({"form": f, "reason": "scripted", "refers_to": target, "who": who})
            self.calls.append(("identity", {"forms": forms, "user": messages[1]["content"]}))
            return {"forms": rows}
        if "checking proposed identifications" in system:
            forms = schema["properties"]["checks"]["items"]["properties"]["form"]["enum"]
            self.calls.append(("check", {"forms": forms, "user": messages[1]["content"]}))
            return {"checks": [{"form": f, "reason": "scripted",
                                "same_person": self.checks.get(f, True)} for f in forms]}
        if "one name each character" in system:
            props = schema["properties"]["names"]["properties"]
            self.calls.append(("names", {k: v["enum"] for k, v in props.items()}))
            return {"names": {k: self.names.get(k, v["enum"][0]) for k, v in props.items()}}
        raise AssertionError("unexpected call")


def _cfg():
    return Config(book_id="0", max_retries=1)


CH1 = ('''"Christmas won't be Christmas without any presents," grumbled Jo, lying on
the rug. "It's so dreadful to be poor!" sighed Meg, looking down at her old
dress. "We've got Father and Mother and each other," said Beth contentedly.
Margaret, the eldest of the four, was sixteen. Elizabeth—or Beth, as every one
called her—was a rosy, smooth-haired girl of thirteen. Amy, though the youngest,
was a most important person. Mrs. March came in, and Hannah, who had lived with
the family since Meg was born, brought the tea.''')


# ── Grounding: forms come from the text, names are not invented ──────────────

def test_a_form_the_chapter_never_writes_is_dropped():
    found = [CharacterInfo(name="Hannah March", aliases=["Hannah"]),
             CharacterInfo(name="John March", aliases=["Mr. March", "Father"])]
    groups = L.ground_discovery(found, CH1)
    assert groups == [["Hannah"], ["Father"]]


def test_attest_returns_the_texts_own_spelling_and_tolerates_wrapping():
    assert L.attest("grandpa", "Then Grandpa\ncame in.") == "Grandpa"
    assert L.attest("Mr. Laurence", "said Mr.\nLaurence, smiling") == "Mr. Laurence"
    assert L.attest("Jo", "Jo's book lay open.") == "Jo"
    assert L.attest("Jo", "Joanna sat.") is None


def test_speaker_tags_in_the_text_are_collected_as_forms():
    forms = L.tag_forms(CH1 + ' "Come here," said Teddy. "No," said Jo. She said nothing. Mother replied,')
    assert "Jo" in forms and "Meg" in forms and "Beth" in forms and "Teddy" in forms
    assert "She" not in forms and "Mother" not in forms


def test_descriptions_and_roles_are_not_name_like():
    assert not L.is_name_like("the old gentleman")
    assert not L.is_name_like("Laurie's tutor")
    assert not L.is_name_like("the narrator")
    assert L.is_name_like("Mrs. Brooke") and L.is_name_like("Mr. L.") and L.is_name_like("Grandpa")
    assert L.is_role_form("Mother") and L.is_role_form("Grandpa") and not L.is_role_form("Aunt March")


# ── Resolution ───────────────────────────────────────────────────────────────

def _lw_ledger():
    led = L.Ledger()
    led.add_person("Margaret March", ["Meg", "Margaret", "Miss March"],
                   "the eldest March sister, sixteen.", 1)
    led.add_person("Josephine March", ["Jo", "Josephine"], "the second March sister, a writer.", 1)
    led.add_person("John Brooke", ["Mr. Brooke", "John"], "Laurie's tutor.", 12)
    led.add_person("Mr. Laurence", ["Laurence"], "the rich old gentleman next door; Laurie's grandfather.", 2)
    led.add_person("Theodore Laurence", ["Laurie"], "Mr. Laurence's grandson, the March girls' friend.", 3)
    return led


def test_a_married_name_resolves_to_the_known_person_and_dates_the_form():
    led = _lw_ledger()
    text = ('"Well, it is all over," replied Mrs. Brooke, drying her tears. John had '
            'married Meg in June, and Daisy was born the next spring.')
    found = [CharacterInfo(name="Mrs. Brooke"), CharacterInfo(name="Daisy")]
    client = _Client(identities={
        "Mrs. Brooke": ("Margaret March", "married John Brooke; now Mrs. Brooke."),
        "Daisy": (L.NEW_PERSON, "Meg and John Brooke's baby daughter."),
    })
    log = L.resolve_chapter(led, 38, text, found, _cfg(), client)

    assert led.owner_at("Mrs. Brooke", 38) == "Margaret March"
    assert "Mrs. Brooke" in led.people["Margaret March"].forms
    assert "married John Brooke" in led.people["Margaret March"].who
    assert "Daisy" in led.people and led.people["Daisy"].first_chapter == 38
    assert any("'Mrs. Brooke' is 'Margaret March'" in l for l in log)
    # The resolution prompt carried the dossiers — that is what makes the
    # question answerable.
    kind, call = client.calls[0]
    assert kind == "identity" and "Laurie's tutor" in call["user"] and "replied Mrs. Brooke" in call["user"]


def test_two_new_forms_pointing_at_each_other_are_one_new_person():
    led = _lw_ledger()
    text = ('Professor Bhaer bowed. "Good evening," said Mr. Bhaer, and little Tina '
            'climbed onto his knee. Franz and Emil were his nephews.')
    found = [CharacterInfo(name="Professor Bhaer", aliases=["Mr. Bhaer"]),
             CharacterInfo(name="Tina"), CharacterInfo(name="Franz"), CharacterInfo(name="Emil")]
    client = _Client(identities={
        "Professor Bhaer": (L.NEW_PERSON, "a poor German professor lodging at Mrs. Kirke's."),
        "Mr. Bhaer": "Professor Bhaer",
        "Tina": (L.NEW_PERSON, "a small child who adores the Professor."),
        "Franz": L.NOT_A_PERSON,      # the model is wrong here; nephews are people,
        "Emil": "Franz",              # but they say no lines and the ledger obeys
    })
    L.resolve_chapter(led, 33, text, found, _cfg(), client)

    assert "Professor Bhaer" in led.people
    assert led.owner_at("Mr. Bhaer", 33) == "Professor Bhaer"
    assert "Tina" in led.people
    assert "Franz" not in led.people and "Emil" not in led.people and not led.knows("Emil")


def test_a_name_an_earlier_tag_established_cannot_become_not_a_person():
    """"said Hugo" in chapter 2 made Hugo a speaker; a later verdict that he is
    not a person is overruled, as the critic's objections were. This chapter's
    own tags are the anchor pass's business, after segmentation."""
    led = _lw_ledger()
    text = '"Hush!" said Hugo, striding across the stage. Zara fled.'
    client = _Client(identities={"Hugo": L.NOT_A_PERSON, "Zara": L.NOT_A_PERSON})
    L.resolve_chapter(led, 2, text, [CharacterInfo(name="Hugo"), CharacterInfo(name="Zara")],
                      _cfg(), client, protected={"hugo"})
    assert "Hugo" in led.people
    assert "Zara" not in led.people
    # The tag in the prompt is still shown to the model as evidence.
    assert "used as a speaker tag" in client.calls[0][1]["user"]


def test_a_form_the_text_moves_between_people_is_owned_by_chapter():
    led = _lw_ledger()
    # In chapter 30 discovery groups "Miss March" with Jo's forms.
    text = '"Miss March," said the Professor, and Jo looked up.'
    found = [CharacterInfo(name="Jo March", aliases=["Jo", "Miss March"])]
    client = _Client(identities={"Miss March": "Josephine March", "Jo March": "Josephine March"})
    L.resolve_chapter(led, 30, text, found, _cfg(), client)

    assert led.owner_at("Miss March", 3) == "Margaret March"
    assert led.owner_at("Miss March", 31) == "Josephine March"
    assert "miss march" in led.shared_forms()
    at3 = {c.name: c.aliases for c in led.roster_at(3)}
    at31 = {c.name: c.aliases for c in led.roster_at(31)}
    assert "Miss March" in at3["Margaret March"] and "Miss March" not in at3["Josephine March"]
    assert "Miss March" in at31["Josephine March"] and "Miss March" not in at31["Margaret March"]


def test_unanswered_forms_follow_discoverys_grouping():
    led = _lw_ledger()
    text = 'Teddy laughed. "Come on, Laurie," cried Jo.'
    found = [CharacterInfo(name="Laurie", aliases=["Teddy"])]
    client = _Client(identities={})     # the model answers nothing
    L.resolve_chapter(led, 5, text, found, _cfg(), client)
    assert led.owner_at("Teddy", 5) == "Theodore Laurence"


def test_the_identity_schema_is_bounded_and_reasons_before_the_verdict():
    schema = schemas.identity_schema(["Mrs. Brooke", "Daisy"], ["Margaret March", "Josephine March"])
    items = schema["properties"]["forms"]["items"]["properties"]
    assert items["form"]["enum"] == ["Mrs. Brooke", "Daisy"]
    assert items["refers_to"]["enum"] == ["Margaret March", "Josephine March", "Mrs. Brooke", "Daisy",
                                          L.NEW_PERSON, L.NOT_A_PERSON]
    keys = list(items)
    assert keys.index("reason") < keys.index("refers_to")
    assert schema["properties"]["forms"]["maxItems"] == 2
    assert schema["properties"]["forms"]["minItems"] == 1


# ── Canonical names: chosen from attested candidates ─────────────────────────

def test_candidates_compose_a_formal_given_name_with_the_family_name():
    p = L.Person(name="Meg March", forms=["Meg", "Margaret", "Miss March", "Meggy", "Mrs. Brooke", "Mother"])
    cands = L.candidate_names(p)
    assert "Margaret March" in cands and "Meg March" in cands
    # Only the fullest tier is offered: once a given name and a family name are
    # both attested, no single word and no title+surname can be the listing.
    assert "Mrs. Brooke" not in cands and "Margaret" not in cands and "Miss March" not in cands
    assert "Mother" not in cands and "Mother March" not in cands
    assert "Margaret Brooke" in cands       # attested parts; the prompt says not to pick it


def test_a_title_and_surname_is_offered_only_while_no_given_name_is_known():
    assert L.candidate_names(L.Person(name="Mrs. March", forms=["Marmee", "Mother"])) == ["Mrs. March"]
    assert set(L.candidate_names(L.Person(name="Jo", forms=["Josephine", "Miss Josephine"]))) == {
        "Jo", "Josephine", "Miss Josephine"}
    assert L.candidate_names(L.Person(name="Jo", forms=["Josephine", "Miss March"])) == [
        "Jo March", "Josephine March"]


def test_a_lone_candidate_renames_without_asking():
    led = L.Ledger()
    led.add_person("Mother", ["Marmee"], "the girls' mother.", 1)
    client = _Client(identities={"Mrs. March": "Mother"})
    L.resolve_chapter(led, 1, "Mrs. March came in. Marmee smiled.",
                      [CharacterInfo(name="Mrs. March")], _cfg(), client)
    assert "Mrs. March" in led.people and led.current("Mother") == "Mrs. March"
    assert [k for k, _ in client.calls] == ["identity", "check"]     # no names call
    assert {c.name: c.aliases for c in led.roster()} == {"Mrs. March": ["Marmee", "Mother"]}


def test_candidates_cannot_include_a_name_the_text_never_supports():
    p = L.Person(name="Mr. March", forms=["Father"])
    assert L.candidate_names(p) == ["Mr. March"]
    p = L.Person(name="Hannah", forms=[])
    assert L.candidate_names(p) == ["Hannah"]


def test_kinship_titles_do_not_yield_a_family_name():
    p = L.Person(name="Josephine March", forms=["Jo", "Aunt Dodo", "Dodo"])
    cands = L.candidate_names(p)
    assert "Jo Dodo" not in cands and "Josephine Dodo" not in cands
    assert "Jo March" in cands


def test_a_person_is_renamed_to_the_chosen_name_and_labels_can_follow():
    led = L.Ledger()
    led.add_person("Meg March", ["Meg", "Miss March"], "the eldest sister.", 1)
    text = 'Margaret, the eldest, was sixteen. "Meg!" cried Jo.'
    found = [CharacterInfo(name="Meg March", aliases=["Margaret"])]
    client = _Client(identities={"Margaret": "Meg March", "Jo": (L.NEW_PERSON, "the second sister.")},
                     names={"Meg March": "Margaret March"})
    L.resolve_chapter(led, 1, text, found, _cfg(), client)

    assert "Margaret March" in led.people and "Meg March" not in led.people
    assert led.current("Meg March") == "Margaret March"
    assert "Meg March" in led.people["Margaret March"].forms
    assert led.owner_at("Meg", 1) == "Margaret March"
    kind, offered = client.calls[-1]
    assert kind == "names" and "Margaret March" in offered["Meg March"]


def test_the_canonical_name_schema_offers_only_each_persons_candidates():
    schema = schemas.canonical_name_schema({"Meg March": ["Meg March", "Margaret March"]})
    props = schema["properties"]["names"]["properties"]
    assert props["Meg March"]["enum"] == ["Meg March", "Margaret March"]
    assert schema["properties"]["names"]["required"] == ["Meg March"]


# ── Round trip, roster views, prompt rendering ───────────────────────────────

def test_the_ledger_round_trips_through_json():
    led = _lw_ledger()
    led.rename("Mr. Laurence", "James Laurence")
    led.attach("Josephine March", "Miss March", 30)
    back = L.Ledger.from_dict(led.to_dict())
    assert back.names() == led.names()
    assert back.owner_at("Miss March", 10) == "Margaret March"
    assert back.owner_at("Miss March", 40) == "Josephine March"
    assert back.current("Mr. Laurence") == "James Laurence"
    assert back.people["James Laurence"].who == led.people["James Laurence"].who


def test_roster_views_carry_forms_and_dossiers_for_the_prompts():
    led = _lw_ledger()
    led.attach("Theodore Laurence", "Teddy", 5)
    notes = led.notes()
    assert notes["Theodore Laurence"].startswith("also Laurie, Teddy;")
    assert "grandson" in notes["Theodore Laurence"]
    block = prompts.render_cast(["Theodore Laurence", "Mr. Laurence"], notes)
    assert "Theodore Laurence — also Laurie, Teddy" in block
    assert "Mr. Laurence — also Laurence; the rich old gentleman" in block
    final = {c.name: c for c in led.roster()}
    assert final["Theodore Laurence"].aliases == ["Laurie", "Teddy"]
    assert final["Theodore Laurence"].who.startswith("Mr. Laurence's grandson")
    # Nobody who has not entered yet is in chapter 1's cast.
    assert {c.name for c in led.roster_at(1)} == {"Margaret March", "Josephine March"}


def test_dropping_a_person_frees_their_forms():
    led = _lw_ledger()
    led.drop("John Brooke")
    assert not led.knows("Mr. Brooke") and "John Brooke" not in led.people


def test_a_discovery_group_that_is_all_new_is_one_person():
    """gemma answered NEW PERSON for "Laurie", "Laurie Laurence" and
    "Theodore" without pointing them at each other; discovery had grouped
    them, and nobody known was meant, so they are one person."""
    led = _lw_ledger()
    led.drop("Theodore Laurence")
    text = '"I\'m Theodore Laurence, but call me Laurie," said Laurie Laurence.'
    found = [CharacterInfo(name="Laurie Laurence", aliases=["Laurie", "Theodore"])]
    client = _Client(identities={"Laurie Laurence": (L.NEW_PERSON, "the boy next door."),
                                 "Laurie": L.NEW_PERSON, "Theodore": L.NEW_PERSON})
    L.resolve_chapter(led, 3, text, found, _cfg(), client)
    owners = {led.owner_at(f, 3) for f in ("Laurie Laurence", "Laurie", "Theodore")}
    assert len(owners) == 1 and None not in owners


def test_a_group_touching_a_known_person_is_left_to_the_verdicts():
    """"Mr. Laurence" with aliases ["Theodore"] is a bad grouping; a NEW verdict
    for "Theodore" must not fold him into the grandfather."""
    led = _lw_ledger()
    led.drop("Theodore Laurence")
    text = 'Theodore bowed to Mr. Laurence.'
    found = [CharacterInfo(name="Mr. Laurence", aliases=["Theodore"])]
    client = _Client(identities={"Theodore": (L.NEW_PERSON, "the grandson.")})
    L.resolve_chapter(led, 3, text, found, _cfg(), client)
    assert "Theodore" in led.people and led.owner_at("Theodore", 3) == "Theodore"


def test_an_identification_the_second_look_rejects_becomes_a_new_person():
    """Chapter 3: 'I\'m not Mr. Laurence, I\'m only Laurie' was read as Laurie
    being Mr. Laurence. The focused check reads the denial."""
    led = _lw_ledger()
    led.drop("Theodore Laurence")
    text = '"Nicely, thank you, Mr. Laurence." "I\'m not Mr. Laurence, I\'m only Laurie," said Laurie.'
    client = _Client(identities={"Laurie": ("Mr. Laurence", "")}, checks={"Laurie": False})
    log = L.resolve_chapter(led, 3, text, [], _cfg(), client)
    assert "Laurie" in led.people and "Laurie" not in led.people["Mr. Laurence"].forms
    assert any("is not 'Mr. Laurence' on a second look" in l for l in log)
    kinds = [k for k, _ in client.calls]
    assert kinds == ["identity", "check"]
    assert "grandfather" in client.calls[1][1]["user"]      # the entry travels with the question


def test_the_second_look_is_asked_only_about_known_person_verdicts():
    led = _lw_ledger()
    text = 'Mrs. Gardiner bowed. "Come, Meggy," said Meg\'s mother.'
    client = _Client(identities={"Mrs. Gardiner": (L.NEW_PERSON, "a hostess."), "Meggy": "Margaret March"})
    L.resolve_chapter(led, 3, text, [CharacterInfo(name="Mrs. Gardiner"), CharacterInfo(name="Meggy")],
                      _cfg(), client)
    check = next(c for k, c in client.calls if k == "check")
    assert check["forms"] == ["Meggy"]
    assert led.owner_at("Meggy", 3) == "Margaret March"


# ── What the first live run named badly ──────────────────────────────────────

def test_a_lowercase_word_is_not_a_name_word():
    # "timid Beth" is one name with an adjective, not "Elizabeth" + "Beth".
    p = L.Person(name="Beth", forms=["Elizabeth", "timid Beth", "Bethy", "LITTLE BETH"])
    cands = L.candidate_names(p)
    assert "Elizabeth Beth" not in cands and "timid Beth" not in cands
    assert "Elizabeth" in cands and "Beth" in cands


def test_a_described_form_is_never_a_listing_name():
    p = L.Person(name="Laurie", forms=["my boy Teddy", "Theodore Laurence", "MY DEAR MENTOR"])
    cands = L.candidate_names(p)
    assert "Theodore Laurence" in cands and "Laurie Laurence" in cands
    assert not any("Teddy" in c or "Mentor" in c for c in cands)


def test_a_persons_own_given_name_is_not_a_family_name():
    p = L.Person(name="Jo", forms=["Josephine", "TOPSY-TURVY JO", "Aunty Beth", "Jo March"])
    cands = L.candidate_names(p)
    assert "Josephine Jo" not in cands and "Josephine Beth" not in cands
    assert "Josephine March" in cands


def test_a_signature_in_capitals_is_listed_in_mixed_case():
    p = L.Person(name="Amy", forms=["AMY CURTIS MARCH", "Amy March", "A. S."])
    cands = L.candidate_names(p)
    assert "Amy Curtis March" in cands and "AMY CURTIS MARCH" not in cands


def test_a_composed_lone_candidate_is_asked_about_not_assumed():
    """"Croaker" + "Miss Crocker" composes "Croaker Crocker". One candidate,
    but a construction: the model sees the dossier and may keep the name."""
    led = L.Ledger()
    led.add_person("Croaker", ["Miss Crocker"], "a gossipy old spinster.", 1)
    client = _Client(names={"Croaker": "Croaker"})
    L._settle_names(led, 1, {"Croaker"}, _cfg(), client)
    assert client.calls == [("names", {"Croaker": ["Croaker Crocker", "Croaker"]})]
    assert "Croaker" in led.people and "Croaker Crocker" not in led.people

    # Chosen, it is a rename like any other.
    client = _Client(names={"Croaker": "Croaker Crocker"})
    L._settle_names(led, 1, {"Croaker"}, _cfg(), client)
    assert led.current("Croaker") == "Croaker Crocker"


# ── Personas: attested, never a listing ──────────────────────────────────────

def test_persona_notes_are_recognised():
    """What resolution wrote for the Pickwick Club chapter of Little Women,
    and what it wrote for real names."""
    for note in ("Beth's Pickwick Club persona", "Meg's club title as president",
                 "Jo's signature in the club paper", "Laurie's club persona as new member",
                 "a pen name she publishes under", "his alias in the city"):
        assert L.is_persona_note(note), note
    for note in ("One of the four March sisters, shy and musical, called Beth.",
                 "Amy's full name as signed in her will", "the eldest sister", ""):
        assert not L.is_persona_note(note), note


def test_a_persona_is_attested_but_never_a_listing_name():
    """Chapter 10 of Little Women gives every sister a Dickens name, and the
    live run listed Beth as 'Tracy Tupman' for the rest of the book — the
    only two-word proper name the text ever gives her. The verdict itself
    called it a persona; that keeps it off the candidates."""
    led = L.Ledger()
    led.add_person("Elizabeth", ["Beth"], "the third sister, shy.", 1)
    text = ('Beth, because she was round and rosy, was Tracy Tupman. '
            '"Next our peaceful Tupman comes," read Jo. Signed, T. TUPMAN.')
    found = [CharacterInfo(name="Tracy Tupman", aliases=["Tupman", "T. TUPMAN"])]
    client = _Client(identities={"Tracy Tupman": ("Elizabeth", "Beth's Pickwick Club persona"),
                                 "Tupman": ("Elizabeth", "Beth's club persona"),
                                 "T. TUPMAN": ("Elizabeth", "Beth's signature in the club paper")})
    L.resolve_chapter(led, 10, text, found, _cfg(), client)

    beth = led.people["Elizabeth"]
    assert "Tracy Tupman" not in led.people
    assert led.owner_at("Tupman", 10) == "Elizabeth"          # "said Tupman" still lands on Beth
    assert set(beth.personas) == {"Tracy Tupman", "Tupman", "T. TUPMAN"}
    assert "Tracy Tupman" not in L.candidate_names(beth)
    assert not any("Tracy Tupman" in offered.get("Elizabeth", [])
                   for kind, offered in client.calls if kind == "names")
    # And the marking survives the cache.
    back = L.Ledger.from_dict(led.to_dict())
    assert back.people["Elizabeth"].personas == beth.personas
    assert "Tracy Tupman" not in L.candidate_names(back.people["Elizabeth"])


def test_a_persona_composes_no_family_name():
    p = L.Person(name="Elizabeth", forms=["Beth", "Tracy Tupman", "Tupman"],
                 personas=["Tracy Tupman", "Tupman"])
    assert L.candidate_names(p) == ["Elizabeth", "Beth"]


def test_a_name_taken_back_does_not_map_to_itself():
    led = L.Ledger()
    led.add_person("Elizabeth", ["Beth"], "", 1)
    led.rename("Elizabeth", "Tracy Tupman")
    led.rename("Tracy Tupman", "Elizabeth")
    assert led.current("Tracy Tupman") == "Elizabeth"
    assert led.current("Elizabeth") == "Elizabeth"
    assert "Elizabeth" not in led.renames
    beth = led.people["Elizabeth"]
    assert "Tracy Tupman" in beth.forms and "Elizabeth" not in beth.forms


def test_the_canonical_name_prompt_rules_out_personas():
    text = prompts.canonical_name_system()
    assert "persona" in text and "pen name" in text
