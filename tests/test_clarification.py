"""Asking back is only worth doing when the alternative is a confident wrong answer, so
both directions are guarded: the cases that must interrupt, and — more easily broken —
the cases that must not. A clarifier that fires on a question the corpus can answer is
worse than none, because every question reaches it before anything is retrieved."""

from graph_rag.clarification import Folder, clarify, is_enumerating, tokens
from graph_rag.levels import LevelSample, merge_samples

#: The machine half's shape: a model code reused under two machine types at two
#: manufacturers, and a machine type code reused by two manufacturers.
CORPUS = (
    Folder("Hagedorn", "c/Hagedorn", 1, ("Hagedorn",), ("XTC27", "VR88D")),
    Folder("XTC27", "c/Hagedorn/XTC27", 2, ("Hagedorn", "XTC27"), ("B2BC", "B2BD", "L7Q"), "Maschinentyp"),
    Folder("B2BC", "c/Hagedorn/XTC27/B2BC", 3, ("Hagedorn", "XTC27", "B2BC"), (), "Modell"),
    Folder("B2BD", "c/Hagedorn/XTC27/B2BD", 3, ("Hagedorn", "XTC27", "B2BD"), (), "Modell"),
    Folder("L7Q", "c/Hagedorn/XTC27/L7Q", 3, ("Hagedorn", "XTC27", "L7Q"), (), "Modell"),
    Folder("VR88D", "c/Hagedorn/VR88D", 2, ("Hagedorn", "VR88D"), ("K4R",), "Maschinentyp"),
    Folder("K4R", "c/Hagedorn/VR88D/K4R", 3, ("Hagedorn", "VR88D", "K4R"), (), "Modell"),
    Folder("Pleickner", "c/Pleickner", 1, ("Pleickner",), ("ZM3K",)),
    Folder("ZM3K", "c/Pleickner/ZM3K", 2, ("Pleickner", "ZM3K"), ("B2BC", "G5T"), "Maschinentyp"),
    Folder("B2BC", "c/Pleickner/ZM3K/B2BC", 3, ("Pleickner", "ZM3K", "B2BC"), (), "Modell"),
    Folder("G5T", "c/Pleickner/ZM3K/G5T", 3, ("Pleickner", "ZM3K", "G5T"), (), "Modell"),
    Folder("Ostmark", "c/Ostmark", 1, ("Ostmark",), ("XTC27", "QH4L")),
    Folder("XTC27", "c/Ostmark/XTC27", 2, ("Ostmark", "XTC27"), ("H3M",), "Maschinentyp"),
    Folder("H3M", "c/Ostmark/XTC27/H3M", 3, ("Ostmark", "XTC27", "H3M"), (), "Modell"),
    Folder("QH4L", "c/Ostmark/QH4L", 2, ("Ostmark", "QH4L"), ("P6V", "P6VX"), "Maschinentyp"),
    Folder("P6V", "c/Ostmark/QH4L/P6V", 3, ("Ostmark", "QH4L", "P6V"), (), "Modell"),
    Folder("P6VX", "c/Ostmark/QH4L/P6VX", 3, ("Ostmark", "QH4L", "P6VX"), (), "Modell"),
)

#: The client half's shape, which the machine half does not have: a year level every
#: client carries identically, and a project name reused by two of them. Without this,
#: nothing here exercises a corpus divided along a shared axis.
CORPUS += (
    Folder("Weser", "c/Weser", 1, ("Weser",), ("2022", "2023", "2024")),
    Folder("2022", "c/Weser/2022", 2, ("Weser", "2022"), ("Projekt Atlas", "Projekt Kompass"), "Jahr"),
    Folder("Projekt Atlas", "c/Weser/2022/Projekt Atlas", 3, ("Weser", "2022", "Projekt Atlas"), (), "Projekt"),
    Folder("Projekt Kompass", "c/Weser/2022/Projekt Kompass", 3, ("Weser", "2022", "Projekt Kompass"), (), "Projekt"),
    Folder("2023", "c/Weser/2023", 2, ("Weser", "2023"), ("Projekt Atlas", "Projekt Kompass"), "Jahr"),
    Folder("Projekt Atlas", "c/Weser/2023/Projekt Atlas", 3, ("Weser", "2023", "Projekt Atlas"), (), "Projekt"),
    Folder("Projekt Kompass", "c/Weser/2023/Projekt Kompass", 3, ("Weser", "2023", "Projekt Kompass"), (), "Projekt"),
    Folder("2024", "c/Weser/2024", 2, ("Weser", "2024"), ("Projekt Atlas", "Projekt Kompass"), "Jahr"),
    Folder("Projekt Atlas", "c/Weser/2024/Projekt Atlas", 3, ("Weser", "2024", "Projekt Atlas"), (), "Projekt"),
    Folder("Projekt Kompass", "c/Weser/2024/Projekt Kompass", 3, ("Weser", "2024", "Projekt Kompass"), (), "Projekt"),
    Folder("Nordlicht", "c/Nordlicht", 1, ("Nordlicht",), ("2022", "2023", "2024")),
    Folder("2022", "c/Nordlicht/2022", 2, ("Nordlicht", "2022"), ("Projekt Atlas", "Projekt Windfeld"), "Jahr"),
    Folder("Projekt Atlas", "c/Nordlicht/2022/Projekt Atlas", 3, ("Nordlicht", "2022", "Projekt Atlas"), (), "Projekt"),
    Folder("Projekt Windfeld", "c/Nordlicht/2022/Projekt Windfeld", 3, ("Nordlicht", "2022", "Projekt Windfeld"), (), "Projekt"),
    Folder("2023", "c/Nordlicht/2023", 2, ("Nordlicht", "2023"), ("Projekt Atlas", "Projekt Windfeld"), "Jahr"),
    Folder("Projekt Atlas", "c/Nordlicht/2023/Projekt Atlas", 3, ("Nordlicht", "2023", "Projekt Atlas"), (), "Projekt"),
    Folder("Projekt Windfeld", "c/Nordlicht/2023/Projekt Windfeld", 3, ("Nordlicht", "2023", "Projekt Windfeld"), (), "Projekt"),
    Folder("2024", "c/Nordlicht/2024", 2, ("Nordlicht", "2024"), ("Projekt Atlas", "Projekt Windfeld"), "Jahr"),
    Folder("Projekt Atlas", "c/Nordlicht/2024/Projekt Atlas", 3, ("Nordlicht", "2024", "Projekt Atlas"), (), "Projekt"),
    Folder("Projekt Windfeld", "c/Nordlicht/2024/Projekt Windfeld", 3, ("Nordlicht", "2024", "Projekt Windfeld"), (), "Projekt"),
)


def test_a_model_code_belonging_to_two_machines_is_asked_about():
    """`B2BC` is a Hagedorn mixer-dryer and a Pleickner assembly cell. Answering picks
    one branch and sounds certain about it."""
    clarification = clarify("was weisst du zu B2BC?", CORPUS)

    assert clarification is not None
    assert clarification.kind == "ambiguous"
    assert clarification.named == "B2BC"
    assert set(clarification.paths) == {"c/Hagedorn/XTC27/B2BC", "c/Pleickner/ZM3K/B2BC"}
    # The context is what makes two identical names tellable apart on screen.
    assert {choice.context for choice in clarification.choices} == {
        "Hagedorn › XTC27",
        "Pleickner › ZM3K",
    }


def test_a_machine_type_without_a_model_offers_the_models():
    """The ask: a machine code with the model missing is answered with the models that
    exist — here from both manufacturers carrying the code, each labelled."""
    clarification = clarify("was weisst du zu ZM3K?", CORPUS)

    assert clarification is not None
    assert clarification.kind == "underspecified"
    assert [choice.name for choice in clarification.choices] == ["B2BC", "G5T"]
    assert all(choice.level == "Modell" for choice in clarification.choices)


def test_a_machine_type_and_a_model_together_resolve_each_other():
    """Both names are ambiguous alone — two XTC27s, two B2BCs — and neither is
    ambiguous in combination. Asking anyway would bounce a question that is already
    precise, which is the failure that gets a clarifier switched off."""
    assert clarify("was wiegt ein XTC27 B2BC mit Fahrwerk?", CORPUS) is None


def test_a_fully_specified_leaf_is_never_questioned():
    assert clarify("was sind die varianten von QH4L P6V?", CORPUS) is None


def test_a_longer_code_is_not_matched_by_a_shorter_one():
    """`P6V` is a prefix of `P6VX`. A substring test would answer a question about one
    model from the other model's documents — silently, and with citations."""
    clarification = clarify("was weisst du zu P6VX?", CORPUS)

    assert clarification is None
    assert tokens("QH4L-P6VX") == ("qh4l", "p6vx")


def test_a_name_under_a_longer_sibling_does_not_narrow_to_the_shorter_one():
    """`Zusatz` lives under `M9B`, not under any `M9`. Testing the subtree with a bare
    path prefix put it inside `c/A/M9`, so the question narrowed to that one branch and
    was answered there — while `M9` names three folders. The corpus is built out of
    exactly these pairs: P6V beside P6VX, K4R beside K4RS, H3M beside H3MZ."""
    extending = (
        Folder("A", "c/A", 1, ("A",), ("M9", "M9B")),
        Folder("M9", "c/A/M9", 2, ("A", "M9"), ("Q1",), "Maschinentyp"),
        Folder("Q1", "c/A/M9/Q1", 3, ("A", "M9", "Q1"), (), "Modell"),
        Folder("M9B", "c/A/M9B", 2, ("A", "M9B"), ("Zusatz",), "Maschinentyp"),
        Folder("Zusatz", "c/A/M9B/Zusatz", 3, ("A", "M9B", "Zusatz"), (), "Modell"),
        Folder("B", "c/B", 1, ("B",), ("M9",)),
        Folder("M9", "c/B/M9", 2, ("B", "M9"), ("Q2",), "Maschinentyp"),
        Folder("Q2", "c/B/M9/Q2", 3, ("B", "M9", "Q2"), (), "Modell"),
        Folder("C", "c/C", 1, ("C",), ("XX",)),
        Folder("XX", "c/C/XX", 2, ("C", "XX"), ("M9",), "Maschinentyp"),
        Folder("M9", "c/C/XX/M9", 3, ("C", "XX", "M9"), (), "Modell"),
    )

    clarification = clarify("was weisst du zu M9 Zusatz?", extending)

    assert clarification is not None
    assert clarification.kind == "ambiguous"
    assert clarification.named == "M9"


def test_a_name_genuinely_below_another_still_narrows_to_it():
    """The separator must not cost the narrowing it guards: `B2BC` really does sit
    under one `XTC27`, and that is what makes the pair resolve."""
    assert clarify("was wiegt ein XTC27 B2BC mit Fahrwerk?", CORPUS) is None


def test_a_question_naming_nothing_in_the_corpus_is_left_alone():
    assert clarify("Welche Risiken wurden gemeldet?", CORPUS) is None


def test_a_question_asking_for_the_list_is_answered_not_bounced():
    """`VR88D` has one model below it, so the question is underspecified by the rule —
    but "welche Modelle gibt es" is asking for exactly that list, and demanding one of
    its items first would be absurd."""
    assert clarify("Welche Modelle gibt es zu VR88D?", CORPUS) is None
    assert is_enumerating("Welche Modelle gibt es zu VR88D?", "Modell")
    assert not is_enumerating("was wiegt ein VR88D K4R?", "Modell")


def test_only_the_plural_of_the_level_asks_for_the_level():
    """"Welches Modell ist das?" names the level too, in the singular — and that is the
    question being put back, not a request for the list."""
    assert not is_enumerating("Welches Modell ist das?", "Modell")
    assert is_enumerating("Welche Varianten hat das?", "Variante")
    # A prefix test would read this as asking for the years.
    assert not is_enumerating("Gibt es dazu einen Jahresbericht?", "Jahr")


def test_the_deepest_named_folder_decides_what_is_asked():
    """A question naming a manufacturer and a model is a question about the model.
    Clarifying the manufacturer would answer a question nobody asked."""
    assert clarify("was weisst du zu Hagedorn B2BD?", CORPUS) is None


def test_names_that_never_co_occur_still_offer_what_the_corpus_has():
    """`ZM3K` has no `L7Q` under it. Narrowing to nothing and reporting "no options"
    would be the one answer that is certainly useless."""
    clarification = clarify("was weisst du zu ZM3K L7Q?", CORPUS)

    assert clarification is None or clarification.choices


def test_a_year_every_client_carries_is_not_something_to_choose_between():
    """`2023` matches one folder per client, but picking one is not what the question
    is missing: the corpus can answer "was 2023 gemeldet wurde" across all of them.
    Treating a shared axis as ambiguity refuses the most natural question this corpus
    takes."""
    assert clarify("Welche Risiken wurden 2023 gemeldet?", CORPUS) is None
    assert clarify("Was wurde 2024 abgerechnet?", CORPUS) is None


def test_a_year_still_narrows_the_folder_the_question_is_about():
    """The year is not asked back, but it is not discarded either — naming it is what
    says which of a client's years is meant, so the question resolves."""
    assert clarify("Welche Risiken wurden 2023 bei Nordlicht gemeldet?", CORPUS) is None


def test_a_project_at_two_clients_is_still_ambiguous():
    """`Projekt Atlas` repeats across the same axis as the years, so the rule has to
    tell them apart: Atlas belongs to two different clients and is a real choice."""
    clarification = clarify("worum geht es in Projekt Atlas?", CORPUS)

    assert clarification is not None
    assert clarification.kind == "ambiguous"
    assert clarification.named == "Projekt Atlas"
    assert {choice.path.split("/")[1] for choice in clarification.choices} == {
        "Weser",
        "Nordlicht",
    }


def test_a_name_is_not_an_axis_just_because_its_level_is_thin():
    """Two manufacturers holding one machine type each, both called `XTC27`. The name
    is a sibling of itself, so comparing the levels whole made them overlap completely
    and read as an axis — and a coordinate is never asked back about, so the question
    was answered from whichever manufacturer happened to rank."""
    thin = (
        Folder("Hagedorn", "c/Hagedorn", 1, ("Hagedorn",), ("XTC27",)),
        Folder("XTC27", "c/Hagedorn/XTC27", 2, ("Hagedorn", "XTC27"), ("B2BC",), "Maschinentyp"),
        Folder("B2BC", "c/Hagedorn/XTC27/B2BC", 3, ("Hagedorn", "XTC27", "B2BC"), (), "Modell"),
        Folder("Ostmark", "c/Ostmark", 1, ("Ostmark",), ("XTC27",)),
        Folder("XTC27", "c/Ostmark/XTC27", 2, ("Ostmark", "XTC27"), ("H3M",), "Maschinentyp"),
        Folder("H3M", "c/Ostmark/XTC27/H3M", 3, ("Ostmark", "XTC27", "H3M"), (), "Modell"),
    )

    clarification = clarify("was weisst du zu XTC27?", thin)

    assert clarification is not None
    assert clarification.named == "XTC27"


def test_two_branches_divided_the_same_two_ways_are_not_read_as_an_axis():
    """"Both manufacturers happen to hold the same two machine types" has exactly the
    shape of a year axis, and nothing inside two branches tells them apart. Two
    branches is also as far as a coincidence reaches, which is why a two-member level
    has to be repeated across more of them before the repetition counts. Suppressing is
    the direction that fails silently, so until then the tie is broken towards asking."""
    parallel = (
        Folder("Hagedorn", "c/Hagedorn", 1, ("Hagedorn",), ("XTC27", "VR88D")),
        Folder("XTC27", "c/Hagedorn/XTC27", 2, ("Hagedorn", "XTC27"), ("B2BC",), "Maschinentyp"),
        Folder("B2BC", "c/Hagedorn/XTC27/B2BC", 3, ("Hagedorn", "XTC27", "B2BC"), (), "Modell"),
        Folder("VR88D", "c/Hagedorn/VR88D", 2, ("Hagedorn", "VR88D"), ("K4R",), "Maschinentyp"),
        Folder("K4R", "c/Hagedorn/VR88D/K4R", 3, ("Hagedorn", "VR88D", "K4R"), (), "Modell"),
        Folder("Ostmark", "c/Ostmark", 1, ("Ostmark",), ("XTC27", "VR88D")),
        Folder("XTC27", "c/Ostmark/XTC27", 2, ("Ostmark", "XTC27"), ("H3M",), "Maschinentyp"),
        Folder("H3M", "c/Ostmark/XTC27/H3M", 3, ("Ostmark", "XTC27", "H3M"), (), "Modell"),
        Folder("VR88D", "c/Ostmark/VR88D", 2, ("Ostmark", "VR88D"), ("T2L",), "Maschinentyp"),
        Folder("T2L", "c/Ostmark/VR88D/T2L", 3, ("Ostmark", "VR88D", "T2L"), (), "Modell"),
    )

    clarification = clarify("was weisst du zu XTC27?", parallel)

    assert clarification is not None
    assert clarification.named == "XTC27"


def test_a_year_stays_an_axis_when_the_level_is_wide_enough():
    """The guard above must not cost the case it was built around: three years at each
    client leave two names beside every one of them, and those coincide."""
    assert clarify("Welche Risiken wurden 2023 gemeldet?", CORPUS) is None


def test_a_two_year_corpus_is_still_divided_along_its_years():
    """A corpus keeping two years rather than three is an ordinary shape, and `2024` in
    it locates a question exactly as `2024` does beside two other years. Requiring two
    names beside every occurrence excluded the whole class, so every client's copy of
    the thinner axis became a thing to choose between and the clarifier refused a
    question the corpus answers whole. What separates it from the coincidence above is
    how far it repeats: four clients divided the same way is what an axis is."""
    clients = ("Weser", "Nordlicht", "Suedwerk", "Ostsee")
    projects = {
        "Weser": ("Projekt Atlas", "Projekt Kompass"),
        "Nordlicht": ("Projekt Atlas", "Projekt Windfeld"),
        "Suedwerk": ("Projekt Delta", "Projekt Sonne"),
        "Ostsee": ("Projekt Nord", "Projekt Welle"),
    }
    years = ("2023", "2024")
    thin_axis = []
    for client in clients:
        thin_axis.append(Folder(client, f"c/{client}", 1, (client,), years))
        for year in years:
            below = projects[client]
            thin_axis.append(
                Folder(year, f"c/{client}/{year}", 2, (client, year), below, "Jahr")
            )
            for project in below:
                thin_axis.append(
                    Folder(
                        project,
                        f"c/{client}/{year}/{project}",
                        3,
                        (client, year, project),
                        (),
                        "Projekt",
                    )
                )

    assert clarify("Welche Risiken wurden 2024 gemeldet?", tuple(thin_axis)) is None


def test_every_choice_offered_can_actually_be_asked_for():
    """The property that makes a clarification a question rather than a dead end: each
    row it prints must resolve when it is asked back. The bare name does not — every
    `B2BC` row is called `B2BC`, so re-asking returns the same clarification — which is
    why the choices carry the qualified form."""
    for question in (
        "was weisst du zu B2BC?",
        "was weisst du zu XTC27?",
        "worum geht es in Projekt Atlas?",
        "was weisst du zu ZM3K?",
    ):
        clarification = clarify(question, CORPUS)
        assert clarification is not None, question

        for choice in clarification.choices:
            assert clarify(choice.qualified, CORPUS) is None, choice.qualified


def test_the_bare_name_is_the_dead_end_the_qualified_form_avoids():
    """Stated outright, because it is the thing that looked like it worked: asking
    again with the ambiguous name returns the identical clarification."""
    clarification = clarify("was weisst du zu B2BC?", CORPUS)

    assert clarification is not None
    assert {choice.name for choice in clarification.choices} == {"B2BC"}
    assert clarify("B2BC", CORPUS) == clarification
    assert {choice.qualified for choice in clarification.choices} == {
        "Hagedorn XTC27 B2BC",
        "Pleickner ZM3K B2BC",
    }


def test_a_name_repeated_only_inside_one_client_is_untouched():
    """`Projekt Kompass` recurs across one client's years. It shares a vocabulary with
    its other occurrences, but it never leaves its branch, so it is not an axis the
    corpus is divided along and the existing behaviour stands."""
    clarification = clarify("worum geht es in Projekt Kompass?", CORPUS)

    assert clarification is not None
    assert clarification.named == "Projekt Kompass"


def test_a_compound_noun_is_not_read_as_asking_for_a_list():
    """`Ersatzteilliste` contains "liste", but it is not asking for one. Reading it as
    an enumeration suppresses the clarification `ZM3K` needs, and the question is then
    answered from whichever of its two models happened to rank — silently, which is
    the failure the whole module exists to prevent."""
    assert not is_enumerating("Zeig mir die Ersatzteilliste fuer ZM3K.", "Modell")
    assert not is_enumerating("Was kostet das laut Preisliste?", "Modell")
    assert is_enumerating("Liste der Modelle zu VR88D", "Modell")

    clarification = clarify("Zeig mir die Ersatzteilliste fuer ZM3K.", CORPUS)

    assert clarification is not None
    assert clarification.named == "ZM3K"


def test_naming_a_list_does_not_say_which_list_is_wanted():
    """"Liste" and "Uebersicht" ask for *a* list, never for this one. `ZM3K` is two
    models whose tools and spare parts differ, so "Liste der Werkzeuge zu ZM3K" is the
    same question as "Welche Werkzeuge gibt es zu ZM3K?" — and was answered from
    whichever of the two ranked, while the question without the word was put back."""
    for question in (
        "Zeig mir die Liste der Werkzeuge zu ZM3K.",
        "Uebersicht der Ersatzteile fuer ZM3K",
        "Übersicht der Ersatzteile für ZM3K",
    ):
        assert not is_enumerating(question, "Modell"), question

        clarification = clarify(question, CORPUS)

        assert clarification is not None, question
        assert clarification.named == "ZM3K"


def test_asking_whether_one_thing_exists_is_not_asking_for_a_list():
    """"gibt es" is ordinary German for "is there". On its own it read every existence
    question as an enumeration, so a genuinely underspecified question about `ZM3K`
    was answered from one of its two models instead of being put back."""
    assert not is_enumerating("Gibt es fuer ZM3K einen Wartungsplan?", "Modell")

    clarification = clarify("Gibt es fuer ZM3K einen Wartungsplan?", CORPUS)

    assert clarification is not None
    assert clarification.named == "ZM3K"


def test_a_singular_question_is_not_an_enumeration_for_containing_two_words():
    """"gibt" and "welche" both appear in "Welche Garantie gibt es auf ZM3K?", which
    asks about one thing. Firing on the pair wherever the two stood suppressed the
    clarification `ZM3K` needs, and the question was answered from whichever of its two
    models happened to rank — the same silent failure bare "gibt es" caused."""
    for question in (
        "Welche Garantie gibt es auf ZM3K?",
        "Welche Wartungsintervalle gibt es fuer ZM3K?",
        "Welche Leistung hat das ZM3K und gibt es dazu ein Datenblatt?",
    ):
        clarification = clarify(question, CORPUS)

        assert clarification is not None, question
        assert clarification.named == "ZM3K"


def test_asking_for_some_other_list_is_not_asking_for_this_one():
    """`ZM3K` is two models whose tools differ. "Welche Werkzeuge gibt es dazu?" wants a
    list, but not the list this would offer, and answering it whole would describe a
    machine nobody asked about."""
    assert not is_enumerating("Welche Werkzeuge gibt es dazu?", "Modell")

    clarification = clarify("Welche Werkzeuge gibt es zu ZM3K?", CORPUS)

    assert clarification is not None
    assert clarification.named == "ZM3K"


def test_a_level_name_travels_where_a_vocabulary_of_nouns_could_not():
    """The cues are read out of the corpus, so a differently nested one is served
    without an edit here — which a hand-kept list of German nouns could never be."""
    assert is_enumerating("Welche Standorte gibt es dazu?", "Standort")
    assert is_enumerating("Nenn mir alle Pruefberichte.", "Pruefbericht")


def test_the_ambiguous_message_counts_what_it_is_showing():
    """`XTC27` matches two manufacturers and offers the four models below them. One
    number cannot describe both, and the reader sees the list — so a count that only
    says "2" above four rows is read as counting the rows."""
    clarification = clarify("was weisst du zu XTC27?", CORPUS)

    assert clarification is not None
    assert len(clarification.choices) == 4
    assert "2-mal" in clarification.question
    assert "4 Einträge" in clarification.question


def test_a_name_whose_matches_are_leaves_keeps_the_one_count():
    """`B2BC` matches two leaves and offers those two. There is nothing below them, so
    a second number would be the same number twice."""
    clarification = clarify("was weisst du zu B2BC?", CORPUS)

    assert clarification is not None
    assert len(clarification.choices) == 2
    assert "2-mal" in clarification.question
    assert "Einträge" not in clarification.question


def _sibling_groups(folders: tuple[Folder, ...]) -> dict[str, list[Folder]]:
    """The fixture as the graph holds it: folders grouped under the parent they share."""
    groups: dict[str, list[Folder]] = {}
    for folder in folders:
        parent, _, _ = folder.path.rpartition("/")
        groups.setdefault(parent, []).append(folder)
    return groups


def test_the_fixture_is_a_shape_an_ingest_can_actually_produce():
    """These tests are only worth their green if the corpus they run against is one the
    pipeline can write. A level is inferred and stamped per *sibling group* — the
    children of one parent, merged with every group at that depth carrying the same
    names — so a fixture labelled by any other rule would be testing a corpus that
    cannot exist, and the enumeration tests would pass on a question the real corpus
    gets wrong.

    Checked through `merge_samples` itself rather than against a restatement of it: a
    hand-written invariant would keep agreeing with the fixture after the writer's unit
    changed underneath it, which is the way this went wrong the first time.
    """
    groups = _sibling_groups(CORPUS)
    merged = merge_samples(
        [
            LevelSample(
                depth=siblings[0].depth,
                folder_count=len(siblings),
                distinct_count=len({folder.name for folder in siblings}),
                names=sorted({folder.name for folder in siblings}),
                parents=(parent,),
            )
            for parent, siblings in groups.items()
        ]
    )

    for sample in merged:
        named = {
            folder.level
            for parent in sample.parents
            for folder in groups[parent]
        }
        assert len(named) == 1, (sample.parents, named)

    # And the fixture must keep holding a depth that means two things. That is what the
    # old per-depth labelling could not express — `Jahr` and `Maschinentyp` share depth
    # 2 here, as clients and manufacturers share depth 1 in the shipped corpus — and
    # flattening it to one name per depth would quietly stop exercising the case.
    by_depth = {folder.depth: set() for folder in CORPUS}
    for folder in CORPUS:
        by_depth[folder.depth].add(folder.level)
    assert any(len(named) > 1 for named in by_depth.values())


def test_asking_for_a_level_that_is_not_the_one_below_is_still_bounced():
    """The mirror of the enumeration case, and the one that fails silently. `Pleickner`
    holds machine types, not years, so "welche Jahre" is not asking for the list on
    offer — and suppressing the clarification would answer about whichever of two
    unrelated machines happened to rank. Only a corpus whose depths mean more than one
    thing can tell the two directions apart: with a single name per depth, one of them
    is always read as the other.
    """
    for question, named in (
        ("Welche Jahre gibt es zu Pleickner?", "Pleickner"),
        ("Welche Projekte gibt es zu ZM3K?", "ZM3K"),
        ("Welche Modelle gibt es bei Nordlicht?", "Nordlicht"),
    ):
        clarification = clarify(question, CORPUS)

        assert clarification is not None, question
        assert clarification.named == named

    # The same questions, each asking for the level that *is* below it, are answered.
    assert clarify("Welche Maschinentypen gibt es zu Pleickner?", CORPUS) is None
    assert clarify("Welche Modelle gibt es zu ZM3K?", CORPUS) is None
    assert clarify("Welche Jahre gibt es bei Nordlicht?", CORPUS) is None
