"""The override is the demo's escape hatch: it exists so a bad inference does not
derail a live demo. Both of these units fail silently — an off-by-one in the
depth mapping labels every level with its neighbour's name, and a malformed model reply
would otherwise store a confidence the operator reads as trustworthy. Neither raises.

The grouping below fails the same way. A level belongs to the folders standing beside
each other, and one depth can hold several such sets — clients beside manufacturers make
depth 2 years under the one and machine types under the other. One name per depth is
then wrong for half the corpus, and wrong without a symptom: the label is what an answer
cites and what the clarifier reads to decide whether a question is asking for a list."""

import json

import pytest

from graph_rag.levels import (
    GROUP_LIMIT,
    LevelSample,
    apply_overrides,
    infer_levels,
    merge_samples,
    parse_group_inference,
    _SYSTEM_PROMPT,
    parse_inference,
    parse_level_names,
)


def _samples(*depths: int) -> list[LevelSample]:
    return [
        LevelSample(depth=depth, folder_count=4, distinct_count=4, names=["a", "b"])
        for depth in depths
    ]


def test_the_first_override_names_the_first_level_below_the_root():
    """The walked root is depth 0 and is not a level, so `Kunde,Jahr,Projekt` means
    depth 1, 2, 3 — not 0, 1, 2."""
    overridden, remaining = apply_overrides(["Kunde", "Jahr", "Projekt"], _samples(1, 2, 3))

    assert [(level.depth, level.name) for level in overridden] == [
        (1, "Kunde"),
        (2, "Jahr"),
        (3, "Projekt"),
    ]
    assert all(level.source == "override" for level in overridden)
    assert remaining == []


def test_depths_beyond_the_supplied_list_fall_back_to_inference():
    overridden, remaining = apply_overrides(["Kunde", "Jahr"], _samples(1, 2, 3, 4))

    assert [level.depth for level in overridden] == [1, 2]
    assert [sample.depth for sample in remaining] == [3, 4]


def test_no_overrides_leaves_every_level_to_inference():
    overridden, remaining = apply_overrides([], _samples(1, 2, 3))

    assert overridden == []
    assert [sample.depth for sample in remaining] == [1, 2, 3]


def test_more_overrides_than_levels_ignores_the_surplus():
    """An operator who pastes a four-level list at a three-level corpus should still
    get an ingest, not a crash and not a phantom level."""
    overridden, remaining = apply_overrides(["Kunde", "Jahr", "Projekt", "Phase"], _samples(1, 2))

    assert [level.depth for level in overridden] == [1, 2]
    assert remaining == []


def test_a_well_formed_reply_yields_its_name_and_confidence():
    assert parse_inference('{"name": "Jahr", "confidence": 0.92}') == ("Jahr", 0.92)


def test_a_confidence_is_coerced_into_a_number_in_range():
    """A model that answers 7, or answers "0.8" as a string, would otherwise render as
    a 700%-confident level on stage or crash the formatter mid-ingest."""
    assert parse_inference('{"name": "Jahr", "confidence": 7}')[1] == 1.0
    assert parse_inference('{"name": "Jahr", "confidence": -2}')[1] == 0.0
    assert parse_inference('{"name": "Jahr", "confidence": "0.8"}') == ("Jahr", 0.8)


def test_an_unusable_reply_reports_no_confidence_rather_than_guessing():
    """Whatever comes back, the operator must see a level they can distrust — never a
    crash partway through an ingest, and never a confident-looking default."""
    for reply in ('{"confidence": 0.9}', "not json at all", "{}", '{"name": ""}'):
        name, confidence = parse_inference(reply)
        assert name == "unbekannt"
        assert confidence == 0.0


def test_an_empty_level_name_is_rejected_rather_than_shifting_the_rest():
    """`--levels "Kunde,,Projekt"` must not quietly label the years "Projekt" — a
    silent mislabel is exactly what the override exists to rule out."""
    with pytest.raises(ValueError, match="empty level name"):
        parse_level_names("Kunde,,Projekt")
    with pytest.raises(ValueError, match="empty level name"):
        parse_level_names("Kunde,Jahr,")
    assert parse_level_names("Kunde, Jahr ,Projekt") == ["Kunde", "Jahr", "Projekt"]
    assert parse_level_names(None) == []


def _group(depth: int, names: list[str], *parents: str) -> LevelSample:
    return LevelSample(
        depth=depth,
        folder_count=len(names) * max(len(parents), 1),
        distinct_count=len(names),
        names=names,
        parents=parents or ("corpus",),
    )


class _Replies:
    """A chat model answering from a script, recording what it was asked."""

    def __init__(self, *replies: str) -> None:
        self._replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, *, json_object: bool = False) -> str:
        self.calls.append((system, user))
        return self._replies[min(len(self.calls) - 1, len(self._replies) - 1)]


def test_sibling_groups_with_the_same_names_are_one_level():
    """Four clients all holding 2022/2023/2024 are one level, not four: nothing here
    can tell them apart, and four calls could come back with four names."""
    merged = merge_samples(
        [
            _group(2, ["2022", "2023", "2024"], "corpus/Nordlicht"),
            _group(2, ["2022", "2023", "2024"], "corpus/Sanitas"),
            _group(2, ["XTC27", "QH4L"], "corpus/Hagedorn"),
        ]
    )

    assert [(sample.names, sample.parents) for sample in merged] == [
        (["2022", "2023", "2024"], ("corpus/Nordlicht", "corpus/Sanitas")),
        (["XTC27", "QH4L"], ("corpus/Hagedorn",)),
    ]
    assert merged[0].folder_count == 6


def test_groups_sharing_a_sample_but_not_a_size_stay_apart():
    """Two levels whose first names coincide are not the same vocabulary. The sample is
    all this sees, so the count is what keeps a truncated one from swallowing another."""
    wide = LevelSample(depth=2, folder_count=50, distinct_count=50, names=["a", "b"],
                       parents=("corpus/one",))
    narrow = LevelSample(depth=2, folder_count=2, distinct_count=2, names=["a", "b"],
                         parents=("corpus/two",))

    assert len(merge_samples([wide, narrow])) == 2


def test_one_depth_holding_two_kinds_of_folder_is_named_a_group_at_a_time():
    """The failure this exists to prevent: clients beside manufacturers make depth 2
    both `Jahr` and `Maschinentyp`, and one name for the depth is wrong for half the
    corpus — silently, because the label is what an answer cites."""
    model = _Replies(
        '{"gruppen": [{"gruppe": 1, "name": "Jahr", "confidence": 0.9},'
        ' {"gruppe": 2, "name": "Maschinentyp", "confidence": 0.8}]}'
    )

    levels = infer_levels(
        [
            _group(2, ["2022", "2023"], "corpus/Nordlicht", "corpus/Sanitas"),
            _group(2, ["XTC27", "QH4L"], "corpus/Hagedorn"),
        ],
        model,
    )

    assert {(level.name, level.parents) for level in levels} == {
        ("Jahr", ("corpus/Nordlicht", "corpus/Sanitas")),
        ("Maschinentyp", ("corpus/Hagedorn",)),
    }
    assert [level.confidence for level in levels] == [0.9, 0.8]


def test_the_groups_of_a_depth_cost_one_call_between_them():
    """Cost scales with depth, not with width — and side by side in one prompt is also
    what lets the model give two manufacturers' machine types the same name."""
    model = _Replies(
        '{"gruppen": [{"gruppe": 1, "name": "Maschinentyp", "confidence": 0.9},'
        ' {"gruppe": 2, "name": "Maschinentyp", "confidence": 0.9},'
        ' {"gruppe": 3, "name": "Maschinentyp", "confidence": 0.9}]}'
    )

    levels = infer_levels(
        [
            _group(2, ["XTC27"], "corpus/Hagedorn"),
            _group(2, ["NB7X"], "corpus/Pleickner"),
            _group(2, ["QH4L"], "corpus/Ostmark"),
        ],
        model,
    )

    assert len(model.calls) == 1
    assert {level.name for level in levels} == {"Maschinentyp"}


def test_a_depth_that_means_one_thing_is_asked_the_way_it_always_was():
    """A corpus whose depths each mean one thing must not be described — or cached —
    differently because the grouping exists."""
    model = _Replies('{"name": "Jahr", "confidence": 0.9}')

    levels = infer_levels([_group(2, ["2022", "2023"], "corpus/Nordlicht")], model)

    system, user = model.calls[0]
    assert "Gruppe" not in user
    assert system == _SYSTEM_PROMPT
    assert (levels[0].name, levels[0].parents) == ("Jahr", ("corpus/Nordlicht",))


def test_a_group_the_model_forgot_is_unnamed_rather_than_given_a_neighbours_name():
    model = _Replies('{"gruppen": [{"gruppe": 1, "name": "Jahr", "confidence": 0.9}]}')

    levels = infer_levels(
        [
            _group(2, ["2022"], "corpus/Nordlicht"),
            _group(2, ["XTC27"], "corpus/Hagedorn"),
        ],
        model,
    )

    unnamed = [level for level in levels if level.name == "unbekannt"]
    assert [level.parents for level in unnamed] == [("corpus/Hagedorn",)]
    assert unnamed[0].confidence == 0.0
    assert unnamed[0].note


def test_a_failed_call_leaves_that_depth_unnamed_without_losing_the_others():
    """A rate limit on the third depth must not cost the two already paid for."""

    class _Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system: str, user: str, *, json_object: bool = False) -> str:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("429 rate limited")
            return '{"name": "Kunde", "confidence": 0.9}'

    levels = infer_levels(
        [_group(1, ["Nordlicht"]), _group(2, ["2022"], "corpus/Nordlicht")], _Flaky()
    )

    assert [(level.depth, level.name) for level in levels] == [
        (1, "Kunde"),
        (2, "unbekannt"),
    ]
    assert levels[1].note == "429 rate limited"


def test_a_reply_that_could_not_be_read_says_so_even_for_a_single_group():
    """A depth holding one group takes the single-level prompt, and an unusable reply
    there used to produce `unbekannt` with no note at all — while a depth holding two
    got one per group. The report prints the red line only for levels that carry a
    note, so the most ordinary corpus shape, one meaning per depth, was the one whose
    failure never reached the operator; `unbekannt` still went into the graph and is
    still what an answer cites."""
    model = _Replies('{"foo": "bar"}')

    levels = infer_levels([_group(2, ["2022", "2023"], "corpus/Nordlicht")], model)

    assert [(level.name, level.confidence) for level in levels] == [("unbekannt", 0.0)]
    assert levels[0].note


def test_the_override_hint_never_offers_the_failure_as_the_fix():
    """The hint is printed exactly when a call went badly, so it is the likeliest line
    of the report to be pasted. A depth that could not be named has nothing to
    reproduce, and `unbekannt` pasted back becomes an override — authoritative, at full
    confidence, and quoted at the user as "auf der Ebene unbekannt"."""
    from graph_rag.cli import _levels_override_hint

    model = _Replies(
        '{"name": "Kunde", "confidence": 0.9}',
        '{"foo": "bar"}',
        '{"name": "Projekt", "confidence": 0.8}',
    )
    levels = infer_levels(
        [
            _group(1, ["Nordlicht"]),
            _group(2, ["2022"], "corpus/Nordlicht"),
            _group(3, ["Projekt Atlas"], "corpus/Nordlicht/2022"),
        ],
        model,
    )

    assert "unbekannt" in {level.name for level in levels}
    assert _levels_override_hint(levels) == "Kunde,Ebene2,Projekt"


def test_an_override_names_every_group_at_its_depth():
    """The operator names a depth; there is no vocabulary for groups they have never
    been shown, and half a depth left inferred would be the quiet mislabel again."""
    overridden, remaining = apply_overrides(
        ["Kunde", "Ebene2"],
        [
            _group(1, ["Nordlicht"]),
            _group(2, ["2022"], "corpus/Nordlicht"),
            _group(2, ["XTC27"], "corpus/Hagedorn"),
            _group(3, ["B2BC"], "corpus/Hagedorn/XTC27"),
        ],
    )

    assert [(level.depth, level.name, level.parents) for level in overridden] == [
        (1, "Kunde", ("corpus",)),
        (2, "Ebene2", ("corpus/Nordlicht",)),
        (2, "Ebene2", ("corpus/Hagedorn",)),
    ]
    assert [sample.depth for sample in remaining] == [3]


def test_groups_past_the_cap_take_a_name_only_when_every_described_one_agreed():
    """A corpus wider than one prompt still has to be labelled, but only from evidence:
    one name across everything described says the depth means one thing, and anything
    else leaves the rest unnamed so the question is put back."""
    groups = [_group(2, [f"code{index}"], f"corpus/{index}") for index in range(26)]
    agreed = _Replies(
        json.dumps(
            {
                "gruppen": [
                    {"gruppe": number, "name": "Maschinentyp", "confidence": 0.9}
                    for number in range(1, GROUP_LIMIT + 1)
                ]
            }
        )
    )

    levels = infer_levels(groups, agreed)

    assert len(agreed.calls) == 1
    assert {level.name for level in levels} == {"Maschinentyp"}
    assert sum(1 for level in levels if level.note) == 2

    split = _Replies(
        json.dumps(
            {
                "gruppen": [
                    {
                        "gruppe": number,
                        "name": "Jahr" if number == 1 else "Maschinentyp",
                        "confidence": 0.9,
                    }
                    for number in range(1, GROUP_LIMIT + 1)
                ]
            }
        )
    )

    levels = infer_levels(groups, split)

    assert sum(1 for level in levels if level.name == "unbekannt") == 2


def test_a_grouped_reply_is_read_by_the_number_the_model_gave():
    """Out of order, and with one group answered twice — reading by position would hand
    a group its neighbour's name, which is the mislabel this whole pass is about."""
    named = parse_group_inference(
        '{"gruppen": [{"gruppe": 2, "name": "Maschinentyp", "confidence": 0.8},'
        ' {"gruppe": 1, "name": "Jahr", "confidence": 2},'
        ' {"gruppe": 2, "name": "Baureihe", "confidence": 0.1},'
        ' {"gruppe": 9, "name": "Phase", "confidence": 0.5}]}',
        2,
    )

    assert named == {1: ("Jahr", 1.0), 2: ("Maschinentyp", 0.8)}


def test_a_grouped_reply_without_numbers_is_read_in_order():
    assert parse_group_inference(
        '[{"name": "Jahr", "confidence": 0.9}, {"name": "Modell"}]', 2
    ) == {1: ("Jahr", 0.9), 2: ("Modell", 0.0)}


def test_an_unusable_grouped_reply_names_nothing_rather_than_guessing():
    for reply in ("not json at all", "{}", '{"gruppen": "Jahr"}', "[]", '[{"name": ""}]'):
        assert parse_group_inference(reply, 2) == {}
