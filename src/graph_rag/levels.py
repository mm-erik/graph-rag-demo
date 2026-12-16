"""What each depth of the hierarchy *means*.

Ticket 04 models folders generically — one node type at every depth — which is what
makes a corpus of arbitrary depth work without configuration. The cost of that decision
is that the graph no longer records that depth 1 is a client and depth 2 a year. This
module recovers it: one model call per *depth*, inspecting the sibling folder names at
that depth, never one call per folder.

What a depth means is not always one thing. A level is a property of a set of folders
standing beside each other, and one depth can hold several such sets: this corpus keeps
clients and manufacturers side by side at depth 1, so depth 2 is years under the one and
machine types under the other. Naming the depth as a whole has to be wrong for one of
them — and wrong silently, since the label is what an answer cites and what the
clarifier reads to decide whether a question is asking for a list. So the unit named
here is the *sibling group*, and the groups of one depth are named together in a single
call: side by side is also what makes the model name two manufacturers' machine types
alike, where separate calls could return "Baureihe" for one and "Maschinentyp" for the
other.

An explicit ordered list of level names bypasses the model entirely for the depths it
covers. That is the escape hatch for a bad inference during a live demo, so it must
genuinely skip the call rather than bias the prompt.

The model client is injected as a protocol; nothing here constructs one.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

#: Enough sibling names to characterise a level, few enough to keep the prompt cheap.
#: A level with 400 folders is not better understood from 400 names than from 40.
SAMPLE_LIMIT = 40

#: Names shown per group when a depth holds several of them. What a group *is* reads off
#: a handful of its names; the prompt's job there is to tell the groups apart, not to
#: characterise each exhaustively, and a depth with twenty groups would otherwise carry
#: twenty full samples.
GROUP_SAMPLE_LIMIT = 8

#: Groups described in one prompt. The cap is what keeps the promise that cost scales
#: with the depth of a corpus rather than its width: a corpus whose every machine type
#: holds a differently-named set of models has one group per machine type, and all of
#: them in one prompt is no longer one call per level in any meaningful sense.
GROUP_LIMIT = 24

LevelSource = Literal["override", "inferred"]


@dataclass(frozen=True)
class LevelSample:
    """One group of folders standing beside each other, as read back from the graph.

    A group is the children of one parent, merged with every other group at its depth
    carrying the same names — four clients that all hold `2022/2023/2024` are one level,
    not four, and asking the model four times would both cost four calls and let the
    four answers disagree.
    """

    depth: int
    folder_count: int
    distinct_count: int
    names: list[str]
    #: Paths of the parents whose children this group describes. The write needs them:
    #: a name now belongs to these folders, not to everything at their depth.
    parents: tuple[str, ...] = ()


@dataclass(frozen=True)
class Level:
    depth: int
    name: str
    confidence: float
    source: LevelSource
    #: The parent paths whose children carry this name — one sibling group, or several
    #: that could not be told apart. Empty means no folder is labelled: a level has to
    #: say *which* folders it names, and a depth is not an answer to that.
    parents: tuple[str, ...] = ()
    #: Why this level is unnamed, when the call for it failed. Carried rather than
    #: raised: losing the levels that *did* resolve — and the calls already paid for —
    #: because the fourth one hit a rate limit is not an outcome worth having mid-demo.
    note: str | None = None


class ChatModel(Protocol):
    """The chat-tier model. Low volume, and its output is visible to the audience."""

    def complete(self, system: str, user: str, *, json_object: bool = False) -> str: ...


def parse_level_names(raw: str | None) -> list[str]:
    """The operator's `--levels` string as an ordered list of names.

    An empty segment is rejected rather than dropped. Silently skipping it would shift
    every later name up a level — `"Kunde,,Projekt"` would label the years "Projekt" —
    which is precisely the quiet mislabelling the override exists to rule out.
    """
    if not raw:
        return []
    names = [name.strip() for name in raw.split(",")]
    if not all(names):
        raise ValueError(
            f"empty level name in {raw!r}; name every level up to the deepest one you "
            "want to fix"
        )
    return names


def apply_overrides(
    overrides: Sequence[str], samples: Sequence[LevelSample]
) -> tuple[list[Level], list[LevelSample]]:
    """Split the levels into those the operator named and those left to infer.

    The nth override names the nth level *below the walked root*: the root is depth 0
    and is the corpus itself, not a level of it, so `Kunde,Jahr,Projekt` means depths
    1, 2 and 3. Overrides past the last real depth are dropped rather than inventing a
    level that does not exist.
    """
    ordered = sorted(samples, key=lambda sample: sample.depth)
    depths = sorted({sample.depth for sample in ordered})
    # The override names a *depth*, and every group at that depth takes the name: an
    # operator writing `Kunde,Jahr,Projekt` is correcting the inference wholesale, and
    # a list that could only name some of a depth's groups would need a vocabulary for
    # groups the operator has never been shown.
    by_depth = dict(zip(depths, overrides))
    named = [
        Level(
            depth=sample.depth,
            name=by_depth[sample.depth],
            confidence=1.0,
            source="override",
            parents=sample.parents,
        )
        for sample in ordered
        if sample.depth in by_depth
    ]
    remaining = [sample for sample in ordered if sample.depth not in by_depth]
    return named, remaining


def merge_samples(samples: Sequence[LevelSample]) -> list[LevelSample]:
    """Sibling groups at one depth that carry the same names, as one group.

    Two folders holding the same set of child names cannot be told apart by anything
    this module can see, and naming them separately would cost a second description in
    the prompt and allow two answers where there is one question. Every client holding
    `2022/2023/2024` collapses to a single group spanning all of them.

    Merged on the sampled names together with how many distinct names the group really
    has: two groups whose first forty names coincide but whose totals differ are not
    the same vocabulary, and the sample alone cannot see the difference.
    """
    merged: dict[tuple, LevelSample] = {}
    for sample in sorted(samples, key=lambda sample: (sample.depth, sample.parents)):
        key = (sample.depth, sample.distinct_count, tuple(sample.names))
        found = merged.get(key)
        if found is None:
            merged[key] = sample
            continue
        merged[key] = LevelSample(
            depth=found.depth,
            folder_count=found.folder_count + sample.folder_count,
            distinct_count=found.distinct_count,
            names=found.names,
            parents=found.parents + sample.parents,
        )
    return sorted(
        merged.values(), key=lambda sample: (sample.depth, -sample.folder_count, sample.names)
    )


#: What an unusable reply becomes. German, like the corpus and every prompt here, and
#: paired with zero confidence so the operator sees a level they can distrust rather
#: than a plausible-looking guess.
UNKNOWN_LEVEL = "unbekannt"


def parse_inference(reply: str) -> tuple[str, float]:
    """The level name and confidence in a model reply.

    Total: any reply at all yields a usable pair. A model that returns prose, truncated
    JSON or an empty object must not abort an ingest halfway through, and must not be
    rewarded with a default confidence that reads as trustworthy.
    """
    try:
        payload = json.loads(reply)
    except (json.JSONDecodeError, TypeError):
        return UNKNOWN_LEVEL, 0.0
    if not isinstance(payload, dict):
        return UNKNOWN_LEVEL, 0.0

    name = str(payload.get("name") or "").strip()
    if not name:
        return UNKNOWN_LEVEL, 0.0

    try:
        confidence = float(payload.get("confidence"))
    except (TypeError, ValueError):
        return name, 0.0
    return name, min(1.0, max(0.0, confidence))


# German, per the project convention: the corpus is German, every other prompt in this
# project is German, and these names are read out in German answers downstream ("aus dem
# Projekt Atlas des Kunden Nordlicht, 2023") rather than recited as a path.
_SYSTEM_PROMPT = (
    "Du analysierst die Ordnerstruktur eines Dokumentenarchivs. "
    "Auf jeder Ebene der Hierarchie stehen gleichartige Ordner nebeneinander. "
    "Benenne, was diese Ebene bedeutet — ein einzelnes Substantiv im Singular, "
    "zum Beispiel 'Kunde', 'Jahr', 'Projekt', 'Abteilung', 'Region' oder 'Phase'. "
    "Gib ausserdem an, wie sicher du dir bist. "
    'Antworte ausschliesslich als JSON: {"name": "<Substantiv>", "confidence": <0.0 bis 1.0>}'
)


def _user_prompt(sample: LevelSample) -> str:
    lines = [
        f"Ebene {sample.depth} der Hierarchie.",
        (
            f"{sample.folder_count} Ordner auf dieser Ebene, "
            f"{sample.distinct_count} verschiedene Namen."
        ),
        "Beispiele für Ordnernamen auf dieser Ebene:",
        *(f"- {name}" for name in sample.names),
    ]
    if sample.distinct_count > len(sample.names):
        lines.append(f"... und {sample.distinct_count - len(sample.names)} weitere.")
    return "\n".join(lines)


_GROUP_SYSTEM_PROMPT = (
    "Du analysierst die Ordnerstruktur eines Dokumentenarchivs. "
    "Auf dieser Ebene der Hierarchie stehen mehrere Gruppen gleichartiger Ordner "
    "nebeneinander, die nicht alle dasselbe bedeuten — unter dem einen Oberordner "
    "liegen Jahre, unter dem anderen Maschinentypen. "
    "Benenne jede Gruppe einzeln — ein einzelnes Substantiv im Singular, "
    "zum Beispiel 'Kunde', 'Jahr', 'Projekt', 'Abteilung', 'Region' oder 'Phase'. "
    "Gruppen mit derselben Bedeutung bekommen denselben Namen, auch wenn ihre "
    "Ordnernamen nichts gemeinsam haben. "
    "Gib je Gruppe an, wie sicher du dir bist. "
    'Antworte ausschliesslich als JSON: {"gruppen": [{"gruppe": <Nummer>, '
    '"name": "<Substantiv>", "confidence": <0.0 bis 1.0>}]}'
)

#: How many parent names are quoted to place a group. Enough to say where the group
#: sits — "unter Hagedorn Verfahrenstechnik" is most of what makes `XTC27, QH4L, VR88D`
#: readable as machine types — without pasting four hundred client names into a prompt.
_PARENTS_SHOWN = 3


def _parent_names(sample: LevelSample) -> str:
    shown = [path.rsplit("/", 1)[-1] for path in sample.parents[:_PARENTS_SHOWN]]
    rest = len(sample.parents) - len(shown)
    quoted = ", ".join(f"»{name}«" for name in shown)
    return f"{quoted} und {rest} weiteren" if rest else quoted


def _group_user_prompt(depth: int, groups: Sequence[LevelSample]) -> str:
    lines = [
        f"Ebene {depth} der Hierarchie, {len(groups)} Gruppen.",
    ]
    for number, group in enumerate(groups, start=1):
        shown = group.names[:GROUP_SAMPLE_LIMIT]
        lines.append("")
        lines.append(
            f"Gruppe {number} — {group.folder_count} Ordner unter "
            f"{_parent_names(group)}:"
        )
        lines.extend(f"- {name}" for name in shown)
        if group.distinct_count > len(shown):
            lines.append(f"... und {group.distinct_count - len(shown)} weitere.")
    return "\n".join(lines)


def parse_group_inference(reply: str, groups: int) -> dict[int, tuple[str, float]]:
    """The name and confidence per group number in a model reply, 1-based.

    Total in both directions, like `parse_inference`: an unusable reply yields no
    entries rather than an exception, and a group the model forgot — or numbered past
    the groups it was shown — simply has none. The caller turns a missing entry into an
    unnamed level, which is the outcome an operator can see and distrust.
    """
    try:
        payload = json.loads(reply)
    except (json.JSONDecodeError, TypeError):
        return {}
    if isinstance(payload, dict):
        for key in ("gruppen", "groups", "levels", "ebenen"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        return {}

    named: dict[int, tuple[str, float]] = {}
    for position, entry in enumerate(payload, start=1):
        if not isinstance(entry, dict):
            continue
        # The model's own numbering where it gave one, its reply order where it did
        # not: a reply that drops the key but keeps the order is still usable, and
        # guessing wrong here would hand a group its neighbour's name.
        try:
            number = int(entry.get("gruppe", entry.get("group", position)))
        except (TypeError, ValueError):
            number = position
        name = str(entry.get("name") or "").strip()
        if not name or not 1 <= number <= groups or number in named:
            continue
        try:
            confidence = min(1.0, max(0.0, float(entry.get("confidence"))))
        except (TypeError, ValueError):
            confidence = 0.0
        named[number] = (name, confidence)
    return named


def _not_named(depth: int, number: int, groups: int) -> str:
    """Why a group has no name, said so an operator can tell the two cases apart.

    One group at a depth means the whole reply for it was unusable; several mean the
    reply was read but this one was missing from it, and naming the group is then the
    only way to say which part of the depth is unlabelled.
    """
    if groups == 1:
        return f"the model's reply for depth {depth} could not be read"
    return f"group {number} of depth {depth} was not named"


def _unnamed(group: LevelSample, note: str | None) -> Level:
    return Level(
        depth=group.depth,
        name=UNKNOWN_LEVEL,
        confidence=0.0,
        source="inferred",
        parents=group.parents,
        note=note,
    )


def _name_one_depth(
    depth: int, groups: Sequence[LevelSample], model: ChatModel
) -> list[Level]:
    """Name every group at one depth, in one call.

    One group is the ordinary case and keeps the single-level prompt exactly as it was,
    so a corpus whose depths each mean one thing is described to the model — and cached
    — the way it always was.
    """
    # Largest first, so the cap drops the groups describing the fewest folders.
    shown = sorted(groups, key=lambda group: (-group.folder_count, group.names))
    shown, dropped = shown[:GROUP_LIMIT], shown[GROUP_LIMIT:]

    try:
        if len(shown) == 1:
            reply = model.complete(
                _SYSTEM_PROMPT, _user_prompt(shown[0]), json_object=True
            )
            name, confidence = parse_inference(reply)
            # A reply that could not be read is a level that was not named, which is
            # the same outcome the branch below reaches by leaving a group out of
            # `named` — so it has to leave by the same door. Building a `Level` named
            # `UNKNOWN_LEVEL` here instead gave it no note, and the report only prints
            # the red line for levels that carry one: the most ordinary corpus shape,
            # one meaning per depth, was the one whose failure went unreported while
            # `unbekannt` still reached the graph and was quoted back at the user.
            named = {} if name == UNKNOWN_LEVEL else {1: (name, confidence)}
        else:
            reply = model.complete(
                _GROUP_SYSTEM_PROMPT,
                _group_user_prompt(depth, shown),
                json_object=True,
            )
            named = parse_group_inference(reply, len(shown))
    # Deliberately broad, as in `mistral_check`: a transport failure is a level we
    # cannot name, not an ingest we have to abandon.
    except Exception as error:  # noqa: BLE001
        return [_unnamed(group, str(error)) for group in groups]

    levels = [
        Level(
            depth=depth,
            name=named[number][0],
            confidence=named[number][1],
            source="inferred",
            parents=group.parents,
        )
        if number in named
        else _unnamed(group, _not_named(depth, number, len(shown)))
        for number, group in enumerate(shown, start=1)
    ]
    if not dropped:
        return levels

    # The groups past the cap were never described, so there is no reply to read them
    # out of. One name across everything that *was* described is evidence the depth
    # means one thing, and extending it is better than leaving most of a wide corpus
    # unlabelled; anything else leaves them unnamed, which puts the question back
    # rather than answering it under a borrowed noun.
    agreed = {level.name for level in levels}
    if len(agreed) == 1 and UNKNOWN_LEVEL not in agreed:
        name = agreed.pop()
        confidence = min(level.confidence for level in levels)
        note = (
            f"{len(dropped)} further group(s) at depth {depth} were not described to "
            f"the model; they take the name every described group agreed on"
        )
        levels.extend(
            Level(
                depth=depth,
                name=name,
                confidence=confidence,
                source="inferred",
                parents=group.parents,
                note=note,
            )
            for group in dropped
        )
        return levels
    levels.extend(
        _unnamed(
            group,
            f"more than {GROUP_LIMIT} groups at depth {depth}; this one was not "
            "described to the model and the described ones disagreed",
        )
        for group in dropped
    )
    return levels


def infer_levels(
    samples: Sequence[LevelSample],
    model: ChatModel | None,
    overrides: Sequence[str] = (),
) -> list[Level]:
    """Name every level, by override where given and by one model call per depth else.

    Cost scales with the *depth* of the corpus, not with the number of folders in it:
    a four-level corpus of a thousand folders costs four calls however many sibling
    groups those depths turn out to hold, and fewer when the operator has supplied
    overrides. `model` may be None exactly when the overrides
    cover every level — the escape hatch has to work without a usable API key, which is
    most of the point of it.
    """
    named, remaining = apply_overrides(overrides, samples)
    if remaining and model is None:
        raise ValueError(
            f"no chat model given, but depths {sorted({s.depth for s in remaining})} "
            "are not covered by the supplied level names"
        )
    by_depth: dict[int, list[LevelSample]] = {}
    for sample in remaining:
        by_depth.setdefault(sample.depth, []).append(sample)
    for depth, groups in sorted(by_depth.items()):
        named.extend(_name_one_depth(depth, groups, model))
    return sorted(named, key=lambda level: (level.depth, level.name, level.parents))
