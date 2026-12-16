"""Asking back, when a question names a folder the corpus cannot resolve on its own.

This corpus is built so that a name often does *not* identify one thing: `B2BC` is a
model of two unrelated machines at two manufacturers, `XTC27` is a machine type at two
of them, and `Projekt Atlas` belongs to two clients. Answering such a question picks a
branch and sounds certain about it — the worst failure available here, because the
answer is fluent, cited, and about the wrong machine.

So the check is structural rather than semantic: the hierarchy already knows which
names it cannot tell apart, and it knows which folders have something below them. Two
situations are worth interrupting for:

* **ambiguous** — the name matches folders in more than one place. Answering would
  choose one silently.
* **underspecified** — the name matches one folder, that folder has children, and the
  question names none of them. The answer would be drawn from whichever child's
  documents happened to rank, which reads as a statement about the whole family.

Nothing here knows what a machine or a client *is*: it reads folder names, depths and
containment, so a corpus nested differently gets the same behaviour without a change.

Three things keep it from crying wolf. Names in a question **narrow each other** — asked
about `XTC27 B2BC`, only one `XTC27` has a `B2BC` under it and only one `B2BC` has an
`XTC27` above it, so neither is ambiguous any more. A question that is plainly *asking
to enumerate* ("welche Modelle gibt es…") is answered rather than bounced: the list it
wants is the answer, and demanding one of its items first would be absurd. And names
that **locate** rather than identify — `2023`, which every client carries — are never
what gets asked back, however many folders they match.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

_NON_WORD = re.compile(r"[^0-9a-z]+")
_GERMAN_FOLDING = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}

#: A question containing one of these is asking for a list, whatever the corpus holds
#: below the folder it names. Deliberately a short, readable list rather than a model
#: call: the check runs on every question before anything is retrieved, and a clarifier
#: that costs a round trip would be turned off.
ENUMERATING_CUES: tuple[str, ...] = ("liste", "uebersicht")

#: Endings that turn a level's name into the plural that asks for its members. German
#: forms the plural several ways and this does not know which a given noun takes, so it
#: generates all of them and matches on whole tokens: `Modell` reaches `Modelle` and
#: `Modellen`, `Variante` reaches `Varianten`, `Jahr` reaches `Jahre` — and none of them
#: reaches `Jahresbericht`, which a prefix test would have read as asking for the years.
_PLURAL_ENDINGS = ("e", "en", "n", "er", "s")


def _fold(text: str) -> str:
    lowered = text.casefold()
    for letter, replacement in _GERMAN_FOLDING.items():
        lowered = lowered.replace(letter, replacement)
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokens(text: str) -> tuple[str, ...]:
    """Folded word tokens. Splitting on non-alphanumerics is what makes `P6V` fail to
    match `P6VX` — a substring test would match it, and would answer a question about
    one model from the documents of another."""
    return tuple(token for token in _NON_WORD.split(_fold(text)) if token)


@dataclass(frozen=True)
class Folder:
    """One folder of the corpus, as the clarifier needs to see it."""

    name: str
    path: str
    depth: int
    #: Folder names from the top down to and including this one.
    ancestry: tuple[str, ...]
    children: tuple[str, ...]
    #: The inferred name of this depth — "Modell", "Projekt" — or None if unlabelled.
    level: str | None = None

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def branch(self) -> str:
        return self.ancestry[0] if self.ancestry else self.name


@dataclass(frozen=True)
class Choice:
    """One thing the user could have meant."""

    name: str
    path: str
    #: Where it sits, for a reader who needs to tell two identical names apart.
    context: str
    level: str | None = None
    #: The name with everything above it — the phrase that asks for *this* one.
    #:
    #: A clarification has to offer a way out, and the name alone often is not one:
    #: when `B2BC` is ambiguous, every choice offered for it is called `B2BC`, so
    #: asking again with one of those names returns the same clarification. Names in a
    #: question narrow each other, which is what makes the ancestry the escape —
    #: "Hagedorn XTC27 B2BC" resolves where "B2BC" cannot.
    qualified: str = ""


@dataclass(frozen=True)
class Clarification:
    """A question to put back to the user instead of guessing."""

    #: "ambiguous" or "underspecified" — which of the two situations this is.
    kind: str
    #: The word in the question that could not be resolved.
    named: str
    question: str
    choices: tuple[Choice, ...]

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(choice.path for choice in self.choices)


def _contains_run(asked: Sequence[str], needle: Sequence[str]) -> bool:
    """Whether `needle`'s tokens appear in `asked` as a consecutive whole-token run.

    The whole-token part is the point: a substring test finds `P6V` inside `P6VX` and
    `liste` inside `Ersatzteilliste`, and both mistakes are made of the same error.
    """
    if not needle:
        return False
    return any(
        tuple(asked[index : index + len(needle)]) == tuple(needle)
        for index in range(len(asked) - len(needle) + 1)
    )


def _named_in(question: str, folders: Sequence[Folder]) -> dict[str, list[Folder]]:
    """Folder names the question contains, each with every folder carrying that name.

    Matched on whole token runs, so a folder named `P6V` is found in "QH4L P6V" and a
    folder named `P6VX` is not.
    """
    asked = tokens(question)
    found: dict[str, list[Folder]] = {}
    for folder in folders:
        if _contains_run(asked, tokens(folder.name)):
            found.setdefault(folder.name, []).append(folder)
    return found


#: How much of two folders' child-name vocabularies must coincide before the level is
#: read as a shared axis rather than as a set of distinct things. Two clients that both
#: hold `2022/2023/2024` overlap completely; two machine types that happen to share one
#: model name overlap barely at all.
_SHARED_VOCABULARY = 0.5

#: How many names must sit *beside* a name before the level it occupies reads as an axis
#: on the strength of two branches alone. A two-member level is the hard case: with a
#: single neighbour each, "both manufacturers happen to hold the same two machine types"
#: has exactly the shape of a year axis, and nothing inside those two branches tells
#: them apart.
_MINIMUM_AXIS = 2

#: How many branches a two-member level must divide before it reads as an axis anyway.
#: What a coincidence cannot do is keep repeating: two manufacturers may happen to hold
#: the same two machine types, but a level that splits *every* branch the same way is
#: what an axis is, and a corpus carrying `2023/2024` under four clients is as ordinary
#: as one carrying `2022/2023/2024`. Requiring two members to span more branches than
#: three members need is what lets the thin case through without letting the coincidence
#: through with it. Below this the tie is still broken towards asking, because asking
#: back costs a question while suppressing costs a confident answer about the wrong
#: branch.
_THIN_AXIS_BRANCHES = 3


def _coordinate_names(folders: Sequence[Folder]) -> frozenset[str]:
    """Names that locate something rather than identify it — a year, a quarter, a region.

    A repeated name is normally a reason to ask back: two `B2BC` folders are two models
    at two manufacturers, and answering about either silently is the failure this module
    exists to prevent. But some levels repeat *by construction*: every client carries the
    same years, so `2023` matching four folders says nothing about which client is meant.
    Asking the user to pick one would refuse a question the corpus can answer whole.

    The two are told apart structurally, without knowing what a year is. A coordinate
    spans more than one branch, and at each occurrence the names standing *beside* it
    are substantially the same — that sameness is what makes it an axis every branch is
    divided along. `2023` stands beside `2022` and `2024` at every client; `XTC27` at
    two manufacturers stands beside different machine types at each, and stays a name
    worth asking about.
    """
    by_path = {folder.path: folder for folder in folders}

    def beside(folder: Folder) -> frozenset[str] | None:
        """The names sharing this folder's level, excluding the folder's own name.

        Excluding it is what makes the comparison say anything. A name is a sibling of
        itself, so it sits in every one of these vocabularies by construction and the
        intersection can never be empty — which inflates the overlap, and inflates it
        most where the vocabularies are smallest. Two manufacturers holding one machine
        type each, both named `XTC27`, would otherwise overlap *completely* and read as
        an axis. What decides is whether the names beside it coincide.
        """
        parent_path, _, _ = folder.path.rpartition("/")
        parent = by_path.get(parent_path)
        # Top-level folders have no parent in the index, so there is no vocabulary to
        # compare and nothing to read as an axis.
        if parent is None:
            return None
        return frozenset(parent.children) - {folder.name}

    occurrences: dict[str, list[Folder]] = {}
    for folder in folders:
        occurrences.setdefault(folder.name, []).append(folder)

    coordinates = set()
    for name, found in occurrences.items():
        if len(found) < 2 or len({folder.branch for folder in found}) < 2:
            continue
        vocabularies = [beside(folder) for folder in found]
        # No neighbours at all is no division, and nothing undivided is an axis. One
        # neighbour is a division, but a thin one, and it has to be repeated across more
        # branches before the repetition means anything.
        if any(not vocabulary for vocabulary in vocabularies):
            continue
        if any(len(vocabulary) < _MINIMUM_AXIS for vocabulary in vocabularies) and (
            len({folder.branch for folder in found}) < _THIN_AXIS_BRANCHES
        ):
            continue
        if all(
            len(first & second) >= _SHARED_VOCABULARY * len(first | second)
            for first, second in combinations(vocabularies, 2)
        ):
            coordinates.add(name)
    return frozenset(coordinates)


def _compatible(candidate: Folder, other: str, folders: Sequence[Folder]) -> bool:
    """Whether `candidate` can still be meant when the question also names `other`.

    True when the other name sits above it on its own path, or below it somewhere in
    its subtree. This is what lets two individually ambiguous names resolve each other.
    """
    if other == candidate.name:
        return True
    if other in candidate.ancestry:
        return True
    # The separator is what makes this a subtree test rather than a prefix test. Without
    # it `c/A/XTC27B/M9` sits inside `c/A/XTC27`, so a name under a *sibling* whose name
    # merely extends this one counts as narrowing to it — and this corpus is built out
    # of exactly those pairs: P6V beside P6VX, K4R beside K4RS, H3M beside H3MZ. It is
    # the mistake `tokens` avoids between words, made again between path segments.
    prefix = candidate.path + "/"
    return any(
        folder.name == other and folder.path.startswith(prefix) for folder in folders
    )


def _narrow(
    candidates: Sequence[Folder], others: Iterable[str], folders: Sequence[Folder]
) -> list[Folder]:
    narrowed = [
        candidate
        for candidate in candidates
        if all(_compatible(candidate, other, folders) for other in others)
    ]
    # Narrowing to nothing means the question combined names that never co-occur. The
    # unnarrowed set is the honest thing to offer — it is what the corpus does have.
    return narrowed or list(candidates)


def _plurals(level: str) -> frozenset[tuple[str, ...]]:
    """The token runs that ask for a level's members rather than for one of them.

    Only the plurals, never the bare level name: "Welches Modell ist das?" asks which
    one, which is precisely the question that has to be put back.
    """
    singular = tokens(level)
    if not singular:
        return frozenset()
    stem, last = singular[:-1], singular[-1]
    return frozenset(
        (*stem, last + ending) for ending in _PLURAL_ENDINGS
    )


def is_enumerating(question: str, level: str | None = None) -> bool:
    """Whether the question asks for the list the clarification would offer.

    `level` is the name of the level those choices sit on — "Modell", "Projekt". Naming
    it in the plural is what makes a question an enumeration here: the list is the
    answer, and demanding one of its items first would be absurd. Asking for *any* other
    list is not the same thing. "Welche Werkzeuge gibt es dazu?" about a machine type
    with two models is still a question about one of them, because the tools differ per
    model — answering it whole would describe a machine nobody asked about.

    Reading the level out of the corpus is also what keeps this from being a vocabulary.
    A list of German nouns cannot be completed and cannot travel: the cues it needs are
    exactly the level names a differently nested corpus would label itself with. A level
    whose inference failed has no name to offer, and the question is then put back where
    it would once have been answered — the direction this is willing to be wrong in.

    Phrases are matched the same way folder names are — on whole token runs. A substring
    test reads `liste` inside `Ersatzteilliste`, `Preisliste` and `Stueckliste`, and
    suppressing the clarification is the one direction that fails silently: the question
    goes on to be answered from whichever branch happened to rank. Missing a cue only
    costs an unnecessary ask-back, so this errs towards asking.
    """
    asked = tokens(question)
    if any(_contains_run(asked, tokens(cue)) for cue in ENUMERATING_CUES):
        return True
    if level is None:
        return False
    return any(_contains_run(asked, plural) for plural in _plurals(level))


def _choice(folder: Folder) -> Choice:
    return Choice(
        name=folder.name,
        path=folder.path,
        context=" › ".join(folder.ancestry[:-1]) or folder.name,
        level=folder.level,
        qualified=" ".join(folder.ancestry) or folder.name,
    )


def _child_choices(targets: Sequence[Folder], folders: Sequence[Folder]) -> list[Choice]:
    by_path = {folder.path: folder for folder in folders}
    choices = []
    for target in targets:
        for child in target.children:
            child_folder = by_path.get(f"{target.path}/{child}")
            if child_folder is not None:
                choices.append(_choice(child_folder))
    return choices


def _level_word(choices: Sequence[Choice], fallback: str) -> str:
    named = {choice.level for choice in choices if choice.level}
    return named.pop() if len(named) == 1 else fallback


def clarify(question: str, folders: Sequence[Folder]) -> Clarification | None:
    """The question to ask back, or None when the question resolves on its own.

    The *deepest* named folder decides: a question naming both a machine type and a
    model is a question about the model, and asking which type it belongs to would be
    answering a question nobody asked.
    """
    named = _named_in(question, folders)
    if not named:
        return None

    # Coordinates stay in `named` — they still narrow the candidates, and they still
    # count as naming a child further down — but the question is never *about* them,
    # so they cannot be what gets asked back.
    coordinates = _coordinate_names(folders)
    identifying = [name for name in named if name not in coordinates]
    if not identifying:
        return None

    deepest = max(identifying, key=lambda name: max(f.depth for f in named[name]))
    others = [name for name in named if name != deepest]
    targets = _narrow(named[deepest], others, folders)

    # Several places carry this name, and nothing in the question says which.
    if len(targets) > 1:
        children = _child_choices(targets, folders)
        named_children = {
            name for name in named if any(c.name == name for c in children)
        }
        if named_children:
            return None  # the question already names one of them
        choices = tuple(children or [_choice(target) for target in targets])
        word = _level_word(choices, "Treffer")
        occurrences = f"»{deepest}« kommt {len(targets)}-mal im Korpus vor."
        # When the choices are the matching folders themselves, one count describes
        # both the sentence and the list. When they are what lies *below* those
        # folders, the two differ — `XTC27` matches twice and offers five models — and
        # a single number would be read as counting the rows underneath it.
        request = (
            f"Darunter liegen {len(choices)} Einträge auf der Ebene {word} — "
            "bitte einen davon angeben:"
            if children
            else f"Bitte das gemeinte {word} angeben:"
        )
        return Clarification(
            kind="ambiguous",
            named=deepest,
            question=f"{occurrences} {request}",
            choices=choices,
        )

    target = targets[0]
    if target.is_leaf:
        return None
    if any(name in target.children for name in named):
        return None

    choices = tuple(_child_choices([target], folders))
    if not choices:
        return None
    word = _level_word(choices, "Eintrag")
    # After the choices are known, not before: whether the question is asking for a list
    # is only answerable against the list this would offer.
    if is_enumerating(question, word):
        return None  # the list below it *is* the answer
    return Clarification(
        kind="underspecified",
        named=target.name,
        question=(
            f"Zu »{target.name}« gibt es {len(choices)} Einträge "
            f"auf der Ebene {word}. Bitte einen davon angeben:"
        ),
        choices=choices,
    )
