"""Reading the groups of sibling folder names in a tree, and writing back what they mean.

Both halves work off the depth recorded *in the graph*, never the depth the walk
happened to produce. The two disagree whenever a subdirectory of an already-ingested
tree is ingested on its own, and writing a level name by the walk's depth would then
label the wrong folders — silently, which is the failure mode this project cannot
afford.

Both work a *sibling group* at a time — the children of one parent — never a depth as a
whole. One depth can hold more than one kind of folder, and this corpus is built that
way: clients beside manufacturers at depth 1 makes depth 2 years under the one and
machine types under the other, so a single name per depth is necessarily wrong for half
of it. `graph_rag.levels` says more about why that mislabelling is silent.

Both are also scoped to *one tree*: the one containing the walked root. A level is a
property of a hierarchy, not of the database. Two unrelated corpora ingested into the
same graph have their own meanings for depth 1 — one's clients are another's regions —
and sampling across both would describe neither and then stamp the answer onto both.

The driver is injected; nothing here constructs one.
"""

from __future__ import annotations

from dataclasses import dataclass

from neo4j import Driver

from graph_rag.levels import SAMPLE_LIMIT, Level, LevelSample, merge_samples

# The tree the walked root belongs to: the walked root may itself be a subdirectory of
# a larger ingested hierarchy, in which case the levels to name are the whole tree's.
_TREE = """
MATCH (walked:Folder {path: $root})
MATCH (top:Folder)-[:CONTAINS*0..]->(walked)
WHERE NOT (:Folder)-[:CONTAINS]->(top)
"""

# Grouped by parent, not by depth: what a set of folders means is a property of the
# folders standing beside each other, and one depth can hold several such sets — clients
# and manufacturers side by side make depth 2 years under the one and machine types
# under the other. Reading the depth whole would average the two into one sample and
# then stamp one name onto both.
#
# ORDER BY before collect fixes the sample: the same corpus yields the same prompt, so
# re-running an ingest cannot relabel a level because a different 40 names were drawn.
# Depth 0 is excluded — it is the tree's root, the corpus itself rather than a level of
# it, and the folder an operator's `--levels` list never means. It still appears as a
# *parent*, which is what gives the folders at depth 1 a group of their own.
_READ_SAMPLES = (
    _TREE
    + """
MATCH (top)-[:CONTAINS*0..]->(parent:Folder)-[:CONTAINS]->(f:Folder)
WHERE f.depth > 0
WITH parent.path AS parent, f.depth AS depth, f.name AS name ORDER BY name
WITH depth, parent, count(name) AS folder_count, collect(DISTINCT name) AS names
RETURN depth, parent, folder_count,
       size(names) AS distinct_count, names[0..$limit] AS sample
ORDER BY depth, parent
"""
)

# Matched by the group's parents rather than by depth. A level names *these* folders:
# stamping every folder at the depth is what made one tree's years and another's
# machine types share a label, and the label is what an answer cites and what the
# clarifier reads to decide whether a question is asking for a list.
_WRITE_LEVELS = (
    _TREE
    + """
UNWIND $levels AS level
MATCH (top)-[:CONTAINS*0..]->(parent:Folder)-[:CONTAINS]->(f:Folder)
WHERE parent.path IN level.parents AND f.depth = level.depth
SET f.inferred_level_name = level.name,
    f.inferred_level_confidence = level.confidence
RETURN count(f) AS folders
"""
)


def read_level_samples(
    driver: Driver, database: str, root: str, limit: int = SAMPLE_LIMIT
) -> list[LevelSample]:
    """One sample per group of sibling folders in `root`'s tree — the cheapest possible
    input to the model: the names, how many folders there are, and how many are
    distinct.

    Groups carrying the same names are merged here rather than left to the caller: one
    group per parent is the shape the graph has, and the shape worth naming is one group
    per *meaning*. Four clients all holding `2022/2023/2024` are one level, and the
    merge is what keeps the number of groups a depth costs down to the number of
    distinct vocabularies in it.
    """
    records, _, _ = driver.execute_query(
        _READ_SAMPLES, {"root": root, "limit": limit}, database_=database
    )
    return merge_samples(
        [
            LevelSample(
                depth=record["depth"],
                folder_count=record["folder_count"],
                distinct_count=record["distinct_count"],
                names=list(record["sample"]),
                parents=(record["parent"],),
            )
            for record in records
        ]
    )


def write_levels(driver: Driver, database: str, root: str, levels: list[Level]) -> int:
    """Stamp each level's name and confidence onto the folders it names — the children
    of its parents, at its depth, within `root`'s tree.

    A level carrying no parents labels nothing. That is the honest reading of it: it
    was never tied to any group of folders, and spreading it across the depth is
    exactly the mislabelling the parents exist to prevent.

    Returns the number of folder nodes labelled.
    """
    if not levels:
        return 0
    payload = [
        {
            "depth": level.depth,
            "name": level.name,
            "confidence": level.confidence,
            "parents": list(level.parents),
        }
        for level in levels
        if level.parents
    ]
    if not payload:
        return 0
    records, _, _ = driver.execute_query(
        _WRITE_LEVELS, {"root": root, "levels": payload}, database_=database
    )
    return records[0]["folders"] if records else 0


@dataclass(frozen=True)
class StoredLevel:
    """What a depth of the hierarchy was decided to mean, as the graph now holds it.

    Read back rather than recomputed: the operator endpoint and `status` report what
    an answer will actually cite, and a second inference run to find out would both
    cost a model call and be able to disagree with the stored labels.
    """

    depth: int
    #: None when these folders were never labelled — inference skipped, or failed.
    name: str | None
    confidence: float | None
    #: Folders at this depth carrying this label — not necessarily all of them, since a
    #: depth holding several kinds of folder is labelled a group at a time.
    folders: int


# Grouped by name as well as by depth, so a depth that means more than one thing shows
# up as a row per meaning rather than as whichever one the aggregation happened to keep.
# Two kinds of disagreement land here: two unrelated trees in one database, and one tree
# holding clients beside manufacturers, whose depth 2 is both `Jahr` and `Maschinentyp`.
# Depth 0 is the corpus root, not a level of it.
_READ_LEVELS = """
MATCH (f:Folder) WHERE f.depth > 0
WITH f.depth AS depth, f.inferred_level_name AS name,
     f.inferred_level_confidence AS confidence, count(*) AS folders
RETURN depth, name, confidence, folders
ORDER BY depth, folders DESC, name
"""


def read_levels(driver: Driver, database: str) -> list[StoredLevel]:
    """The inferred level names stamped on the hierarchy, one row per depth and name.

    Database-wide, unlike the two reads above, and deliberately: this answers an
    operator asking what the graph currently holds, and there is no walked root to
    scope it to. A depth meaning two things — two unrelated corpora, or one tree with
    clients beside manufacturers — therefore shows up as two rows rather than as one
    averaged answer, which is the honest report and the one that makes the split
    visible.
    """
    records, _, _ = driver.execute_query(_READ_LEVELS, database_=database)
    return [
        StoredLevel(
            depth=record["depth"],
            name=record["name"],
            confidence=record["confidence"],
            folders=record["folders"],
        )
        for record in records
    ]
