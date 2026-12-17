# History rewrite, 2026-12-17

The history of this repository was rewritten and force-pushed on 2026-12-17.
Every commit id changed. Branch and tag names did not.

What changed in a commit: its author and committer metadata was normalised,
and where a commit message quotes a commit id of this repository, it now
quotes the new id. Commit signatures were not carried over.
No file content changed: every new commit has the same tree as the commit it
replaces, so the tree id in the map holds for both.
Dates, parents and messages are otherwise as they were.

Commit ids written down before that date refer to the old history. That
includes ids inside this repository's own records, ledgers and evidence
files, which were not edited, and ids recorded in other repositories.

`history-rewrite-2026-12.map` translates them, one commit per line:

    <old id> <new id> <tree id>

To translate an id, full or abbreviated:

    grep '^<old id>' docs/history-rewrite-2026-12.map

A lock file or workflow that pins this repository by commit id needs the new
id; the old commits are no longer part of any branch or tag.

## What the tests can still check

The sealed run records (`runs/ledger.jsonl`, `.ket/cas`) and
`configs/split_pins.yml` name commits by their old ids and were not edited.
`tests/test_split_binding.py` translates an old id through the map before it
asks git anything.

Checked on every run: each new id in the map is a commit in this repository
with the tree the map lists, and the map is one-to-one.

Not checkable from this repository: that a given old id was replaced by the
new id on its line. The old commits are gone from it, so that step rests on
the map. Someone who holds a clone made before 2026-12-17 can check it:

    git rev-parse <old id>^{tree}     # in the old clone

must print the tree id on that id's line in the map, and
`git log -1 --format='%ad %s' <id>` must print the same date and subject for
the old id in the old clone and the new id here.
