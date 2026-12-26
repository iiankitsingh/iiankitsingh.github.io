# Recorded source snapshots

The [research catalog](https://iiankitsingh.github.io/research/) links moving
public project repositories for discovery and separately pins an immutable
Git commit for each current catalog entry. The recorded observation date is
shown in [snapshots.json](snapshots.json) (IST). A snapshot is **not** a formal
release, DOI, peer-reviewed publication, institutional affiliation, or claim
that all code and data reproduce on every platform. These are independent
portfolio artifacts; see each pinned README for scope and attribution.

For source-level citation, identify the repository, full commit ID, and exact
file path. A result-specific link uses
`https://github.com/iiankitsingh/<repository>/blob/<commit>/<path>`.
The manifest includes each repository's exact commit and root tree ID and
three selected original files: the methods README, primary reference code,
and one archived result file. It does not enumerate every file or extension.

## Check local bytes without executing project code

Obtain the public repository at the recorded commit (not necessarily today's
main). Keep the local checkout folders named with the repository slugs.
Alternatively, save the three exact pinned files using their relative paths
under each corresponding project folder. Preserve the original bytes; do
not copy displayed HTML or normalize line endings.

Example layout:
```text
my-copies/
  integer-boundary-conformance-lab/
    README.md
    study.py
    results/results.json
```

From a checkout of this site:
```sh
python3 tools/verify_research_snapshots.py /path/to/my-copies --project integer-boundary-conformance-lab
python3 tools/verify_research_snapshots.py /path/to/all-nine-copies
```

The verifier makes no network requests, executes none of the research code,
and writes no files. It checks exact byte count, SHA-256, and the Git blob
identity of listed files; missing or mismatched selected files cause a
nonzero exit. The Git blob identity hashes the standard Git blob header and
bytes; SHA-256 is independently recorded. A match verifies local byte
identity only, not research claims, complete checkout provenance, authorship,
or the reproducibility of analysis. To reproduce a specific study, use the
instructions, dependencies, data attribution and limits in that pinned
project instead.

To maintain this index, validate published commit identities and file bytes
before updating the manifest. Record a new observed date and regenerate using:
```sh
python3 tools/build_research_index.py
python3 tools/build_research_index.py --check
python3 -m unittest discover -s tests -v
```

Do not silently replace the recorded commit just because a branch moved.
When changing the catalog's project membership, update the corresponding
snapshot records and links deliberately. No full project source, data,
or analysis output is redistributed by this manifest.
