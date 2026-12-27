#!/usr/bin/env python3
"""Offline verification of selected public research artifact bytes."""
from pathlib import Path, PurePosixPath
from datetime import date
import argparse
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research" / "snapshots.json"
CATALOG = ROOT / "research" / "projects.json"
SCHEMA = "research-source-snapshots-v1"
ROLES = {"methods-readme", "reference-code", "selected-results"}
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
COMPONENT = re.compile(r"[A-Za-z0-9_.-]+\Z")


def valid_path(path):
    if not isinstance(path, str):
        return False
    parts = path.split("/")
    return (path == PurePosixPath(path).as_posix()
            and all(COMPONENT.fullmatch(p) and p not in (".", "..") for p in parts))


def validate(manifest, sections):
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "observed_date_ist", "projects"}:
        raise ValueError("Invalid snapshot manifest fields")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unknown snapshot schema")
    if not isinstance(manifest["observed_date_ist"], str):
        raise ValueError("Expected observed date in IST")
    if date.fromisoformat(manifest["observed_date_ist"]).isoformat() != manifest["observed_date_ist"]:
        raise ValueError("Expected ISO observed date")
    expected = {p["slug"] for s in sections for p in s["projects"]}
    projects = manifest["projects"]
    if not isinstance(projects, list):
        raise ValueError("Expected snapshot project list")
    actual = set()
    for snapshot in projects:
        if not isinstance(snapshot, dict) or set(snapshot) != {"slug", "commit", "tree", "artifacts"}:
            raise ValueError("Invalid project snapshot fields")
        slug = snapshot["slug"]
        if not isinstance(slug, str) or not SLUG.fullmatch(slug) or slug in actual:
            raise ValueError("Invalid or duplicate snapshot slug")
        actual.add(slug)
        for field in ("commit", "tree"):
            if not isinstance(snapshot[field], str) or not HEX40.fullmatch(snapshot[field]):
                raise ValueError(f"{slug}: invalid {field} identity")
        if snapshot["commit"] == snapshot["tree"]:
            raise ValueError(f"{slug}: commit and tree must identify distinct Git object types")
        artifacts = snapshot["artifacts"]
        if not isinstance(artifacts, list) or len(artifacts) != len(ROLES):
            raise ValueError(f"{slug}: expected three selected artifacts")
        roles, paths = set(), set()
        for artifact in artifacts:
            if not isinstance(artifact, dict) or set(artifact) != {"role", "path", "bytes", "sha256", "git_blob_sha1"}:
                raise ValueError(f"{slug}: invalid artifact fields")
            role, path = artifact["role"], artifact["path"]
            if not isinstance(role, str) or role not in ROLES or role in roles:
                raise ValueError(f"{slug}: invalid or duplicate role")
            if not valid_path(path) or path in paths:
                raise ValueError(f"{slug}: invalid or duplicate artifact path")
            if role == "methods-readme" and path != "README.md":
                raise ValueError(f"{slug}: methods README must reference README.md")
            if type(artifact["bytes"]) is not int or artifact["bytes"] <= 0:
                raise ValueError(f"{slug}: invalid artifact size")
            for field, pattern in (("sha256", HEX64), ("git_blob_sha1", HEX40)):
                if not isinstance(artifact[field], str) or not pattern.fullmatch(artifact[field]):
                    raise ValueError(f"{slug}: invalid {field}")
            roles.add(role)
            paths.add(path)
    if actual != expected:
        raise ValueError("Snapshot projects do not exactly match the research catalog")
    return {p["slug"]: p for p in projects}


def verify(root, projects):
    """Read only the listed local files. Return status for each selected artifact."""
    root = root.resolve()
    records = []
    for slug, snapshot in projects.items():
        for artifact in snapshot["artifacts"]:
            path = root / slug / artifact["path"]
            record = {"slug": slug, "path": artifact["path"], "status": "match"}
            try:
                resolved = path.resolve()
                if root not in resolved.parents or not resolved.is_file():
                    raise OSError("Selected file is missing or outside verification root")
                data = resolved.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if (len(data), digest, blob) != (artifact["bytes"], artifact["sha256"], artifact["git_blob_sha1"]):
                    record["status"] = "mismatch"
            except OSError:
                record["status"] = "missing_or_unreadable"
            records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("copies", type=Path, help="Folder with local <repository>/<artifact> copies")
    parser.add_argument("--project", help="Verify just one explicitly selected repository")
    args = parser.parse_args()
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        sections = json.loads(CATALOG.read_text(encoding="utf-8"))
        projects = validate(manifest, sections)
        if args.project:
            if args.project not in projects:
                raise ValueError("Project is not in the catalog")
            projects = {args.project: projects[args.project]}
        records = verify(args.copies, projects)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Cannot verify manifest: {error}\n")
    for r in records:
        print(f'{r["status"]}: {r["slug"]}/{r["path"]}')
    successes = sum(r["status"] == "match" for r in records)
    print(f"{successes}/{len(records)} selected files match exact recorded bytes")
    print("Byte identity only; does not verify research conclusions or execute code.")
    if successes != len(records):
        parser.exit(1)


if __name__ == "__main__":
    main()
