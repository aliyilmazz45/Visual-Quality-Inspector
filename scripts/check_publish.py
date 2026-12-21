"""Audit the Git index before publishing the project's source code."""

import re
import subprocess
from pathlib import PurePosixPath

MAX_BYTES = 512 * 1024
SECRET_PATTERNS = {
    "private key": rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "GitHub token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b",
    "AWS key ID": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "API key": rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{30,}\b",
    "private email": rb"(?i)\b[\w.+-]+@(?:gmail|hotmail|outlook|yahoo)\.[a-z]{2,}\b",
}
ROOT_FILES = {".gitignore", "README.md", "requirements.in", "requirements-win-cu130.lock.txt",
              ".streamlit/config.toml", "VQI-Masaustu.cmd"}
PUBLIC_DOCS = {"docs/PROJECT.md", "docs/DATA_AND_DOWNLOADS.md", "docs/EVALUATION.md"}


def git(*args):
    return subprocess.check_output(["git", *args])


def approved_path(name):
    path = PurePosixPath(name)
    if name in ROOT_FILES | PUBLIC_DOCS:
        return True
    if any(part.startswith(".") for part in path.parts):
        return False
    if path.parts[0] in {"scripts", "tests", "src"}:
        return path.suffix == ".py"
    return path.parts[0] == "configs" and path.suffix == ".json"


def main():
    entries = [item for item in git("ls-files", "--stage", "-z").split(b"\0") if item]
    problems = []
    for entry in entries:
        metadata, raw_name = entry.split(b"\t", 1)
        mode, sha, stage = metadata.decode("ascii").split()
        name = raw_name.decode("utf-8")
        if mode not in {"100644", "100755"} or stage != "0" or not approved_path(name):
            problems.append(f"{name}: path or object mode is outside the source release")
            continue
        if int(git("cat-file", "-s", sha)) > MAX_BYTES:
            problems.append(f"{name}: exceeds the source-file size limit")
            continue
        content = git("cat-file", "blob", sha)
        if b"\0" in content:
            problems.append(f"{name}: binary content")
        for label, pattern in SECRET_PATTERNS.items():
            if re.search(pattern, content):
                problems.append(f"{name}: possible {label}")
    if not entries or problems:
        for problem in problems:
            print(problem)
        if not entries:
            print("No source files are staged")
        raise SystemExit(1)
    print(f"Publication audit passed: {len(entries)} source files")


if __name__ == "__main__":
    main()
