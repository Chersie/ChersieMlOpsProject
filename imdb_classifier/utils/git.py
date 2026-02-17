from __future__ import annotations

import subprocess


def get_git_commit_id() -> str | None:
    """
    Get the current git commit ID.

    Returns:
        Commit ID string if git is available and in a git repo, None otherwise.
    """
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode == 0:
        return result.stdout.decode("utf-8").strip()
    return None
