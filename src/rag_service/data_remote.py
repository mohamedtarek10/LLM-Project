"""The DVC remote hosted on GitHub.

DVC stores data as content-addressed files (``files/md5/ab/cdef...``). Those
files can live in an ordinary public Git repository, and GitHub serves every
file of a public repository over plain HTTPS at ``raw.githubusercontent.com``.
DVC's ``http`` remote reads exactly that layout, so:

* **pull** (anyone, no account, no secret): the default remote ``github`` is
  the raw HTTPS URL of the data repository.
* **push** (the maintainer): ``github-push`` is a local path to a clone of the
  data repository, placed next to this project. ``dvc push -r github-push``
  writes the objects there, and a normal ``git push`` publishes them.

``rag-publish-data`` does both pushes in one command, and ``check_remotes``
guards the configuration (tests and CI call it) so the default remote can
never again be a path on one person's disk, such as ``D:/dvcstore``.
"""

from __future__ import annotations

import argparse
import configparser
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rag_service.config import PROJECT_ROOT

GITHUB_OWNER = "mohamedtarek10"
DATA_REPO = "LLM-Project-data"
DATA_BRANCH = "main"
STORE_DIR = "dvcstore"

PULL_REMOTE = "github"
PUSH_REMOTE = "github-push"

DVC_CONFIG = PROJECT_ROOT / ".dvc" / "config"

_REMOTE_SECTION = re.compile(r"""^'?remote\s+"(?P<name>[^"]+)"'?$""")
# A Windows drive ("D:/", "C:\") or an absolute POSIX path: storage only one
# machine can see.
_MACHINE_LOCAL = re.compile(r"^(?:[A-Za-z]:[\\/]|/)")
# Plain http is accepted only for a mirror on this machine (tests, local preview).
_LOOPBACK_HTTP = re.compile(r"^http://(?:127\.0\.0\.1|localhost)(?::\d+)?/")


def raw_github_url(
    owner: str = GITHUB_OWNER,
    repo: str = DATA_REPO,
    branch: str = DATA_BRANCH,
    path: str = STORE_DIR,
) -> str:
    """HTTPS URL GitHub serves a public repository's files from."""
    for label, value in (("owner", owner), ("repo", repo), ("branch", branch)):
        if not value or "/" in value or value != value.strip():
            raise ValueError(f"Invalid GitHub {label}: {value!r}")
    path = path.strip("/")
    base = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}"
    return f"{base}/{path}" if path else base


def object_url(md5: str, base_url: str | None = None) -> str:
    """Where DVC 3 keeps the object with this hash, under a remote URL."""
    md5 = md5.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}(\.dir)?", md5):
        raise ValueError(f"Not a DVC md5: {md5!r}")
    base = (base_url or raw_github_url()).rstrip("/")
    return f"{base}/files/md5/{md5[:2]}/{md5[2:]}"


@dataclass
class DvcConfig:
    default_remote: str | None
    remotes: dict[str, str]

    @property
    def default_url(self) -> str | None:
        return self.remotes.get(self.default_remote or "")


def read_dvc_config(path: Path | str = DVC_CONFIG) -> DvcConfig:
    """Parse ``.dvc/config``: the default remote and every remote's URL."""
    parser = configparser.ConfigParser()
    parser.read(Path(path), encoding="utf-8")

    remotes: dict[str, str] = {}
    for section in parser.sections():
        match = _REMOTE_SECTION.match(section.strip())
        if match and parser.has_option(section, "url"):
            remotes[match.group("name")] = parser.get(section, "url").strip()

    default = parser.get("core", "remote", fallback=None)
    return DvcConfig(default_remote=default.strip() if default else None, remotes=remotes)


def check_remotes(config: DvcConfig) -> list[str]:
    """Problems that would stop a reviewer from running ``dvc pull``.

    An empty list means the configuration is good.
    """
    problems: list[str] = []
    if not config.default_remote:
        problems.append("No default remote: `dvc pull` would not know where to read.")
        return problems

    url = config.default_url
    if url is None:
        problems.append(f"Default remote {config.default_remote!r} has no url.")
        return problems

    if _MACHINE_LOCAL.match(url):
        problems.append(
            f"Default remote {config.default_remote!r} is {url!r}, a path on one "
            "machine; nobody else can pull from it."
        )
    elif not (url.startswith("https://") or _LOOPBACK_HTTP.match(url)):
        problems.append(
            f"Default remote {config.default_remote!r} is {url!r}; it must be a "
            "public https URL so `dvc pull` needs no credentials."
        )

    push_url = config.remotes.get(PUSH_REMOTE)
    if push_url is None:
        problems.append(f"No {PUSH_REMOTE!r} remote: the maintainer cannot publish data.")
    elif _MACHINE_LOCAL.match(push_url):
        problems.append(
            f"{PUSH_REMOTE!r} is the absolute path {push_url!r}; use a path relative "
            "to .dvc/ so it works in any checkout."
        )
    return problems


def push_store_path(config: DvcConfig, config_path: Path | str = DVC_CONFIG) -> Path:
    """The local store the push remote writes to.

    DVC resolves a relative remote path against the directory of the config
    file that defines it, so this does the same.
    """
    url = config.remotes.get(PUSH_REMOTE)
    if url is None:
        raise ValueError(f"No {PUSH_REMOTE!r} remote configured")
    return (Path(config_path).parent / url).resolve()


def data_repo_root(store: Path) -> Path:
    """The Git repository that contains the store directory."""
    for candidate in (store, *store.parents):
        if (candidate / ".git").exists():
            return candidate
    raise FileNotFoundError(
        f"{store} is not inside a Git repository. Clone the data repository first:\n"
        f"  git clone https://github.com/{GITHUB_OWNER}/{DATA_REPO}.git "
        f"{store.parent}"
    )


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, check=True, text=True)


def publish(message: str, git_push: bool = True, project_root: Path = PROJECT_ROOT) -> Path:
    """``dvc push`` into the data repository's clone, then commit and push it."""
    config_path = project_root / ".dvc" / "config"
    config = read_dvc_config(config_path)
    problems = check_remotes(config)
    if problems:
        raise SystemExit("DVC remote configuration is broken:\n- " + "\n- ".join(problems))

    store = push_store_path(config, config_path)
    repo = data_repo_root(store)

    _run(["dvc", "push", "-r", PUSH_REMOTE], cwd=project_root)
    _run(["git", "add", "--", str(store.relative_to(repo))], cwd=repo)

    staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repo)
    if staged.returncode == 0:
        print("The data repository already has every object; nothing to commit.")
    else:
        _run(["git", "commit", "-m", message], cwd=repo)

    if git_push:
        _run(["git", "push", "origin", DATA_BRANCH], cwd=repo)
    return repo


def publish_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Push DVC data to the GitHub-hosted remote (dvc push + git push)."
    )
    parser.add_argument("-m", "--message", default="Update DVC data")
    parser.add_argument(
        "--no-git-push", action="store_true", help="Commit in the data repository but do not push."
    )
    args = parser.parse_args()
    repo = publish(args.message, git_push=not args.no_git_push)
    print(f"Published from {repo}")


def check_cli() -> None:
    config = read_dvc_config()
    problems = check_remotes(config)
    if problems:
        raise SystemExit("DVC remote configuration is broken:\n- " + "\n- ".join(problems))
    print(f"OK: default remote {config.default_remote!r} -> {config.default_url}")
