"""The GitHub-hosted DVC remote.

Three layers:

* unit tests for URL building and config checks (always run);
* an end-to-end round trip: ``rag-publish-data`` pushes into a local Git data
  repository, the store is served over HTTP the way raw.githubusercontent.com
  serves it, and a fresh checkout ``dvc pull``s it with no credentials (runs
  wherever ``dvc`` and ``git`` are installed, e.g. the Docker test image);
* a live check against GitHub itself, opt-in with ``RAG_LIVE_DVC=1``.
"""

import functools
import hashlib
import http.server
import os
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path

import pytest

from rag_service import data_remote
from rag_service.config import PROJECT_ROOT
from rag_service.data_remote import (
    PULL_REMOTE,
    PUSH_REMOTE,
    DvcConfig,
    check_remotes,
    data_repo_root,
    object_url,
    push_store_path,
    raw_github_url,
    read_dvc_config,
)

GOOD_CONFIG = """\
[core]
    remote = github
['remote "github"']
    url = https://raw.githubusercontent.com/owner/data/main/dvcstore
['remote "github-push"']
    url = ../../data/dvcstore
"""


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".dvc" / "config"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# URLs
# --------------------------------------------------------------------------- #
def test_raw_github_url_defaults_point_at_the_data_repository():
    assert raw_github_url() == (
        "https://raw.githubusercontent.com/mohamedtarek10/LLM-Project-data/main/dvcstore"
    )


def test_raw_github_url_strips_slashes_and_allows_no_path():
    assert raw_github_url("o", "r", "b", "/a/b/") == "https://raw.githubusercontent.com/o/r/b/a/b"
    assert raw_github_url("o", "r", "b", "") == "https://raw.githubusercontent.com/o/r/b"


@pytest.mark.parametrize("owner,repo,branch", [("", "r", "b"), ("o", "r/x", "b"), ("o", "r", " b")])
def test_raw_github_url_rejects_bad_parts(owner, repo, branch):
    with pytest.raises(ValueError):
        raw_github_url(owner, repo, branch)


def test_object_url_uses_the_dvc3_layout():
    md5 = "8e448b51be79c44ba0d68b43d9f4b623"
    assert object_url(md5, "https://x/store/") == (
        "https://x/store/files/md5/8e/448b51be79c44ba0d68b43d9f4b623"
    )
    assert object_url("AB" + "0" * 30 + ".dir", "https://x").endswith(
        "/files/md5/ab/" + "0" * 30 + ".dir"
    )


@pytest.mark.parametrize("bad", ["", "xyz", "8e448b51", "g" * 32])
def test_object_url_rejects_non_hashes(bad):
    with pytest.raises(ValueError):
        object_url(bad)


# --------------------------------------------------------------------------- #
# Config parsing and checks
# --------------------------------------------------------------------------- #
def test_read_dvc_config_parses_dvc_quoted_sections(tmp_path):
    config = read_dvc_config(write_config(tmp_path, GOOD_CONFIG))
    assert config.default_remote == "github"
    assert config.remotes == {
        "github": "https://raw.githubusercontent.com/owner/data/main/dvcstore",
        "github-push": "../../data/dvcstore",
    }
    assert config.default_url.startswith("https://")


def test_good_config_has_no_problems(tmp_path):
    assert check_remotes(read_dvc_config(write_config(tmp_path, GOOD_CONFIG))) == []


def test_the_projects_own_config_is_pullable_by_anyone():
    """Regression for the graded failure: the remote was D:/dvcstore."""
    config = read_dvc_config(PROJECT_ROOT / ".dvc" / "config")
    assert check_remotes(config) == []
    assert config.default_remote == PULL_REMOTE
    assert config.default_url == raw_github_url()


@pytest.mark.parametrize(
    "url,expected",
    [
        ("D:/dvcstore", "a path on one machine"),
        ("C:\\store", "a path on one machine"),
        ("/srv/dvc", "a path on one machine"),
        ("s3://bucket/x", "public https URL"),
        ("http://insecure/x", "public https URL"),
    ],
)
def test_check_remotes_rejects_unshareable_defaults(url, expected):
    config = DvcConfig("storage", {"storage": url, PUSH_REMOTE: "../x"})
    problems = check_remotes(config)
    assert len(problems) == 1 and expected in problems[0]


def test_check_remotes_accepts_a_loopback_http_mirror():
    config = DvcConfig("g", {"g": "http://127.0.0.1:8123/dvcstore", PUSH_REMOTE: "../x"})
    assert check_remotes(config) == []


def test_check_remotes_needs_a_default_and_a_push_remote():
    assert "No default remote" in check_remotes(DvcConfig(None, {}))[0]
    assert "has no url" in check_remotes(DvcConfig("gone", {}))[0]
    missing_push = check_remotes(DvcConfig("g", {"g": "https://x"}))
    assert missing_push and PUSH_REMOTE in missing_push[0]
    absolute_push = check_remotes(DvcConfig("g", {"g": "https://x", PUSH_REMOTE: "E:/data"}))
    assert absolute_push and "relative" in absolute_push[0]


def test_push_store_path_resolves_relative_to_the_dvc_directory(tmp_path):
    config_path = write_config(tmp_path / "project", GOOD_CONFIG)
    store = push_store_path(read_dvc_config(config_path), config_path)
    # .dvc/ -> project/ -> tmp_path/, then data/dvcstore: a sibling of the project.
    assert store == (tmp_path / "data" / "dvcstore").resolve()


def test_push_store_path_without_push_remote_fails():
    with pytest.raises(ValueError):
        push_store_path(DvcConfig("g", {"g": "https://x"}))


def test_data_repo_root_finds_the_enclosing_git_repository(tmp_path):
    (tmp_path / "data" / ".git").mkdir(parents=True)
    assert data_repo_root(tmp_path / "data" / "dvcstore") == tmp_path / "data"


def test_data_repo_root_explains_how_to_clone_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="git clone"):
        data_repo_root(tmp_path / "nowhere" / "dvcstore")


def test_publish_refuses_a_broken_config(tmp_path):
    write_config(
        tmp_path, "[core]\n    remote = storage\n['remote \"storage\"']\n    url = D:/dvcstore\n"
    )
    with pytest.raises(SystemExit, match="a path on one machine"):
        data_remote.publish("msg", project_root=tmp_path)


# --------------------------------------------------------------------------- #
# End to end: publish, serve over HTTP, pull from a fresh checkout
# --------------------------------------------------------------------------- #
needs_tools = pytest.mark.skipif(
    not (shutil.which("dvc") and shutil.which("git")),
    reason="needs the dvc and git executables (run in the Docker test image)",
)


def sh(*cmd: str, cwd: Path) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, text=True, capture_output=True).stdout


@pytest.fixture
def git_identity(monkeypatch):
    for key in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{key}_NAME", "test")
        monkeypatch.setenv(f"GIT_{key}_EMAIL", "test@example.invalid")


@pytest.fixture
def http_server():
    """Serve a directory over HTTP, as raw.githubusercontent.com serves a repo."""
    servers = []

    def start(directory: Path) -> str:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
        handler.log_message = lambda *args: None
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()


@needs_tools
def test_publish_then_anonymous_pull_round_trip(tmp_path, git_identity, http_server):
    # The data repository: a GitHub stand-in (bare origin) plus the maintainer's clone.
    origin = tmp_path / "origin.git"
    sh("git", "init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    data_repo = tmp_path / "LLM-Project-data"
    sh("git", "clone", str(origin), str(data_repo), cwd=tmp_path)
    sh("git", "checkout", "-B", "main", cwd=data_repo)

    # The project, configured exactly as the real one: push via the sibling clone.
    project = tmp_path / "project"
    project.mkdir()
    sh("git", "init", "-b", "main", cwd=project)
    sh("dvc", "init", cwd=project)
    # On the command line DVC reads a relative path from the current directory,
    # then stores it relative to .dvc/ -- the form the real .dvc/config uses.
    sh("dvc", "remote", "add", PUSH_REMOTE, "../LLM-Project-data/dvcstore", cwd=project)
    stored = read_dvc_config(project / ".dvc" / "config").remotes[PUSH_REMOTE]
    assert stored == read_dvc_config(PROJECT_ROOT / ".dvc" / "config").remotes[PUSH_REMOTE]

    payload = "مادة 1\nكل شخص أهل للتعاقد.\n" * 50
    (project / "files").mkdir()
    (project / "files" / "law.txt").write_text(payload, encoding="utf-8")
    sh("dvc", "add", "files/law.txt", cwd=project)

    # Serve the data repo over HTTP and make that the anonymous default remote,
    # then publish into it.
    base = http_server(data_repo) + "/dvcstore"
    sh("dvc", "remote", "add", "-d", PULL_REMOTE, base, cwd=project)
    data_remote.publish("Add law.txt", git_push=False, project_root=project)

    # publish committed the objects in the data repository, and git push works.
    log = sh("git", "log", "--oneline", cwd=data_repo)
    assert "Add law.txt" in log
    sh("git", "push", "origin", "main", cwd=data_repo)
    assert "Add law.txt" in sh("git", "log", "--oneline", "main", cwd=origin)

    # The object is where object_url says GitHub will serve it.
    md5 = hashlib.md5(payload.encode("utf-8")).hexdigest()
    with urllib.request.urlopen(object_url(md5, base)) as response:
        assert response.read().decode("utf-8") == payload

    # A fresh clone with no cache pulls over HTTP with no credentials.
    sh("git", "add", "-A", cwd=project)
    sh("git", "commit", "-m", "track data", cwd=project)
    fresh = tmp_path / "fresh"
    sh("git", "clone", str(project), str(fresh), cwd=tmp_path)
    assert not (fresh / "files" / "law.txt").exists()
    sh("dvc", "pull", cwd=fresh)
    assert (fresh / "files" / "law.txt").read_text(encoding="utf-8") == payload


# --------------------------------------------------------------------------- #
# Live: the real GitHub remote serves the tracked PDF
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(os.getenv("RAG_LIVE_DVC") != "1", reason="set RAG_LIVE_DVC=1 to hit GitHub")
def test_live_github_remote_serves_the_tracked_pdf():
    import yaml

    pointer = yaml.safe_load((PROJECT_ROOT / "files" / "UDG-Full-Doc-English.pdf.dvc").read_text())
    md5 = pointer["outs"][0]["md5"]
    with urllib.request.urlopen(object_url(md5), timeout=60) as response:
        body = response.read()
    assert hashlib.md5(body).hexdigest() == md5
