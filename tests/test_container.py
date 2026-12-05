"""The Docker image and the compose stack.

The graded failure was "COPY faiss_ev/ needs dvc pull, so a clean-machine
build fails". These tests pin the rules that keep a clean clone buildable:

* no Dockerfile COPY reads a DVC output from the build context;
* .dockerignore hides every DVC output, so a local build behaves like a clean
  clone even when the checkout has the data;
* the data stage pulls exactly the outputs the runtime stage copies;
* compose starts the API with an optional .env, and every variable it uses is
  documented in .env.example;
* with no API key the service still starts and reports the index.

The real build and `docker compose up` run in scripts/compose_smoke.sh and in
CI, where a Docker daemon exists.
"""

import fnmatch
import json
import re
from pathlib import Path

import pytest
import yaml

from rag_service.config import PROJECT_ROOT, Settings

DOCKERFILE = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE = PROJECT_ROOT / ".dockerignore"
COMPOSE = PROJECT_ROOT / "docker-compose.yml"
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"
FIXTURE_CORPUS = PROJECT_ROOT / "tests" / "fixtures" / "corpus.json"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def dvc_outputs() -> set[str]:
    """Every path DVC owns: pipeline outs and `dvc add`-ed files."""
    outputs: set[str] = set()
    pipeline = yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    for stage in pipeline["stages"].values():
        for out in stage.get("outs", []):
            outputs.add(out if isinstance(out, str) else next(iter(out)))
    for pointer in PROJECT_ROOT.rglob("*.dvc"):
        if not pointer.is_file() or ".dvc" in pointer.parent.parts:
            continue
        for out in yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"]:
            rel = pointer.parent.relative_to(PROJECT_ROOT) / out["path"]
            outputs.add(rel.as_posix())
    return outputs


def dockerfile_instructions() -> list[tuple[str, str]]:
    """(instruction, arguments) pairs, with line continuations joined."""
    text = re.sub(r"\\\n", " ", DOCKERFILE.read_text(encoding="utf-8"))
    pairs = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keyword, _, rest = line.partition(" ")
            pairs.append((keyword.upper(), rest.strip()))
    return pairs


def copy_instructions() -> list[tuple[str | None, list[str], str]]:
    """(from_stage, sources, destination) for every COPY."""
    copies = []
    for keyword, rest in dockerfile_instructions():
        if keyword != "COPY":
            continue
        parts = rest.split()
        stage = None
        flags = [p for p in parts if p.startswith("--")]
        for flag in flags:
            if flag.startswith("--from="):
                stage = flag.split("=", 1)[1]
        args = [p for p in parts if not p.startswith("--")]
        copies.append((stage, args[:-1], args[-1]))
    return copies


def dockerignore_rules() -> list[tuple[bool, str]]:
    """(negated, pattern) in file order; Docker applies the last match."""
    rules = []
    for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            negated = line.startswith("!")
            rules.append((negated, line.lstrip("!").rstrip("/").removeprefix("**/")))
    return rules


def dockerignore_patterns() -> list[str]:
    return [pattern for negated, pattern in dockerignore_rules() if not negated]


def is_dockerignored(path: str) -> bool:
    parts = Path(path).parts
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    ignored = False
    for negated, pattern in dockerignore_rules():
        if any(fnmatch.fnmatch(prefix, pattern) for prefix in prefixes):
            ignored = not negated
    return ignored


def test_dockerignore_matcher_follows_last_match_wins():
    assert is_dockerignored("CHANGELOG.md")
    assert not is_dockerignored("README.md")
    assert is_dockerignored("faiss_ev/index.faiss")
    assert not is_dockerignored("src/rag_service/api/app.py")


def overlaps(source: str, output: str) -> bool:
    source = source.rstrip("/").removeprefix("./") or "."
    return (
        source == "."
        or source == output
        or output.startswith(source + "/")
        or source.startswith(output + "/")
    )


# --------------------------------------------------------------------------- #
# Dockerfile
# --------------------------------------------------------------------------- #
def test_dvc_outputs_are_known():
    assert {"data/corpus.json", "faiss_ev", "files/UDG-Full-Doc-English.pdf"} <= dvc_outputs()


def test_no_copy_reads_dvc_outputs_from_the_build_context():
    """Regression: `COPY faiss_ev/` broke every clean-clone build."""
    offenders = [
        (source, output)
        for stage, sources, _ in copy_instructions()
        if stage is None
        for source in sources
        for output in dvc_outputs()
        if overlaps(source, output)
    ]
    assert offenders == []


def test_context_copies_exist_in_a_clean_checkout():
    for stage, sources, _ in copy_instructions():
        if stage is None:
            for source in sources:
                assert (PROJECT_ROOT / source).exists(), source
                assert not is_dockerignored(source), f"{source} is copied but dockerignored"


@pytest.mark.parametrize("output", sorted(dvc_outputs()))
def test_dockerignore_hides_every_dvc_output(output):
    assert is_dockerignored(output)


def test_data_stage_pulls_what_the_runtime_copies():
    instructions = dockerfile_instructions()
    pulls = [rest for keyword, rest in instructions if keyword == "RUN" and "dvc pull" in rest]
    assert len(pulls) == 1
    pulled = set(pulls[0].split("dvc pull", 1)[1].split("&&", 1)[0].split())

    copied_from_data = {
        source.removeprefix("/repo/").rstrip("/")
        for stage, sources, _ in copy_instructions()
        if stage == "data"
        for source in sources
    }
    assert copied_from_data == pulled
    assert pulled <= dvc_outputs()
    assert "core.no_scm true" in pulls[0]


def test_runtime_stage_runs_uvicorn_as_non_root_with_a_healthcheck():
    instructions = dockerfile_instructions()
    keywords = [keyword for keyword, _ in instructions]
    assert "HEALTHCHECK" in keywords
    user = [rest for keyword, rest in instructions if keyword == "USER"]
    assert user and user[-1] not in {"root", "0"}
    cmd = [rest for keyword, rest in instructions if keyword == "CMD"][-1]
    assert json.loads(cmd)[:2] == ["uvicorn", "rag_service.api.app:app"]


# --------------------------------------------------------------------------- #
# Compose and .env.example
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def env_example() -> dict[str, str]:
    values = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def test_compose_builds_the_api_from_this_repo(compose):
    api = compose["services"]["api"]
    assert api["build"]["context"] == "."
    assert api["build"]["dockerfile"] == "Dockerfile"
    assert any(str(port).endswith(":8000") for port in api["ports"])
    assert "healthcheck" in api


def test_compose_runs_without_a_dotenv_file(compose):
    """A clean clone has no .env; `docker compose up` must not fail on it."""
    env_files = compose["services"]["api"]["env_file"]
    assert {"path": ".env", "required": False} in env_files


def test_every_compose_variable_is_documented_in_env_example():
    used = set(re.findall(r"\$\{(\w+)", COMPOSE.read_text(encoding="utf-8")))
    assert used <= set(env_example())


def test_env_example_carries_no_secret_values():
    values = env_example()
    assert "OPENAI_API_KEY" in values
    for key, value in values.items():
        if any(word in key for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            assert value == "", f"{key} must be empty in .env.example"


def test_dotenv_is_never_committed_or_baked_in():
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert ".env" in gitignore
    assert ".env" in dockerignore_patterns()


# --------------------------------------------------------------------------- #
# Starting without an API key
# --------------------------------------------------------------------------- #
@pytest.fixture
def keyless_engine(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from rag_service.ingest.pipeline import build_index
    from rag_service.rag.engine import RagEngine

    settings = Settings(
        corpus_json=FIXTURE_CORPUS,
        index_dir=tmp_path / "index",
        embedding_model="hashing",
        openai_api_key=None,
    )
    build_index(settings)
    return RagEngine(settings)


def test_engine_loads_the_index_without_an_api_key(keyless_engine):
    assert keyless_engine.documents_indexed > 0
    assert keyless_engine.llm_configured is False


def test_engine_refuses_to_answer_without_an_api_key(keyless_engine):
    from rag_service.rag import LLMNotConfiguredError

    with pytest.raises(LLMNotConfiguredError, match="OPENAI_API_KEY"):
        keyless_engine.ask("What is a contract?")


def test_api_is_healthy_but_ask_is_503_without_an_api_key(keyless_engine):
    from fastapi.testclient import TestClient

    from rag_service.api.app import create_app

    app = create_app()
    app.state.engine = keyless_engine
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["status"] == "healthy"
    assert health["documents_indexed"] == keyless_engine.documents_indexed
    assert health["llm_configured"] is False

    response = client.post("/ask", json={"question": "What is a contract?"})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]
    # Validation still wins over a missing key.
    assert client.post("/ask", json={"question": " "}).status_code == 422
