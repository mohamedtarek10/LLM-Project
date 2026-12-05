"""The CI workflow: the rules that broke it once must not break it again."""

import re

import pytest
import yaml

from rag_service.config import PROJECT_ROOT

WORKFLOW = yaml.safe_load((PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text())
JOBS = WORKFLOW["jobs"]


def run_scripts(job: str) -> list[str]:
    return [step["run"] for step in JOBS[job]["steps"] if "run" in step]


def test_pipeline_order():
    def needs(job):
        value = JOBS[job].get("needs", [])
        return {value} if isinstance(value, str) else set(value)

    assert needs("test") == {"lint"}
    assert needs("compose") == {"test"}
    assert needs("index") == {"test"}
    assert needs("faithfulness") == {"index"}
    assert needs("image") == {"faithfulness", "compose"}


def test_runs_on_pull_requests_and_both_branches():
    triggers = WORKFLOW[True] if True in WORKFLOW else WORKFLOW["on"]  # YAML 1.1: on -> True
    assert set(triggers["pull_request"]["branches"]) == {"DEV", "main"}
    assert set(triggers["push"]["branches"]) == {"DEV", "main"}


def test_image_is_only_pushed_from_branch_pushes():
    assert JOBS["image"]["if"] == "github.event_name == 'push'"


@pytest.mark.parametrize("job", sorted(JOBS))
def test_docker_commands_never_use_the_mixed_case_repository_name(job):
    """Regression: `docker run ghcr.io/${{ github.repository }}` failed with
    exit 125 because Docker references must be lowercase and the repository
    is `mohamedtarek10/LLM-Project`."""
    for script in run_scripts(job):
        for line in script.splitlines():
            if re.search(r"\bdocker\s+(run|pull|push|tag)\b", line) or "ghcr.io/" in line:
                assert "${{ github.repository }}" not in line, line


def test_smoke_test_lowercases_the_image_reference():
    script = next(s for s in run_scripts("image") if "docker run" in s)
    assert "${GITHUB_REPOSITORY,,}" in script


def test_jobs_that_embed_or_judge_get_the_api_key():
    def env_of(job):
        names = set(JOBS[job].get("env", {}))
        for step in JOBS[job]["steps"]:
            names |= set(step.get("env", {}))
        return names

    assert "OPENAI_API_KEY" in env_of("index")
    assert "OPENAI_API_KEY" in env_of("faithfulness")
    # Unit tests must stay offline and free.
    assert "OPENAI_API_KEY" not in env_of("test")
    assert JOBS["test"]["env"]["RAG_EMBEDDING_MODEL"] == "hashing"
