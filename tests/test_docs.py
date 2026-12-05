"""The README and changelog: what a reviewer reads first must stay true."""

import re

import pytest

from rag_service.config import PROJECT_ROOT

README = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
CHANGELOG = PROJECT_ROOT / "CHANGELOG.md"


def code_blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)\n```", text, flags=re.S)


def section(title: str) -> str:
    match = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## )", README, flags=re.S | re.M)
    assert match, f"README has no '## {title}' section"
    return match.group(1)


def test_quick_start_is_three_commands_from_a_clean_clone():
    commands = [
        line
        for line in code_blocks(section("Quick start (3 commands)"), "bash")[0].splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert len(commands) == 3
    assert commands[0].startswith("git clone https://github.com/mohamedtarek10/LLM-Project.git")
    assert commands[1].startswith("cp .env.example .env")
    assert commands[2].startswith("docker compose up")


def test_readme_has_an_architecture_diagram():
    diagrams = code_blocks(section("Architecture"), "mermaid")
    assert len(diagrams) == 1
    diagram = diagrams[0]
    assert diagram.startswith("flowchart")
    # Mermaid on GitHub needs <br/> inside labels; a literal \n renders as text.
    assert "\\n" not in diagram
    for part in ("FastAPI", "FAISS", "dvc pull", "RAGAS", "GHCR", "MLflow"):
        assert part in diagram, f"diagram does not show {part}"


def test_changelog_exists_is_linked_and_records_v1():
    assert CHANGELOG.exists()
    assert "(CHANGELOG.md)" in README
    text = CHANGELOG.read_text(encoding="utf-8")
    assert re.search(r"^## v1\.0\.0 ", text, flags=re.M)
    # Newest first: the dated entries are in descending order.
    dates = re.findall(r"^## .*?(\d{4}-\d{2}-\d{2})", text, flags=re.M)
    assert dates == sorted(dates, reverse=True) and len(dates) >= 3


@pytest.mark.parametrize(
    "target",
    sorted(
        {
            link.split("#")[0]
            for link in re.findall(r"\]\(([^)]+)\)", README)
            if not link.startswith(("http://", "https://", "#", "mailto:"))
        }
    ),
)
def test_relative_links_in_the_readme_resolve(target):
    assert (PROJECT_ROOT / target).exists(), f"README links to missing {target}"


def test_readme_states_the_measured_faithfulness_above_the_gate():
    scores = [float(s) for s in re.findall(r"faithfulness \*\*(0\.\d+)\*\*", README)]
    assert scores and all(score >= 0.75 for score in scores)
