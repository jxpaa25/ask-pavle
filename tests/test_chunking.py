from pathlib import Path

import pytest

from ask_pavle.chunking import MAX_README_CHUNK, load_chunks, readme_key
from ask_pavle.config import CONTENT_DIR, IN_SITE_REPO
from ask_pavle.content import load_content

needs_content = pytest.mark.skipif(
    not IN_SITE_REPO and not CONTENT_DIR.is_dir(),
    reason="needs the site's content/ folder, which is in its private repo (or set CONTENT_DIR)",
)

MAIN_SECTIONS = ["Summary", "Problem", "What I built", "Architecture", "Decisions", "Stack", "Status"]


@needs_content
def test_every_main_project_yields_seven_sections() -> None:
    chunks = load_chunks(CONTENT_DIR, {})
    content = load_content(CONTENT_DIR)
    main = [p for p in content.projects if p.meta["tier"] == "main"]
    assert main, "no main projects"
    for project in main:
        slug = project.meta["slug"]
        sections = [c for c in chunks if c.source.startswith(f"project:{slug}#")]
        assert [c.source.split("#", 1)[1] for c in sections] == MAIN_SECTIONS, slug
        assert all(c.url == f"/projects/{slug}" for c in sections)
        assert all(c.text.strip() for c in sections)


@needs_content
def test_every_project_has_an_overview_with_its_repo_status() -> None:
    chunks = {c.source: c for c in load_chunks(CONTENT_DIR, {})}
    for project in load_content(CONTENT_DIR).projects:
        overview = chunks[f"project:{project.meta['slug']}"]
        repo = project.meta["repo"]
        if repo is None:
            assert "No repository." in overview.text
        elif repo["public"]:
            assert repo["url"] in overview.text
        else:
            assert "Private repository" in overview.text
            assert "github.com" not in overview.text


@needs_content
def test_education_says_whether_he_still_studies_there() -> None:
    # "What does he study?" shares no word with a bare "B.Sc. Software Engineering, Some University".
    texts = {c.source: c.text for c in load_chunks(CONTENT_DIR, {})}
    assert texts["cv:education/singidunum"].startswith("Studies: B.Sc. Software and Information Engineering")
    assert texts["cv:education/rade-koncar"].startswith("Studied: Information Technology")


@needs_content
def test_cv_chunks_cover_profile_experience_education_skills_and_now() -> None:
    sources = {c.source for c in load_chunks(CONTENT_DIR, {})}
    content = load_content(CONTENT_DIR)
    assert "cv:profile" in sources
    assert "cv:currently" in sources
    for entry in content.experience:
        assert f"cv:experience/{entry['id']}" in sources
    for entry in content.education:
        assert f"cv:education/{entry['id']}" in sources
    assert sum(s.startswith("cv:skills/") for s in sources) == len(content.skills)


@needs_content
def test_the_unnamed_studio_is_never_shown_as_a_token() -> None:
    chunks = load_chunks(CONTENT_DIR, {})
    assert not any("@agency" in c.text for c in chunks)


@needs_content
def test_the_studio_has_a_launch_date_and_no_period() -> None:
    texts = {c.source: c.text for c in load_chunks(CONTENT_DIR, {})}
    studio = texts["cv:experience/studio"]
    assert studio.startswith("Founder, Web design studio (in launch) (TBA 2027).")
    assert "early 2027" in studio
    assert "(2024 to Present)" in texts["cv:experience/freelance"]


@needs_content
def test_chunk_ids_are_stable_and_unique() -> None:
    first = load_chunks(CONTENT_DIR, {})
    second = load_chunks(CONTENT_DIR, {})
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)
    assert all(len(c.id) == 16 for c in first)


@needs_content
def test_no_chunk_contains_banned_words() -> None:
    from ask_pavle.banned import banned_words_in

    for chunk in load_chunks(CONTENT_DIR, {}):
        assert banned_words_in(chunk.title + "\n" + chunk.text) == [], chunk.source


README = """# demo

<p align="center"><img src="logo.png" alt="logo"></p>

Intro line with a ![badge](https://img.shields.io/x.svg) badge.

## Install

Run `uv sync`.

## Design

{long}
"""


def test_readme_split_keeps_chunks_under_1500_chars() -> None:
    paragraph = "This paragraph explains one design choice in some detail. " * 8
    long = "\n\n".join([paragraph] * 12) + "\n\n" + "x" * 4000
    key = readme_key("jxpaa25/demo", "a" * 40, "README.md")
    readmes = {key: README.format(long=long)}
    chunks = [c for c in load_chunks(Path("/nonexistent"), readmes) if c.source.startswith("readme:")]
    assert len(chunks) > 3
    assert all(len(c.text) <= MAX_README_CHUNK for c in chunks)
    assert all(c.url == f"https://github.com/jxpaa25/demo/blob/{'a' * 40}/README.md" for c in chunks)
    assert all(c.source.startswith("readme:demo@aaaaaaa#") for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "<img" not in joined and "![badge]" not in joined
    assert [c.source.split("#", 1)[1] for c in chunks][:2] == ["Overview", "Install"]
