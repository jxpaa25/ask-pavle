"""Turns Pavle's materials into chunks: the passages the agent retrieves and cites.

Sources, and nothing else:
- `content/` (the CV YAML and the project case files), the same files the site and the CV use;
- READMEs of public repos, pinned to a commit (listed in content/sources.yaml, fetched by the indexer).

Each chunk carries the URL a citation links to: the project window, the web CV or the README on
GitHub at that commit.
"""

import hashlib
import re
import textwrap
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .config import UNNAMED_STUDIO
from .content import Content, Data, Project, load_content

MAX_README_CHUNK = 1500
"""README sections longer than this are split by paragraphs."""


@dataclass(frozen=True)
class Chunk:
    id: str
    """sha256 of `source + "\\n" + text`, first 16 hex characters: stable while the text is."""
    source: str
    """Where it comes from, e.g. `project:nncraft#Decisions` or `readme:toshokan@1a2b3c4#Install`."""
    title: str
    text: str
    url: str


def make_chunk(source: str, title: str, text: str, url: str) -> Chunk:
    text = text.strip()
    digest = hashlib.sha256(f"{source}\n{text}".encode()).hexdigest()[:16]
    return Chunk(id=digest, source=source, title=title, text=text, url=url)


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Splits markdown at `## ` headings: [(heading, body)]. Text before the first one gets ""."""
    sections: list[tuple[str, str]] = []
    heading, lines = "", list[str]()
    for line in markdown.splitlines():
        if line.startswith("## "):
            sections.append((heading, "\n".join(lines)))
            heading, lines = line[3:].strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines)))
    return [(h, b.strip()) for h, b in sections if b.strip() or h]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# ---------------------------------------------------------------------------------------------- CV


def _org(entry: Data, profile: Data) -> str:
    org = str(entry["org"])
    return (profile["agency"]["name"] or UNNAMED_STUDIO) if org == "@agency" else org


def _dates(entry: Data) -> str:
    """`2024 to Present`, or the start alone for a role that has no end yet (`TBA 2027`)."""
    return f"{entry['start']} to {entry['end']}" if entry.get("end") else str(entry["start"])


def _cv_chunks(content: Content) -> Iterable[Chunk]:
    p = content.profile
    links = p["links"]
    languages = ", ".join(f"{lang['name']} ({lang['level']})" for lang in p["languages"])
    yield make_chunk(
        "cv:profile",
        "Profile",
        "\n".join(
            [
                f"{p['name']}: {' and '.join(p['titles'])}, based in {p['location']}.",
                f"Available for: {'; '.join(p['availability'])}.",
                p["summary"],
                f"Languages: {languages}.",
                f"Contact: {p['email']}, GitHub {links['github']}, LinkedIn {links['linkedin']}.",
            ]
        ),
        "/cv",
    )
    for e in content.experience:
        org = _org(e, p)
        lines = [f"{e['role']}, {org} ({_dates(e)})."]
        if e.get("meta"):
            lines.append(f"{e['meta']}.")
        if e.get("stack"):
            lines.append(f"Stack: {', '.join(e['stack'])}.")
        if e.get("link"):
            lines.append(f"Link: {e['link']['label']} ({e['link']['url']}).")
        lines += [f"- {b}" for b in e["bullets"]]
        yield make_chunk(
            f"cv:experience/{e['id']}", f"Experience: {e['role']}, {org}", "\n".join(lines), "/cv"
        )
    for e in content.education:
        # The verb is what a question such as "What does he study?" has in common with this passage.
        ongoing = str(e["end"]).startswith(("Expected", "Present"))
        verb = "Studies" if ongoing else "Studied"
        lines = [f"{verb}: {e['degree']}, {e['school']} ({_dates(e)})."]
        if e.get("note"):
            lines.append(str(e["note"]))
        yield make_chunk(f"cv:education/{e['id']}", f"Education: {e['degree']}", "\n".join(lines), "/cv")
    for group in content.skills:
        label = group["label"]
        yield make_chunk(
            f"cv:skills/{slugify(label)}", f"Skills: {label}", f"{label}: {', '.join(group['items'])}.", "/cv"
        )
    if content.currently:
        yield make_chunk(
            "cv:currently",
            "Currently",
            "\n".join(f"{item['label']}: {item['detail']}" for item in content.currently),
            "/now",
        )
    for cert in content.certificates:
        text = f"{cert['name']}, {cert['issuer']}, {cert['year']}."
        yield make_chunk(
            f"cv:certificates/{slugify(cert['name'])}", f"Certificate: {cert['name']}", text, "/cv"
        )


# ---------------------------------------------------------------------------------------- projects


def _repo_line(meta: Data) -> str:
    repo = meta.get("repo")
    if repo is None:
        return "No repository."
    if repo["public"]:
        return f"Source code: {repo['url']}"
    return "Private repository: the code is not public."


def project_url(slug: str) -> str:
    return f"/projects/{slug}"


def _project_chunks(project: Project) -> Iterable[Chunk]:
    m = project.meta
    slug, title = m["slug"], m["title"]
    url = project_url(slug)
    lines = [f"{title}: {m['tagline']}.", f"Status: {m['status']}.", f"Stack: {', '.join(m['stack'])}."]
    lines.append(_repo_line(m))
    if m.get("live"):
        lines.append(f"Live at {m['live']}.")
    lines.append(str(m["summary"]))
    yield make_chunk(f"project:{slug}", f"{title}: overview", "\n".join(lines), url)
    for heading, body in split_sections(project.body):
        if heading and body:
            yield make_chunk(f"project:{slug}#{heading}", f"{title}: {heading}", body, url)


# ----------------------------------------------------------------------------------------- READMEs


def readme_key(repo: str, sha: str, path: str) -> str:
    """The key of one README in `load_chunks(readmes=...)`: `owner/name@<40-hex sha>/path`."""
    return f"{repo}@{sha}/{path}"


def readme_url(repo: str, sha: str, path: str) -> str:
    return f"https://github.com/{repo}/blob/{sha}/{path}"


def _parse_readme_key(key: str) -> tuple[str, str, str]:
    repo, rest = key.split("@", 1)
    sha, path = rest.split("/", 1)
    return repo, sha, path


_HTML = re.compile(r"<[^>]+>")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_TITLE = re.compile(r"^# .*$", re.MULTILINE)


def _clean_readme(markdown: str) -> str:
    text = _IMAGE.sub("", _HTML.sub("", markdown))
    text = _TITLE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def _pack(body: str, limit: int) -> list[str]:
    """Splits `body` into parts of at most `limit` characters, at paragraph breaks where it can."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= limit:
            pieces.append(paragraph)
        else:
            pieces += textwrap.wrap(paragraph, width=limit, break_long_words=True, break_on_hyphens=False)
    parts: list[str] = []
    for piece in pieces:
        if parts and len(parts[-1]) + 2 + len(piece) <= limit:
            parts[-1] += "\n\n" + piece
        else:
            parts.append(piece)
    return parts


def _readme_chunks(key: str, markdown: str) -> Iterable[Chunk]:
    repo, sha, path = _parse_readme_key(key)
    name = repo.split("/", 1)[1]
    url = readme_url(repo, sha, path)
    for heading, body in split_sections(_clean_readme(markdown)):
        heading = heading or "Overview"
        for i, part in enumerate(_pack(body, MAX_README_CHUNK)):
            label = heading if i == 0 else f"{heading} ({i + 1})"
            yield make_chunk(f"readme:{name}@{sha[:7]}#{label}", f"{name} README: {label}", part, url)


# ------------------------------------------------------------------------------------------- all


def load_chunks(content_dir: Path, readmes: Mapping[str, str]) -> list[Chunk]:
    """All chunks: the CV, every project (an overview and one chunk per `## ` section), then READMEs.

    `readmes` maps `readme_key(repo, sha, path)` to that README's markdown. A content_dir without
    content yields README chunks only (used by tests).
    """
    chunks: list[Chunk] = []
    if (content_dir / "profile.yaml").exists():
        content = load_content(content_dir)
        chunks += _cv_chunks(content)
        for project in content.projects:
            chunks += _project_chunks(project)
    for key in sorted(readmes):
        chunks += _readme_chunks(key, readmes[key])
    return chunks
