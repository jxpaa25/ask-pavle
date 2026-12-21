"""Reads content/ (the YAML files and the project case files) as plain data.

The site validates this content with zod (web/lib/content/schema.ts) and its tests run on every
change, so this reader only parses; it does not repeat the schema.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

Data = dict[str, Any]


@dataclass(frozen=True)
class Project:
    meta: Data
    body: str


@dataclass(frozen=True)
class Content:
    profile: Data
    skills: list[Data]
    experience: list[Data]
    education: list[Data]
    certificates: list[Data]
    currently: list[Data]
    projects: list[Project]
    """Sorted like the site: main projects first, then by `order`."""


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def split_frontmatter(text: str) -> tuple[Data, str]:
    """`---\\n<yaml>\\n---\\n<body>` -> (yaml as a dict, body)."""
    if not text.startswith("---\n"):
        raise ValueError("missing frontmatter")
    end = text.find("\n---\n", 4)
    if end < 0:
        raise ValueError("unterminated frontmatter")
    meta = yaml.safe_load(text[4:end])
    if not isinstance(meta, dict):
        raise ValueError("frontmatter is not a mapping")
    return meta, text[end + 5 :]


def load_content(content_dir: Path) -> Content:
    projects = []
    for path in sorted((content_dir / "projects").glob("*.md")):
        meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
        projects.append(Project(meta=meta, body=body))
    projects.sort(key=lambda p: (p.meta["tier"] != "main", p.meta["order"]))
    return Content(
        profile=_yaml(content_dir / "profile.yaml"),
        skills=_yaml(content_dir / "skills.yaml") or [],
        experience=_yaml(content_dir / "experience.yaml") or [],
        education=_yaml(content_dir / "education.yaml") or [],
        certificates=_yaml(content_dir / "certificates.yaml") or [],
        currently=_yaml(content_dir / "currently.yaml") or [],
        projects=projects,
    )
