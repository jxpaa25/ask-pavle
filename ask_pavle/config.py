"""Paths and settings. Secrets come from the environment and are never logged."""

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
"""The repository root: `agent/` and `content/` sit next to each other."""

IN_SITE_REPO = (REPO_ROOT / "agent" / "ask_pavle").is_dir()
"""False in the public mirror (jxpaa25/ask-pavle), which holds agent/ alone, without content/ or web/."""

CONTENT_DIR = Path(os.environ.get("CONTENT_DIR", REPO_ROOT / "content"))
"""The single content source, shared with the site and the CV. Override with `CONTENT_DIR`."""

UNNAMED_STUDIO = "Web design studio (in launch)"
"""What the `@agency` token reads as while the studio has no name (same as web/lib/cv/format.ts)."""


def embed_model() -> str:
    """The indexer and the API both read it here: questions must be embedded like the index was."""
    return os.environ.get("AGENT_EMBED_MODEL", "openai/text-embedding-3-small")


def chat_model() -> str:
    return os.environ.get("AGENT_CHAT_MODEL", "anthropic/claude-haiku-5.5")


@dataclass(frozen=True)
class Settings:
    database_url: str
    gateway_api_key: str
    chat_model: str
    embed_model: str
    daily_cap: int
    salt_secret: str
    cron_secret: str | None
    """Without it the nightly purge is refused, never open."""


def load_settings() -> Settings:
    """Reads the agent's settings from the environment; a missing secret fails loudly here."""
    env = os.environ
    return Settings(
        database_url=env["DATABASE_URL"],
        gateway_api_key=env["AI_GATEWAY_API_KEY"],
        chat_model=chat_model(),
        embed_model=embed_model(),
        daily_cap=int(env.get("AGENT_DAILY_CAP", "100")),
        salt_secret=env["AGENT_SALT_SECRET"],
        cron_secret=env.get("CRON_SECRET"),
    )
