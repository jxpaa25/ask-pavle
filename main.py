"""The ask-pavle service on Vercel. Vercel routes /api/agent/* here and keeps the full path."""

from fastapi import FastAPI

app = FastAPI(title="ask-pavle", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/api/agent/health")
def health() -> dict[str, bool]:
    return {"ok": True}
