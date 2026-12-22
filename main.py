"""The ask-pavle service on Vercel. Vercel routes /api/agent/* here and keeps the full path."""

from ask_pavle.api import create_app

app = create_app()
