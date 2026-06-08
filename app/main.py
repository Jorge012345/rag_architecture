"""ASGI entrypoint.

Run with:
    uvicorn app.main:app --reload

This module intentionally contains nothing but the app instance —
all assembly happens in `app.presentation.api.app_factory.create_app`,
keeping this file a stable, trivial entrypoint.
"""

from __future__ import annotations

import logging

from app.presentation.api.app_factory import create_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = create_app()
