"""Shared pytest configuration disabling external live network polling during fast test runs."""

from __future__ import annotations

import os

os.environ.setdefault("AIRSHED_DISABLE_POLLER", "1")
