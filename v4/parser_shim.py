"""Shim for a wording change the V3 parser does not know (found 2026-11-30 on Qatar 2026).

From 2026, race control writes "VSC DEPLOYED" / "VSC ENDING" instead of "VIRTUAL SAFETY CAR DEPLOYED" /
"VIRTUAL SAFETY CAR ENDING". The V3 parser (src/pitwall_bench/data.py, unchanged, SHA-checked) accepts the
short form for DEPLOYED but only the long form for ENDING, so a 2026 VSC never ends: every later lap is
labelled neutralised and dropped (targets AND clean history). Every 2018-2025 race uses the long form.

The shim rewrites the short ENDING message to the long form before the parser sees it; nothing else changes.
The parser file itself stays byte-identical.
"""
from __future__ import annotations

import copy
import re

_SHORT_ENDING = re.compile(r"^\s*VSC ENDING\b", re.IGNORECASE)


def fix_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        text = str(m.get("message", ""))
        if _SHORT_ENDING.match(text):
            m = copy.copy(m)
            m["message"] = _SHORT_ENDING.sub("VIRTUAL SAFETY CAR ENDING", text)
        out.append(m)
    return out


def fix_raw(raw: dict) -> dict:
    """raw endpoints dict (as passed to data.normalize_session) with race_control fixed."""
    if "race_control" not in raw:
        return raw
    return {**raw, "race_control": fix_messages(raw["race_control"])}
