from __future__ import annotations

import json
from typing import Any


def _stringify(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value)


def render_prompt(template: str, **values: Any) -> str:
    """Render known placeholders without interpreting JSON braces in prompts."""

    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", _stringify(value))
    return rendered

