"""Labeling prompts. Keep prompts as data so new datasets need no code changes.

A template receives ``{task_description}`` and ``{text}``. Select one with
``labeler.prompt`` in the config: a key below, or a path to a .txt file.
"""

from __future__ import annotations

from pathlib import Path

SYSTEM = (
    "You are a careful data annotator. You label one record at a time for a "
    "binary data-triage task and answer only in the requested JSON format."
)

PROMPTS = {
    "default": (
        "Task: decide whether the record below is RELEVANT.\n"
        "Relevant means: {task_description}\n"
        "Anything else is not relevant.\n\n"
        "<record>\n{text}\n</record>\n\n"
        'Answer with JSON: {{"relevant": true}} or {{"relevant": false}}.'
    ),
}


def get_template(name_or_path: str) -> str:
    if name_or_path in PROMPTS:
        return PROMPTS[name_or_path]
    path = Path(name_or_path)
    if path.is_file():
        return path.read_text()
    raise KeyError(f"Unknown prompt '{name_or_path}' (not a key in PROMPTS or a file)")


def render(template: str, task_description: str, text: str) -> str:
    return template.format(task_description=task_description, text=text)
