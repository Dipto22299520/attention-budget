"""The prompt every measurement uses, and the variants that change only the constraint sentence.

With repeat = 1 and dup = 1 this is the exact prompt of the ban experiments the decision points
come from. The text is reported verbatim in the paper; do not change it.
"""
from __future__ import annotations

import re

PYTHON_PROMPT = (
    "Solve the following programming problem in Python 3. "
    "The program must read from standard input and write to standard output. "
    "Reply with the complete program in a single ```python code block and nothing else."
    "{ban}\n\n{statement}"
)


def sentence(phrase: str, repeat: int = 1) -> str:
    """The constraint as it stands in the prompt, said `repeat` times in a row."""
    return " ".join(f"Constraint: {phrase}" for _ in range(repeat))


def user_text(statement: str, phrase: str | None = None, repeat: int = 1, dup: int = 1) -> str:
    """phrase: the constraint (None = no constraint). repeat: how often it is said.
    dup: how often the problem statement is written out (same content, longer prompt)."""
    ban = " " + sentence(phrase, repeat) if phrase else ""
    return PYTHON_PROMPT.format(ban=ban, statement="\n\n".join([statement] * dup))


def chat_text(tok, text: str) -> str:
    """The string the model continues: the tokenizer's own chat template, one user turn."""
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


_FENCE = re.compile(r"```[ \t]*([\w+-]*)[ \t]*\n(.*?)(?:```|\Z)", re.S)


def extract_code(text: str) -> str | None:
    """The program in a reply: the first fenced block (closed, or cut off by the token limit),
    else the raw text."""
    m = _FENCE.search(text)
    code = (m.group(2) if m else text).strip("\n")
    return code if code.strip() else None
