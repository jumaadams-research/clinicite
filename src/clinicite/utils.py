"""Small shared helpers: JSONL I/O, seeding, text normalisation, lazy imports."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import re
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: str | os.PathLike) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - message path
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
    return rows


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict[str, Any]], append: bool = False) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


_WS = re.compile(r"\s+")
_PUNCT_EDGE = re.compile(r"^[\W_]+|[\W_]+$")


def normalize_text(text: str) -> str:
    """Case-fold, NFKC-normalise, collapse whitespace and strip edge punctuation."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _WS.sub(" ", text).strip()
    return _PUNCT_EDGE.sub("", text)


def stable_hash(text: str, n_chars: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n_chars]


def require(module: str, extra: str) -> Any:
    """Import an optional dependency with an actionable error message."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"'{module}' is required for this feature. Install it with: pip install 'clinicite[{extra}]'"
        ) from exc


def blocks(gr, css: str, title: str, theme=None):
    """Create gr.Blocks that applies css/theme on Gradio 4–5 (constructor) and 6+ (launch)."""
    import functools

    if int(gr.__version__.split(".")[0]) >= 6:
        app = gr.Blocks(title=title)
        app.launch = functools.partial(app.launch, css=css, theme=theme)
        return app
    return gr.Blocks(css=css, title=title, theme=theme)
