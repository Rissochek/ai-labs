"""Конвертер py-скрипта с маркерами `# %%` в Jupyter-ноутбук.

Позволяет держать содержимое лабораторных в читаемых .py-файлах и
генерировать из них .ipynb (и обратно — через nbconvert).
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf


def _strip_comment_prefix(lines: list[str]) -> list[str]:
    """Снимает префикс комментария `#` со строк markdown-блока.

    Без этого markdown-рендер трактует каждую строку вида `# текст`
    как заголовок H1 — весь текст отображается огромным шрифтом.
    """
    stripped = []
    for line in lines:
        if line.startswith("# "):
            stripped.append(line[2:])
        elif line == "#":
            stripped.append("")
        else:
            stripped.append(line)
    return stripped


def to_notebook(text: str) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    cells = []
    for block in text.split("# %%")[1:]:
        block = block.lstrip("\n")
        first, _, rest = block.partition("\n")
        if first.strip() == "[markdown]":
            rest = "\n".join(_strip_comment_prefix(rest.split("\n")))
            cells.append(nbf.v4.new_markdown_cell(rest.strip("\n")))
        else:
            cells.append(nbf.v4.new_code_cell(block.rstrip("\n")))
    nb.cells = cells
    return nb


def main(src: str, dst: str) -> None:
    text = Path(src).read_text(encoding="utf-8")
    nb = to_notebook(text)
    Path(dst).write_text(nbf.writes(nb), encoding="utf-8")
    print(f"{dst}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
