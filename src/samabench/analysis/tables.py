"""A table that can be written as text and as LaTeX."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

_LATEX = {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    **{character: f"\\{character}" for character in "&%$#_{}"},
}


@dataclass(frozen=True, slots=True)
class Table:
    """A table with a title.

    Args:
        name: One word for the names of files, such as ``results``.
        title: What the table shows.
        columns: The headings of the columns.
        alignment: One letter for each column, as in LaTeX: ``l`` for left and ``r`` for
            right.
        rows: The rows, each with one text for every column.
    """

    name: str
    title: str
    columns: tuple[str, ...]
    alignment: str
    rows: tuple[tuple[str, ...], ...]

    def __str__(self) -> str:
        """Write the table with aligned columns, without its title."""
        lines = (self.columns, *self.rows)
        widths = [max(map(len, cells)) for cells in zip(*lines, strict=True)]
        rule = "-" * (sum(widths) + 4 * (len(widths) - 1))
        header, *rows = (
            "    ".join(
                cell.ljust(width) if side == "l" else cell.rjust(width)
                for cell, width, side in zip(line, widths, self.alignment, strict=True)
            ).rstrip()
            for line in lines
        )
        return "\n".join(f"   {line}" for line in (header, rule, *rows))

    def latex(self, comments: Iterable[str]) -> str:
        """Write the table as a ``tabular`` environment, which needs no package.

        Args:
            comments: Lines above the table that LaTeX does not show.
        """
        header, *rows = (
            " & ".join(map(_escape, line)) + r" \\"
            for line in (self.columns, *self.rows)
        )
        lines = [
            *(f"% {comment}" for comment in comments),
            rf"\begin{{tabular}}{{{self.alignment}}}",
            r"\hline",
            header,
            r"\hline",
            *rows,
            r"\hline",
            r"\end{tabular}",
        ]
        return "\n".join(lines) + "\n"


def _escape(text: str) -> str:
    """Write the characters that have a meaning in LaTeX so that it shows them.

    Args:
        text: The text of one cell.
    """
    return re.sub(r"[\\~^&%$#_{}]", lambda found: _LATEX[found[0]], text)
