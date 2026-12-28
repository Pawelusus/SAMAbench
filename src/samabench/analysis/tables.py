"""A table that can be written as text."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Table:
    """A table with a title.

    Args:
        title: What the table shows.
        columns: The headings of the columns.
        alignment: One letter for each column: ``l`` for left and ``r`` for right.
        rows: The rows, each with one text for every column.
    """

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
