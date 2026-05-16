"""Generate final summary reports from complete_tables_v2_phi7_predicted.md."""

from __future__ import annotations

from collections import Counter, OrderedDict
from pathlib import Path
import re

from experiments.reporting import (
    ModelTable,
    PHYSICAL_SECTION_TITLE,
    SYNTHETIC_SECTION_TITLE,
    current_timestamp_pair,
    save_grouped_markdown_report,
)


SOURCE_FILENAME = "complete_tables_v2_phi7_predicted.md"
SOURCE_HEADINGS = {
    "synthetic": "## Table 2. Synthetic channel families",
    "physical": "## Table 3. Physical spin-chain families",
}


def generate_reference_reports(project_root: str | Path,
                               generated_at: str | None = None,
                               suffix: str | None = None) -> dict[str, Path]:
    """Generate the final synthetic and physical summary reports."""
    project_root = Path(project_root)
    source_path = project_root / SOURCE_FILENAME
    if suffix is None or generated_at is None:
        inferred_suffix, inferred_generated_at = current_timestamp_pair()
        suffix = suffix or inferred_suffix
        generated_at = generated_at or inferred_generated_at

    parsed = parse_reference_tables(source_path)
    outputs = {
        "synthetic": project_root / "result" / f"batch_synthetic_{suffix}.md",
        "physical": project_root / "result" / f"batch_physical_{suffix}.md",
    }

    synthetic_tables = parsed["synthetic"]
    physical_tables = parsed["physical"]

    save_grouped_markdown_report(
        path=outputs["synthetic"],
        title="MPS Batch Experiment Report",
        metadata=OrderedDict([
            ("Scope", "batch experiment"),
            ("Run type", "synthetic"),
            ("Models", [table.model_name for table in synthetic_tables]),
            ("Formulas", ["Φ₁", "Φ₂", "Φ₃", "Φ₄", "Φ₅", "Φ₆", "Φ₇"]),
            ("Bond dimensions", [16, 32, 64, 128]),
            ("Generated at", generated_at),
            ("Total experiments", 140),
        ]),
        sections=OrderedDict([(SYNTHETIC_SECTION_TITLE, synthetic_tables)]),
        summary_counts=parsed["synthetic_summary"],
    )

    save_grouped_markdown_report(
        path=outputs["physical"],
        title="MPS Batch Experiment Report",
        metadata=OrderedDict([
            ("Scope", "batch experiment"),
            ("Run type", "physical"),
            ("Models", [table.model_name for table in physical_tables]),
            ("Formulas", ["Φ₁", "Φ₂", "Φ₃", "Φ₄", "Φ₅", "Φ₆", "Φ₇"]),
            ("Bond dimensions", [16, 32]),
            ("Generated at", generated_at),
            ("Total experiments", 42),
        ]),
        sections=OrderedDict([(PHYSICAL_SECTION_TITLE, physical_tables)]),
        summary_counts=parsed["physical_summary"],
    )

    return outputs


def parse_reference_tables(source_path: str | Path) -> dict[str, object]:
    """Parse the synthetic and physical summary tables from the source document."""
    text = Path(source_path).read_text(encoding="utf-8")
    synthetic_table_lines = _extract_first_table_after_heading(text, SOURCE_HEADINGS["synthetic"])
    physical_table_lines = _extract_first_table_after_heading(text, SOURCE_HEADINGS["physical"])

    synthetic_tables = _parse_model_tables(synthetic_table_lines)
    physical_tables = _parse_model_tables(physical_table_lines)

    return {
        "synthetic": synthetic_tables,
        "physical": physical_tables,
        "synthetic_summary": _count_verdicts(synthetic_tables),
        "physical_summary": _count_verdicts(physical_tables),
    }


def _extract_first_table_after_heading(text: str, heading: str) -> list[str]:
    start = text.index(heading)
    lines = text[start:].splitlines()[1:]

    in_table = False
    table_lines: list[str] = []
    for line in lines:
        if line.startswith("|"):
            table_lines.append(line)
            in_table = True
            continue
        if in_table:
            break
    return table_lines


def _parse_model_tables(table_lines: list[str]) -> list[ModelTable]:
    if len(table_lines) < 3:
        return []

    header_parts = _split_markdown_row(table_lines[0])
    d_columns = [part for part in header_parts[2:]]

    grouped_rows: "OrderedDict[str, list[tuple[str, list[str]]]]" = OrderedDict()
    current_model = ""

    for line in table_lines[2:]:
        parts = _split_markdown_row(line)
        if len(parts) < len(header_parts):
            continue

        model_name = parts[0] or current_model
        current_model = model_name
        formula_name = _strip_emphasis(parts[1])
        cells = [_strip_emphasis(part) for part in parts[2:]]
        grouped_rows.setdefault(model_name, []).append((formula_name, cells))

    return [
        ModelTable(model_name=model_name, d_columns=d_columns, rows=rows)
        for model_name, rows in grouped_rows.items()
    ]


def _split_markdown_row(line: str) -> list[str]:
    return [part.strip() for part in line.strip().strip("|").split("|")]


def _strip_emphasis(text: str) -> str:
    return re.sub(r"\*\*|\*", "", text).strip()


def _count_verdicts(tables: list[ModelTable]) -> Counter:
    counts: Counter = Counter()
    for table in tables:
        for _, cells in table.rows:
            for cell in cells:
                verdict = _extract_verdict(cell)
                counts[verdict] += 1
    return counts


def _extract_verdict(cell: str) -> str:
    cleaned = cell.strip()
    if cleaned in {"– / TO / –", "- / TO / -"}:
        return "TO"
    return cleaned.split("/")[0].strip()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    outputs = generate_reference_reports(root)
    for run_type, path in outputs.items():
        print(f"{run_type}: {path}")
