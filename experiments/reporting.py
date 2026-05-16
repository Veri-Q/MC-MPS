"""Markdown reporting utilities for experiment outputs."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

from experiments.benchmark import BenchmarkResult


RESULT_DIRNAME = "result"
SYNTHETIC_SECTION_TITLE = "Synthetic Results"
PHYSICAL_SECTION_TITLE = "Physical Results"

MODEL_DISPLAY_NAMES = {
    "aklt": "AKLT-like",
    "cluster": "Cluster-like",
    "random_gapped": "Random gapped",
    "near_critical": "Near-critical",
    "periodic": "Periodic",
    "tfim": "TFIM",
    "xxz": "XXZ",
    "kitaev": "Kitaev chain",
}

FORMULA_DISPLAY_NAMES = {
    "Phi1": "Φ₁",
    "Phi2": "Φ₂",
    "Phi3": "Φ₃",
    "Phi4": "Φ₄",
    "Phi5": "Φ₅",
    "Phi6": "Φ₆",
    "Phi7": "Φ₇",
}

SYNTHETIC_MODEL_ORDER = [
    "aklt",
    "cluster",
    "near_critical",
    "periodic",
    "random_gapped",
]

PHYSICAL_MODEL_ORDER = [
    "tfim",
    "xxz",
    "kitaev",
]

FORMULA_ORDER = [
    "Phi1",
    "Phi2",
    "Phi3",
    "Phi4",
    "Phi5",
    "Phi6",
    "Phi7",
]

SYNTHETIC_MODEL_NAMES = set(SYNTHETIC_MODEL_ORDER)
PHYSICAL_MODEL_NAMES = set(PHYSICAL_MODEL_ORDER)
SUMMARY_ORDER = ["T", "F", "U", "TO"]


@dataclass(frozen=True)
class ModelTable:
    """A single model's horizontal results table."""

    model_name: str
    d_columns: list[str]
    rows: list[tuple[str, list[str]]]


def current_timestamp_pair(now: datetime | None = None) -> tuple[str, str]:
    """Return matching filesystem and display timestamps."""
    now = now or datetime.now()
    return now.strftime("%Y%m%d_%H%M%S"), now.strftime("%Y-%m-%d %H:%M:%S")


def ensure_result_dir(project_root: str | Path) -> Path:
    """Ensure the result directory exists and return it."""
    result_dir = Path(project_root) / RESULT_DIRNAME
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def build_report_path(project_root: str | Path,
                      requested_path: str | None,
                      default_stem: str) -> Path:
    """Build a Markdown report path under result/ unless absolute."""
    result_dir = ensure_result_dir(project_root)

    if requested_path:
        candidate = Path(requested_path)
        target = candidate if candidate.is_absolute() else result_dir / candidate
    else:
        target = result_dir / f"{_sanitize_filename(default_stem)}.md"

    if target.suffix.lower() != ".md":
        target = target.with_suffix(".md")

    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def save_markdown_report(results: Iterable[BenchmarkResult],
                         path: str | Path,
                         title: str,
                         metadata: Mapping[str, object] | None = None) -> Path:
    """Write a report from benchmark results and return the saved path."""
    output_path = Path(path)
    output_path.write_text(
        render_markdown_report(results, title, metadata),
        encoding="utf-8",
    )
    return output_path


def save_grouped_markdown_report(path: str | Path,
                                 title: str,
                                 metadata: Mapping[str, object],
                                 sections: Mapping[str, Sequence[ModelTable]],
                                 summary_counts: Mapping[str, int]) -> Path:
    """Write a report from pre-grouped model tables and return the saved path."""
    output_path = Path(path)
    output_path.write_text(
        render_grouped_markdown_report(
            title=title,
            metadata=metadata,
            sections=sections,
            summary_counts=summary_counts,
        ),
        encoding="utf-8",
    )
    return output_path


def render_markdown_report(results: Iterable[BenchmarkResult],
                           title: str,
                           metadata: Mapping[str, object] | None = None) -> str:
    """Render benchmark results as a horizontal Markdown report."""
    results = list(results)
    sections = build_sections_from_results(results)
    summary_counts = Counter(result.verdict for result in results)
    metadata = _normalize_metadata(metadata or {})
    metadata.setdefault("Generated at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    metadata.setdefault("Total experiments", len(results))

    error_rows = [
        (
            format_model_name(result.model),
            format_formula_name(result.formula),
            _format_d_label(result.bond_dim),
            result.error or "-",
        )
        for result in results
        if result.error
    ]

    return render_grouped_markdown_report(
        title=title,
        metadata=metadata,
        sections=sections,
        summary_counts=summary_counts,
        error_rows=error_rows,
    )


def render_grouped_markdown_report(title: str,
                                   metadata: Mapping[str, object],
                                   sections: Mapping[str, Sequence[ModelTable]],
                                   summary_counts: Mapping[str, int],
                                   error_rows: Sequence[tuple[str, str, str, str]] | None = None) -> str:
    """Render a Markdown report from grouped tables."""
    metadata = _normalize_metadata(metadata)
    metadata.setdefault("Generated at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    metadata.setdefault("Total experiments", _count_cells(sections))

    lines = [f"# {title}", ""]

    lines.extend([
        "## Run Settings",
        "",
        "| Item | Value |",
        "| --- | --- |",
    ])
    for key, value in metadata.items():
        lines.append(f"| {escape_md(str(key))} | {escape_md(_stringify(value))} |")
    lines.append("")

    lines.extend(_render_summary_section(summary_counts))

    for section_title, tables in sections.items():
        if not tables:
            continue
        lines.append(f"## {section_title}")
        lines.append("")
        lines.append("Each cell uses the format `Verdict / Runtime / Memory`.")
        lines.append("")
        for table in tables:
            lines.extend(_render_model_table(table))

    if error_rows:
        lines.extend(_render_error_section(error_rows))

    return "\n".join(lines).rstrip() + "\n"


def build_sections_from_results(results: Iterable[BenchmarkResult]) -> "OrderedDict[str, list[ModelTable]]":
    """Group benchmark results into sectioned horizontal tables."""
    results = list(results)
    if not results:
        return OrderedDict()

    grouped: dict[str, dict[str, dict[str, dict[int, str]]]] = {}
    d_values_by_model: dict[str, set[int]] = {}

    for result in results:
        section_title = _section_title_for_model(result.model)
        model_bucket = grouped.setdefault(section_title, {}).setdefault(result.model, {})
        model_bucket.setdefault(result.formula, {})[result.bond_dim] = _format_result_cell(result)
        d_values_by_model.setdefault(result.model, set()).add(result.bond_dim)

    sections: "OrderedDict[str, list[ModelTable]]" = OrderedDict()
    for section_title in _ordered_section_titles(grouped.keys()):
        models = grouped.get(section_title, {})
        tables: list[ModelTable] = []
        for model_name in _ordered_model_names(models.keys(), section_title):
            formulas = models[model_name]
            d_values = sorted(d_values_by_model.get(model_name, set()))
            rows: list[tuple[str, list[str]]] = []
            for formula_name in _ordered_formula_names(formulas.keys()):
                cells = [formulas[formula_name].get(d_value, "-") for d_value in d_values]
                rows.append((format_formula_name(formula_name), cells))
            tables.append(
                ModelTable(
                    model_name=format_model_name(model_name),
                    d_columns=[_format_d_label(d_value) for d_value in d_values],
                    rows=rows,
                )
            )
        if tables:
            sections[section_title] = tables

    return sections


def format_model_name(name: str) -> str:
    """Return the display name for a model key."""
    return MODEL_DISPLAY_NAMES.get(name, name)


def format_formula_name(name: str) -> str:
    """Return the display name for a formula key."""
    return FORMULA_DISPLAY_NAMES.get(name, name)


def escape_md(value: str) -> str:
    """Escape Markdown table characters for safe rendering."""
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _render_summary_section(summary_counts: Mapping[str, int]) -> list[str]:
    counts = Counter(summary_counts)
    lines = [
        "## Verdict Summary",
        "",
        "| Verdict | Count |",
        "| --- | ---: |",
    ]
    for verdict in SUMMARY_ORDER:
        lines.append(f"| {verdict} | {counts.get(verdict, 0)} |")

    if counts.get("ERR", 0):
        lines.append(f"| ERR | {counts['ERR']} |")

    extra_keys = sorted(key for key in counts if key not in SUMMARY_ORDER and key != "ERR")
    for verdict in extra_keys:
        lines.append(f"| {escape_md(verdict)} | {counts[verdict]} |")

    lines.append("")
    return lines


def _render_model_table(table: ModelTable) -> list[str]:
    lines = [f"### {table.model_name}", ""]
    header = "| Formula | " + " | ".join(table.d_columns) + " |"
    separator = "| --- | " + " | ".join("---" for _ in table.d_columns) + " |"
    lines.extend([header, separator])

    for formula_name, cells in table.rows:
        row = "| " + escape_md(formula_name) + " | " + " | ".join(escape_md(cell) for cell in cells) + " |"
        lines.append(row)

    lines.append("")
    return lines


def _render_error_section(error_rows: Sequence[tuple[str, str, str, str]]) -> list[str]:
    lines = [
        "## Error Details",
        "",
        "| Model | Formula | D | Error |",
        "| --- | --- | --- | --- |",
    ]
    for model_name, formula_name, d_label, error_text in error_rows:
        lines.append(
            f"| {escape_md(model_name)} | {escape_md(formula_name)} | "
            f"{escape_md(d_label)} | {escape_md(error_text)} |"
        )
    lines.append("")
    return lines


def _format_result_cell(result: BenchmarkResult) -> str:
    return (
        f"{result.verdict} / "
        f"{result.runtime:.4g} / "
        f"{result.peak_memory_mb:.4g}"
    )


def _format_d_label(d_value: int) -> str:
    return f"D = {d_value}"


def _section_title_for_model(model_name: str) -> str:
    if model_name in PHYSICAL_MODEL_NAMES:
        return PHYSICAL_SECTION_TITLE
    return SYNTHETIC_SECTION_TITLE


def _ordered_section_titles(section_titles: Iterable[str]) -> list[str]:
    titles = list(section_titles)
    ordered = []
    for known in [SYNTHETIC_SECTION_TITLE, PHYSICAL_SECTION_TITLE]:
        if known in titles:
            ordered.append(known)
    ordered.extend(sorted(title for title in titles if title not in ordered))
    return ordered


def _ordered_model_names(model_names: Iterable[str], section_title: str) -> list[str]:
    names = list(model_names)
    if section_title == PHYSICAL_SECTION_TITLE:
        preferred = PHYSICAL_MODEL_ORDER
    else:
        preferred = SYNTHETIC_MODEL_ORDER

    ordered = [name for name in preferred if name in names]
    ordered.extend(name for name in names if name not in ordered)
    return ordered


def _ordered_formula_names(formula_names: Iterable[str]) -> list[str]:
    names = list(formula_names)
    ordered = [name for name in FORMULA_ORDER if name in names]
    ordered.extend(name for name in names if name not in ordered)
    return ordered


def _normalize_metadata(metadata: Mapping[str, object]) -> "OrderedDict[str, object]":
    normalized: "OrderedDict[str, object]" = OrderedDict()
    for key, value in metadata.items():
        if key in {"Model", "Models"}:
            normalized[key] = _normalize_model_metadata(value)
        elif key in {"Formula", "Formulas"}:
            normalized[key] = _normalize_formula_metadata(value)
        else:
            normalized[key] = value
    return normalized


def _normalize_model_metadata(value: object) -> object:
    if isinstance(value, (list, tuple, set)):
        return [format_model_name(str(item)) for item in value]
    return format_model_name(str(value))


def _normalize_formula_metadata(value: object) -> object:
    if isinstance(value, (list, tuple, set)):
        return [format_formula_name(str(item)) for item in value]
    return format_formula_name(str(value))


def _count_cells(sections: Mapping[str, Sequence[ModelTable]]) -> int:
    total = 0
    for tables in sections.values():
        for table in tables:
            total += len(table.rows) * len(table.d_columns)
    return total


def _sanitize_filename(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return value.strip("._") or "report"


def _stringify(value: object) -> str:
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item) for item in value) if value else "-"
    if isinstance(value, dict):
        if not value:
            return "-"
        return ", ".join(f"{key}={val}" for key, val in value.items())
    return str(value)
