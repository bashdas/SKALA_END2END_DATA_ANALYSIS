"""Jinja2 템플릿으로 Markdown 분석 보고서를 생성한다."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined


def render_report(
    *,
    template_dir: Path,
    output_path: Path,
    context: dict[str, Any],
) -> Path:
    """Jinja2 Markdown 템플릿으로 분석 리포트를 생성합니다."""
    environment = Environment(
        loader=FileSystemLoader(template_dir),
        undefined=StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = environment.get_template("report_template.md.j2")
    rendered = template.render(**context)

    output_path.write_text(rendered, encoding="utf-8")
    return output_path
