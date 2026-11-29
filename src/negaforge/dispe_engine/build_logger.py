"""
Real-time build and validation logger that appends new build entries and test
metrics directly into `PARADIGM_AND_BUILD_REPORT.md`.
"""

from datetime import datetime
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "PARADIGM_AND_BUILD_REPORT.md"


def append_build_entry(
    build_number: int,
    title: str,
    modules: List[str],
    what_was_built: List[str],
    validation_metrics: List[str],
) -> Path:
    """Append a structured build entry to PARADIGM_AND_BUILD_REPORT.md."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    mods_md = ", ".join(f"`{m}`" for m in modules)
    built_md = "\n".join(f"  * {line}" for line in what_was_built)
    metrics_md = "\n".join(f"  * {line}" for line in validation_metrics)

    entry = (
        f"\n---\n\n"
        f"### Build #{build_number:03d} — {title}\n"
        f"* **Timestamp:** `{now_str}`\n"
        f"* **Modules Added / Modified:** {mods_md}\n"
        f"* **What Was Built:**\n{built_md}\n"
        f"* **Validation Metrics:**\n{metrics_md}\n"
    )

    with open(REPORT_PATH, "a", encoding="utf-8") as f:
        f.write(entry)
    return REPORT_PATH

