"""One call: analyse -> tonal style from light -> palette grade from colour -> TonalGrade -> render."""
from __future__ import annotations

from .analysis.stats import analyze, make_proxy
from .color.spaces import WORKING, RGBSpace
from .pipeline import render
from .planner.recommend import recommend_look
from .planner.tonalgrade import solve
from .styles.library import get_style


def auto_grade(rgb, tonal: str | None = None, palette: str | None = None, strength: float = 1.0,
               ev100: float | None = None, preset: str | None = None, working: RGBSpace = WORKING):
    """Returns (display-encoded image, GradeParams, report).

    Default: stage 1 picks the tonal style from light/tone, stage 2 picks the palette grade from
    colour; `tonal` / `palette` override either stage. `ev100` is the camera exposure value from
    EXIF (see imageio.read_exposure); without it day/night is guessed from image brightness.
    `preset` bypasses both stages with one of the fixed looks in styles/library.py.
    """
    proxy = make_proxy(rgb)
    stats = analyze(proxy, working)
    if preset:
        spec, info = get_style(preset), {"preset": preset}
    else:
        spec, info = recommend_look(stats, ev100, tonal, palette)
    params, plan_report = solve(proxy, stats, spec, strength, working)
    out = render(rgb, params, working)
    return out, params, {"stats": stats.to_dict(), "look": info, "plan": plan_report}
