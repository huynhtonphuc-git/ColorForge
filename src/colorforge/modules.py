"""ColorForge modules. The app's module bar is built from this list (served at /api/modules), so a new engine is added here, not in the page.

ChromeForge  slide (colour reversal) film emulation: raw or image in, film card, out. Engine: studio.py.
NegaForge    colour negative film emulation: negative, darkroom print, grading. Engine: src/negaforge/nstudio.py (DISPE engine inside).
ReversalForge  scanned film to colour: turns film scans, negative or positive, into a finished colour image. Engine: src/reversalforge/rstudio.py (Adaptive Tri-Chrome).
CineForge    automatic cinematic grading: measures the photo, offers about five looks, renders the chosen one. Glue: cinestudio.py; engine: cineforge_engine/ in the same folder.
"""

MODULES = [
    dict(id="chromeforge", name="ChromeForge", status="active", summary="Slide film emulation", engine="studio", url="/"),
    dict(id="negaforge", name="NegaForge", status="active", summary="Negative film emulation", engine="nstudio", url="/negaforge"),
    dict(id="reversalforge", name="ReversalForge", status="active", summary="Scanned film to colour", engine="rstudio", url="/reversalforge"),
    dict(id="cineforge", name="CineForge", status="active", summary="Automatic cinematic grading", engine="cinestudio", url="/cineforge"),
]
ACTIVE = [m for m in MODULES if m["status"] == "active"]
