"""The one documented exception to "module folders never import each other" . ReversalForge reads, never changes, NegaForge's
DISPE spectral database (vendored, unchanged: film profiles, camera sensitivities, illuminants), its data_rebuilt profiles and its
grading tools (grade.py). Nothing else in src/negaforge is used, and NegaForge imports nothing from here. (The print and lab-scanner
path that also used NegaForge's print runner was removed on 2026-12-18; the three-channel engine replaced it.)

Name clash rule: no file in src/reversalforge may share a name with a file in src/negaforge (runner, fastprint, grade, catalog,
frontend, nstudio), because both folders sit on sys.path."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; NEGA = ROOT / "src" / "negaforge"
for p in (str(NEGA), str(ROOT / "src" / "colorforge")):
    if p not in sys.path:
        sys.path.append(p)
import dispe_engine.spectral_data as SD
if not isinstance(getattr(SD, "_DB_INSTANCE", None), SD.SpectralDatabase) or Path(SD._DB_INSTANCE.data_dir).resolve() != (NEGA / "data_rebuilt").resolve():
    SD._DB_INSTANCE = SD.SpectralDatabase(NEGA / "data_rebuilt")
import grade as GR  # noqa: E402,F401  (rstudio imports GR from here)

db = SD.get_db

# ReversalForge's own film profiles (src/reversalforge/data/profiles), for films with no Kodak/Fuji data sheet, built from a
# published sibling plus what the roll measures (each file's metadata.provenance). Added to the shared profile cache under
# their own id; NegaForge's folder and lists are untouched.
LOCAL_PROFILES = HERE / "data" / "profiles"


def _load_local_profiles():
    d = db(); keep = d.data_dir
    for p in sorted(LOCAL_PROFILES.glob("*.json")):
        if p.stem not in d.profiles_cache:
            try:
                d.data_dir = LOCAL_PROFILES.parent; d.load_profile(p.stem)
            finally:
                d.data_dir = keep


_load_local_profiles()
