"""NegaForge catalogue for the app: negative films (shelf) and print papers (Darkroom dropdown)."""
from dispe_engine.calibration import get_recommended_print_stock

FILMS = [
    dict(id="kodak_portra_160", name="Portra 160", process="C-41", era="1998–", swatch=["#c98d6e", "#9fae7a", "#6d93b0"], sheet="Kodak E-4051"),
    dict(id="kodak_portra_400", name="Portra 400", process="C-41", era="2010–", swatch=["#d08f68", "#9db177", "#5f8fb5"], sheet="Kodak E-4050"),
    dict(id="kodak_portra_800", name="Portra 800", process="C-41", era="1998–", swatch=["#d2895f", "#97ad70", "#5a87b0"], sheet="Kodak E-4040"),
    dict(id="kodak_portra_800_push1", name="Portra 800 +1", process="C-41 push", era="EI 1600", swatch=["#cf8058", "#93a86a", "#56809f"], sheet="Kodak E-4040"),
    dict(id="kodak_portra_800_push2", name="Portra 800 +2", process="C-41 push", era="EI 3200", swatch=["#cc7a52", "#90a466", "#527a99"], sheet="Kodak E-4040"),
    dict(id="kodak_ektar_100", name="Ektar 100", process="C-41", era="2008–", swatch=["#d2352b", "#6faa3a", "#1e64b0"], sheet="Kodak E-4046"),
    dict(id="kodak_gold_200", name="Gold 200", process="C-41", era="1988–", swatch=["#d9893b", "#a1ad4c", "#4c7fa8"], sheet="Kodak E-7022"),
    dict(id="kodak_ultramax_400", name="Ultramax 400", process="C-41", era="1990s–", swatch=["#d4743b", "#97a94d", "#4677a8"], sheet="Kodak E-7023"),
    dict(id="kodak_verita_200d", name="Verita 200D", process="C-41", era="", swatch=["#b98a72", "#93a184", "#6d8aa0"], sheet="spektrafilm only"),
    dict(id="fujifilm_c200", name="Fujicolor C200", process="C-41", era="2003–", swatch=["#c96b55", "#6fae6b", "#3e86b6"], sheet="spektrafilm / SFL"),
    dict(id="fujifilm_pro_400h", name="Pro 400H", process="C-41", era="2004–2021", swatch=["#c78572", "#7fb38c", "#5c97bd"], sheet="Fuji AF3-176E"),
    dict(id="fujifilm_xtra_400", name="Superia X-TRA 400", process="C-41", era="1998–", swatch=["#c55e4f", "#68a865", "#3a7bb1"], sheet="spektrafilm / SFL"),
    dict(id="kodak_vision3_50d", name="Vision3 50D", process="ECN-2", era="2011–", swatch=["#b9765a", "#8f9f6c", "#5a7f98"], sheet="Kodak 5203"),
    dict(id="kodak_vision3_250d", name="Vision3 250D", process="ECN-2", era="2010–", swatch=["#b7735a", "#8c9c6a", "#587c96"], sheet="Kodak 5207"),
    dict(id="kodak_vision3_200t", name="Vision3 200T", process="ECN-2", era="2010–", swatch=["#8a8aa8", "#7f9aa6", "#4f7fb5"], sheet="Kodak 5213"),
    dict(id="kodak_vision3_500t", name="Vision3 500T", process="ECN-2", era="2007–", swatch=["#8686a6", "#7c97a4", "#4c7cb3"], sheet="Kodak 5219"),
]
PAPERS = [
    dict(id="kodak_endura_premier", name="Kodak Endura Premier", group="RA-4 Kodak", cine=False),
    dict(id="kodak_supra_endura", name="Kodak Supra Endura", group="RA-4 Kodak", cine=False),
    dict(id="kodak_ultra_endura", name="Kodak Ultra Endura", group="RA-4 Kodak", cine=False),
    dict(id="kodak_ektacolor_edge", name="Kodak Ektacolor Edge", group="RA-4 Kodak", cine=False),
    dict(id="kodak_portra_endura", name="Kodak Portra Endura", group="RA-4 Kodak portrait", cine=False),
    dict(id="fujifilm_crystal_archive_typeii", name="Fuji Crystal Archive Type II", group="RA-4 Fuji", cine=False),
    dict(id="kodak_2383", name="Kodak Vision 2383", group="Cine print film", cine=True),
    dict(id="kodak_2393", name="Kodak Vision Premier 2393", group="Cine print film", cine=True),
]
for f in FILMS:
    f["cine"] = f["process"].startswith("ECN")
    f["recommended_paper"] = get_recommended_print_stock(f["id"])


def papers_for(film_id):
    """Cine negatives print on cine print film only; still negatives on RA-4 paper only (user decision)."""
    cine = film_id.startswith("kodak_vision3")
    return [p for p in PAPERS if p["cine"] == cine]
