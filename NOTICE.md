# Notices: research purpose, credits and third-party parts

## What this project is

ColorForge is a **personal, non-commercial research project**. It studies how photographic film makes colour. It is **not sold, and there is no plan to sell it**: no paid version, no subscription, no advertising, no paid looks. Commercial use is not licensed; see [LICENSE](LICENSE) (PolyForm Noncommercial 1.0.0).

- **Written for this project.** ColorForge's engines are its own code. Every outside part we know of is in the tables below, with its author and licence.
- **No commercial looks inside.** No LUT, preset or profile from a commercial product was copied or converted for ColorForge, and none is included.
- **No affiliation.** Kodak, Kodachrome, Ektachrome, Portra, Fujifilm, Fujichrome, Velvia, Provia and all other names belong to their owners. They are used only to say which film a simulation describes. No film maker, camera maker, software company or author named here sponsors or endorses ColorForge.
- **Simulations, not the products.** A card is our own calculation from published measurements. It is not made, checked or approved by the film's maker.

**Is something of yours here that should not be?** Please [open an issue](https://github.com/huynhtonphuc-git/ColorForge/issues) naming the file. It will be looked at first, and corrected, credited or removed.

## Parts that keep their own licence

ColorForge's licence does not apply to these parts. You may use each one under its own terms, which ColorForge does not limit.

| Part | Where | Licence | Author and source |
|---|---|---|---|
| Spectral profiles of NegaForge's films and papers | `src/negaforge/data/profiles`; parts of `src/negaforge/data_rebuilt` and `src/reversalforge/data/profiles`; `rust/data/negaforge`, `rust/data/reversalforge` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | **Andrea Volpato, [spektrafilm](https://github.com/andreavolpato/spektrafilm)**. Changes: see below. |
| Targets for NegaForge's print calibration | `src/negaforge/data_rebuilt/calibration` and the Rust data made from it | CC BY-SA 4.0 | Fitted by ColorForge to results of spektrafilm (Andrea Volpato) and spectral_film_lut (Jan Lohse) |
| Curves of Velvia 50, Provia 100F, Ektachrome 100D and some papers; Status A densitometer table | `data/stocks/*_sheet.cfstock.json`, `src/negaforge/data_rebuilt`, `src/colorforge/densitometry.py`, and the Rust data made from them | MIT, [text](rust/licences/spectral_film_lut.txt) | **Jan Lohse, [spectral_film_lut](https://github.com/JanLohse/spectral_film_lut)** |
| Camera colour sensitivities | `src/negaforge/data/cameras`, `src/negaforge/data_rebuilt/cameras`, and the Rust data made from them | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | **Glenn Butcher, [ssf-data](https://github.com/butcherg/ssf-data)**; Jiang, Liu, Gu and Süsstrunk, WACV 2013. Changed: resampled and averaged. |
| PMRID weights (raw noise removal) and the network's form | `third_party/PMRID`, `src/colorforge/denoise.py`, `rust/data/models` | Apache-2.0, [text](third_party/PMRID/LICENSE) | **Megvii Research, [PMRID](https://github.com/megvii-research/PMRID)**; Wang et al., ECCV 2020. Changed: rewritten to load the same weights; half precision in the Rust version. |
| Real-ESRGAN Compact weights and the network's form | `third_party/RealESRGAN_compact`, `src/chromeforge/enhance.py` | BSD-3-Clause, [text](third_party/RealESRGAN_compact/LICENSE) | **Xintao Wang et al., [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)**. Changed: rewritten to load the same weights. |
| Gamut clipping in Oklab | `src/cineforge/cineforge_engine/color/gamut.py`, `rust/crates/cine/src/color.rs` | MIT, [text](rust/licences/gamut_clipping.txt) | **Björn Ottosson, [article and code](https://bottosson.github.io/posts/gamutclipping/)** |
| Form of the display tone curve | `src/cineforge/cineforge_engine/display.py`, `rust/crates/cine/src/grade.rs` | Apache-2.0, [same text as PMRID](third_party/PMRID/LICENSE) | **Academy of Motion Picture Arts and Sciences, ACES 2.0**. Changed: own constants and solver. |
| Libraries inside the Rust program | the downloads | [list with each licence](rust/licences/libraries.txt), [Rust notices](rust/NOTICE.md) | as listed |

**Inspired by spektrafilm.** NegaForge's film modelling is inspired by Andrea Volpato's spektrafilm. ColorForge's code is its own: none of spektrafilm's program code is used. What is adapted from it is film data, as listed above.

**Changes to the spektrafilm profiles**, made by Huynh Ton Phuc in November and December 2026: merged with curves read from Kodak and Fujifilm data sheets, resampled, refitted, and stored in another file format for the Rust version. The untouched originals are the files in `src/negaforge/data/profiles`. The wavelengths and widths of NegaForge's enlarger filters are the values that spektrafilm publishes.

## Installed separately, not included in the source

- CineForge's two optional vision models: **Depth Anything V2 Small** (Apache-2.0, Yang et al., NeurIPS 2024) and **SigLIP 2 base** (Apache-2.0, Google). They only measure a picture; they draw nothing. The Rust downloads include them, see [rust/NOTICE.md](rust/NOTICE.md).
- Python packages in `requirements.txt`, each under its own licence: PyTorch, OpenVINO, NumPy, SciPy, OpenCV, colour-science, rawpy (LibRaw), lensfunpy (Lensfun: LGPL-3 library, CC BY-SA 3.0 database), wgpu-py, Pillow, imagecodecs, tifffile, ExifRead and Numba.

## Where the numbers come from

- **Film curves** are measurements read from data sheets that Kodak and Fujifilm published. The sheets themselves are not included.
- **Card looks and CineForge's looks** rest partly on colour statistics measured from pictures by other people: shared film scans, shared digital photos (some made with a camera's own film modes), and stills of films. Only numbers derived from them are here; no such picture is included.
- **Anything not measured** is marked `assumption` in the data files.
