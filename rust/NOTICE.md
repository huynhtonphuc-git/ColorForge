# ColorForge 2.0 (Rust): notices

ColorForge is a personal, non-commercial research project. It is not sold and there is no plan to sell it. It contains no LUT, preset or profile from a commercial product, and no film maker or software company named in it sponsors or endorses it. It is published under the PolyForm Noncommercial License 1.0.0 (`LICENSE.txt` in a download, `../LICENSE` in the source). These parts keep their own terms; their texts are in `licences/`.

| Part | Licence | Credit |
|---|---|---|
| rawler (reads camera raw files) | LGPL-2.1-only | Daniel Vogelbacher and the dnglab and rawloader authors, https://github.com/dnglab/dnglab. This product includes DNG technology under license by Adobe. |
| lensfun for Rust (lens correction) | LGPL-3.0-or-later | its authors; after Lensfun by Andrew Zabolotny and contributors |
| Lensfun lens database, inside lensfun | CC BY-SA 3.0 | the Lensfun contributors, https://lensfun.github.io |
| PMRID weights (raw noise removal), `data/models/pmrid.cfb`, stored in another file format at half precision | Apache-2.0, `licences/PMRID.txt` | Megvii Research; Wang et al., ECCV 2020 |
| Digitised curves for Velvia 50, Provia 100F and Ektachrome 100D, inside `data/chromeforge` | MIT, `licences/spectral_film_lut.txt` | spectral_film_lut, Jan Lohse |
| Spectral profiles of NegaForge's films and papers, and targets for its print calibration, inside `data/negaforge` and `data/reversalforge` | CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ | spektrafilm profiles by Andrea Volpato, https://github.com/andreavolpato/spektrafilm. Changed: merged with curves read from Kodak and Fujifilm data sheets, resampled and refitted by Huynh Ton Phuc, 2026. Film modelling inspired by spektrafilm; none of its program code is included. These parts stay under CC BY-SA 4.0. |
| Curves of some NegaForge papers, and targets for its print calibration, inside `data/negaforge` and `data/reversalforge` | MIT, `licences/spectral_film_lut.txt` | spectral_film_lut, Jan Lohse, https://github.com/JanLohse/spectral_film_lut |
| Camera colour sensitivities, inside `data/negaforge` and `data/reversalforge` | CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/ | ssf-data, Glenn Butcher, and Jiang et al., WACV 2013. Changed: resampled and averaged. These parts stay under CC BY-NC-SA 4.0. |
| Depth Anything V2 Small (CineForge: near and far), `data/cineforge/vision/depth.cfb`, stored in another file format at half precision | Apache-2.0, same text as `licences/PMRID.txt` | Yang et al., NeurIPS 2024, https://github.com/DepthAnything/Depth-Anything-V2 |
| SigLIP 2 base, image half (CineForge: what a picture shows), `data/cineforge/vision/embed.cfb`, stored in another file format at half precision | Apache-2.0, same text as `licences/PMRID.txt` | Google, https://huggingface.co/google/siglip2-base-patch16-224 |
| Form of CineForge's display tone curve | Apache-2.0, same text as `licences/PMRID.txt` | Academy of Motion Picture Arts and Sciences, ACES 2.0. Changed: own constants and solver. |
| Gamut clipping in CineForge | MIT, `licences/gamut_clipping.txt` | Björn Ottosson |
| jpeg-encoder | (MIT or Apache-2.0) and IJG | This software is based in part on the work of the Independent JPEG Group. |
| every other library | `licences/libraries.txt` | listed there with its source |

The two LGPL libraries are used unchanged. ColorForge's whole source and build instructions are public, so you can rebuild the program with your own version of either: change it in `Cargo.toml` and follow `README.md`. Nothing in ColorForge's licence limits this, or reverse engineering to debug such a change.

None of these projects endorses ColorForge.
