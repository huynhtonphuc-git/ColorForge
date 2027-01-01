# ColorForge 3: notices

ColorForge is published for research use only, under the PolyForm Noncommercial License 1.0.0 (`LICENSE.txt` in a download, `../LICENSE` in the source). These parts keep their own terms; their texts are in `licences/`.

| Part | Licence | Credit |
|---|---|---|
| rawler (reads camera raw files) | LGPL-2.1-only | Daniel Vogelbacher and the dnglab and rawloader authors, https://github.com/dnglab/dnglab. This product includes DNG technology under license by Adobe. |
| lensfun for Rust (lens correction) | LGPL-3.0-or-later | its authors; after Lensfun by Andrew Zabolotny and contributors |
| Lensfun lens database, inside lensfun | CC BY-SA 3.0 | the Lensfun contributors, https://lensfun.github.io |
| PMRID weights (raw noise removal), `data/models/pmrid.cfb`, stored in another file format at half precision | Apache-2.0, `licences/PMRID.txt` | Megvii Research; Wang et al., ECCV 2020 |
| Digitised curves for Velvia 50, Provia 100F and Ektachrome 100D, inside `data/chromeforge` | MIT, `licences/spectral_film_lut.txt` | spectral_film_lut, Jan Lohse |
| jpeg-encoder | (MIT or Apache-2.0) and IJG | This software is based in part on the work of the Independent JPEG Group. |
| every other library | `licences/libraries.txt` | listed there with its source |

The two LGPL libraries are used unchanged. ColorForge's whole source and build instructions are public, so you can rebuild the program with your own version of either: change it in `Cargo.toml` and follow `README.md`. Nothing in ColorForge's licence limits this, or reverse engineering to debug such a change.

None of these projects endorses ColorForge.
