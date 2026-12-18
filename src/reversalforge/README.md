# ReversalForge: scanned film to colour (three-channel engine, 2026-12-18; not in the app yet)

A camera scan of film (raw: a photo of the film on a light) -> a finished colour picture. Colour negative (C-41, ECN-2),
unmasked or cross-processed negative, black-and-white negative and slide film. The three colour records of the film are read as
three separate records and made positive on one exposure axis; there is no paper or lab-scanner model. The engine reads the
whole roll first and sets itself from it, so nothing is set per film. Engine file: `rstudio.py` (same shape as
`src/negaforge/nstudio.py`).

Command line, a whole roll:

    env\cf\python.exe src\reversalforge\rstudio.py <scan folder or files> <out folder> [--kind auto|colour_negative|clear_negative|bw_negative|slide] [--format jpeg|jxl|tiff] [--mirror] [--turns 0-3]

A roll scanned with a few frames of the bare light (no film) and one frame of blank film (unexposed, processed) gives the best
result: the uneven light and the film base are then measured per position. Without them the light and base are read from the
sprocket holes and the rebate.

## Stages

| Stage | File | What it does | Provenance |
|---|---|---|---|
| 1 Input | `scan.py` `read_raw`, `rstudio.py` | camera-native linear RGB, no white balance or matrix (the camera is a densitometer); PMRID raw denoise at full strength, then a share of the scan's own luma texture given back (denoise max 0, high 0.25 default, medium 0.5, low 0.85, off) | shares `assumption`; PMRID cannot tell grain from sensor noise |
| 1 Frame | `frame.py` | the picture box from the sprocket holes (`film_box`) or the frame edges (`frame_box`); the holder's soft edge trimmed (`trim_edges`, at most 1.3 % a side); mirror and quarter turns | thresholds `assumption` |
| 2 Scan | `scan.py` | light from the bare-light frames or the sprocket holes, its unevenness as a smooth field; base from the blank-film frame or the rebate; scan density D = -log10(scan / (light x base x field)), so the film base is 0 | measured; field shape `assumption` |
| 2 Dust | `dust.py` | dust, hair and scratches found on the scan densities (morphological top-hat, dust's channel shares, picture lines rejected), filled by normalised convolution plus matched grain; only masked pixels change; mask exported | classical, thresholds `assumption` |
| 3 Roll | `adapt.py` | the roll read once from small cached scans (900 px, about 30 s for 40 frames): film kind, grey points, sunlit white (below) | see below |
| 4 Positive | `trichrome.py` | separate, grey line, frame grey, exposure, tone (below) | see below |
| 5 Calibrate | NegaForge `grade.py` | grading in log exposure about mid grey; sliders: print exposure (+ darker), red/green/blue in printer points (0.025 log each) | as NegaForge |
| 6 Output | `rstudio.py` | full resolution, Display P3 (JPEG, JPEG XL, TIFF), dust mask, a `history.jsonl` record of every number used | |

## The roll (`adapt.py`)

| Step | What it does | Provenance |
|---|---|---|
| Film kind | `kind_of`: slide if over 30 % of a typical frame is below the base (a slide's rebate is black); black and white if the channels hardly differ (residual under 5 % of the green spread); colour negative if the base passes under 0.6 of red's light in blue (orange mask), else clear negative (cross-processed, unmasked). Measured base B/R 0.30-0.34 on three C-41 rolls | thresholds `assumption`, checked on three rolls |
| Grey points | `trichrome.grey_points`: per green-density band, the peak of the pooled histogram of R-G and B-G over all frames; each frame weighs its pixels, capped at 3 x the median frame, so one big single-colour frame cannot move the line (a roll-wide grey estimate, as in Kwon, US 5,959,720) | measured; cap `assumption` |
| Sunlit white | `trichrome.sun_ratio`: weighted median R/G and B/G over the three densest well-filled bands; 0.73 : 1 : 1.30 (median of three rolls) when the roll has no dense end | measured |
| Film data | the film's dye matrix and green contrast from its profile; `film="auto"` uses Kodak UltraMax 400 (a typical C-41 film) | `datasheet`; the choice `assumption` |
| Camera | from the raw's EXIF model; sensitivities from the DISPE database (Jiang et al. 2013; NEX-5N used for NEX-5R) | measured |

## The three-channel engine (`trichrome.py`)

The formulas are at the top of the file.

| Step | What it does | Provenance |
|---|---|---|
| Separate | half of the dyes' cross-talk removed by the inverse of the film's density matrix through the camera (`invert.py`: film dye and base spectra, camera sensitivities, scan light fitted to the measured light colour). Not for black and white or slides | matrix `datasheet`; share 0.5 `assumption` |
| Grey line | `fit_line`: red and blue density of a grey at every exposure, each layer D = gamma log10(1 + a H), fitted 80 % toward the roll's grey points and to its sunlit white. One line for the whole roll, so no crossover. Black and white: one line for all three | measured; 80 % share `assumption` |
| Frame grey | `frame_grey`: a small cast of a thin or shaded frame, at most 0.04 density, only when over 20 % of the frame is one clear grey, nothing at black | `assumption` |
| Exposure | H = 10^(E / gamma) - 1, gamma from the green curve; 0 at the film base, so black is measured. Slides: density above the clearest picture of the roll, read as transmission | `datasheet` |
| Tone | exposure and black per frame, one S-curve about 18 % grey, 60 % per channel, colour fading to grey in the deepest shadows. Slides keep their own tone | `assumption` |

Known limits: a mounted slide with no rebate in the frame is not detected (use `--kind slide`); the slide and black-and-white
paths have synthetic tests only so far; slides use camera RGB as Display P3 without a camera matrix.

The print and lab-scanner engine that came before (2026-11-17 to 2026-12-17: DISPE papers and cine print film, Noritsu and
Frontier scanner models, grey balance, luminance-first tone) was replaced by this engine on 2026-12-18.

`bridge.py` is the one documented exception to "module folders never import each other": ReversalForge reads NegaForge's DISPE
spectral database, film profiles and grade tools, and changes none of them. No file here may share a name with one in
`src/negaforge`. ReversalForge's own profiles for films with no data sheet are in `data/profiles` (each file's
`metadata.provenance`).

Tests: `tests/reversalforge_tests` (film model, light field, dust repair, frame tools, grey line recovery, a roll that one frame
cannot outvote, film kinds). Test scans are not in the repository.
