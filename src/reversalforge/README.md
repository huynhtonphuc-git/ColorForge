# ReversalForge: scanned film to colour (Adaptive Tri-Chrome, 2026-12-21; in the app, page `/reversalforge`)

A camera scan of film (raw: a photo of the film on a light) -> a finished colour picture. Colour negative (C-41, ECN-2),
unmasked or cross-processed negative, black-and-white negative and slide film. The three colour records of the film are read as
three separate records and made positive on one exposure axis; there is no paper or lab-scanner model. The engine reads the
whole roll first and sets itself from it, then measures every frame on its own (Adaptive Tri-Chrome, below), so nothing is
set per film or per frame by hand. No AI and no learned or fitted look anywhere in the colour and tone path. Engine file: `rstudio.py` (same shape as
`src/negaforge/nstudio.py`).

Command line, a whole roll:

    env\cf\python.exe src\reversalforge\rstudio.py <scan folder or files> <out folder> [--kind auto|colour_negative|clear_negative|bw_negative|slide] [--format jpeg|jxl|tiff] [--mirror] [--turns 0-3] [--frame auto|off] [--angle deg] [--crop x0,y0,x1,y1]

In the app (page `/reversalforge`): open a scan, then turn, mirror, straighten (up to 15 degrees) and crop it by hand; Auto frame (on by default) finds the picture box and levels a small skew first, and can be turned off. The crop and turn are applied to the framed scan before the per-frame stage, so the frame model, meter and contrast are measured on the picture you keep; a 1:1 view of any part of the frame gives the same pixels as the export.

A roll scanned with a few frames of the bare light (no film) and one frame of blank film (unexposed, processed) gives the best
result: the uneven light and the film base are then measured per position. Without them the light and base are read from the
sprocket holes and the rebate.

Speed (2026-12-21, 16 MP camera scan, dev laptop): open about 27 s, first preview about 3 s, slider about 0.7 s, export about 24 s. The frame is measured once on the preview (`Studio._measure`) and its scene cached, so a slider move, a 1:1 view or an export does not measure again; the smooth fields are built as resize-and-blur matrices.

## Stages

| Stage | File | What it does | Provenance |
|---|---|---|---|
| 1 Input | `scan.py` `read_raw`, `rstudio.py` | camera-native linear RGB, no white balance or matrix (the camera is a densitometer); PMRID raw denoise at full strength, then a share of the scan's own luma texture given back (denoise max 0, high 0.25 default, medium 0.5, low 0.85, off) | shares `assumption`; PMRID cannot tell grain from sensor noise |
| 1 Frame | `frame.py` | the picture box from the sprocket holes (`film_box`) or the frame edges (`frame_box`); the holder's soft edge trimmed (`trim_edges`, at most 1.3 % a side); then the user's geometry: mirror, quarter turns, straighten (rotation about the centre, edges replicated) and crop as fractions of the turned picture (`--frame off` skips the automatic box and levelling) | thresholds `assumption` |
| 2 Scan | `scan.py` | light from the bare-light frames or the sprocket holes, its unevenness as a smooth field; base from the blank-film frame or the rebate; scan density D = -log10(scan / (light x base x field)), so the film base is 0 | measured; field shape `assumption` |
| 2 Dust | `dust.py` | dust, hair and scratches found on the scan densities (morphological top-hat, dust's channel shares, picture lines rejected), filled by normalised convolution plus matched grain; only masked pixels change; mask exported | classical, thresholds `assumption` |
| 3 Roll | `adapt.py`, `film_id.py` | the roll read once from small cached scans (900 px): film kind, film identity, grey points, joint grey line under the frames' light, sunlit white (below) | see below |
| 4 Positive | `trichrome.py`, `adaptive_trichrome.py` | colour negatives: separation, then the Adaptive Tri-Chrome frame model (below). Slides and B&W: `trichrome.py` meter and tone | see below |
| 5 Calibrate | NegaForge `grade.py` | grading in log exposure about mid grey; sliders: print exposure (+ darker), red/green/blue in printer points (0.025 log each) | as NegaForge |
| 6 Output | `rstudio.py` | full resolution, Display P3 (JPEG, JPEG XL, TIFF), dust mask, a `history.jsonl` record of every number used | |

## The roll (`adapt.py`)

| Step | What it does | Provenance |
|---|---|---|
| Film kind | `kind_of`: slide if over 30 % of a typical frame is below the base (a slide's rebate is black); black and white if the channels hardly differ (residual under 5 % of the green spread); colour negative if the base passes under 0.6 of red's light in blue (orange mask), else clear negative (cross-processed, unmasked). Measured base B/R 0.30-0.34 on three C-41 rolls | thresholds `assumption`, checked on three rolls |
| Grey points | `trichrome.grey_points`: per green-density band, the peak of the pooled histogram of R-G and B-G over all frames; each frame weighs its pixels, capped at 3 x the median frame, so one big single-colour frame cannot move the line (a roll-wide grey estimate, as in Kwon, US 5,959,720) | measured; cap `assumption` |
| Sunlit white | `trichrome.sun_ratio`: weighted median R/G and B/G over the three densest well-filled bands; 0.73 : 1 : 1.30 (median of three rolls) when the roll has no dense end | measured |
| Film data | the film's dye matrix and green contrast from its profile. `film="auto"`: `film_id.identify_film`, likelihood of each candidate film from the roll's base colour and neutral slopes (UltraMax 400 when nothing fits); `detect_cinema_xpro` picks Vision3 50D's dye matrix for an ECN-2 film cross-processed in C-41 (base B/R >= 0.332 and a kinked grey line, measured on three rolls) | `datasheet`; tolerances and thresholds `assumption` |
| Scan light | white-LED spectrum fitted to the measured light colour (`invert.fit_light`) | measured; spectrum shape `assumption` |
| Camera | from the raw's EXIF model; sensitivities from the DISPE database (Jiang et al. 2013; NEX-5N used for NEX-5R) | measured |

## The roll stage (`trichrome.py`, `invert.py`)

| Step | What it does | Provenance |
|---|---|---|
| Separate | the dyes' cross-talk removed through a 3D inverse table of the film model (`invert.py`: dye and base spectra, camera sensitivities, scan light; Gauss-Newton, Tikhonov 0.008, DIR interimage 0.55), blended 0.8 and gated by the frame's measured density noise; off on an unrecoverable frame | model `datasheet`; blend, reg., DIR `assumption` |
| Grey line | `fit_joint_roll`: red and blue density of a grey at every exposure, each layer D = gamma log10(1 + a H), fitted jointly to the roll's grey points with each frame's light free along the daylight locus. One line for the roll, so no crossover | measured; weights `assumption` |
| Exposure | H = 10^(E / gamma) - 1, gamma from the green curve; 0 at the film base, so black is measured. Slides: density above the clearest picture of the roll, read as transmission | `datasheet` |

## Adaptive Tri-Chrome (`adaptive_trichrome.py`), per frame

Measured once on the preview (1400 px), applied at any size, in scene exposure H. The formulas are in the file.

| Step | What it does | Provenance |
|---|---|---|
| Veil floor | flare, fog, leak and mask rest: the frame's lower envelope (1 % floor of 14 tiles across, lower-expectile 2nd-order surface, only dark tiles count, never above the darkest nearby pixels). Its grey part removed except 15 % (the toe); the tint of every dark tile's black point removed in full. A tint at the black of a whole region is added light; a coloured object has its colour above its own black and is not touched. Subtracted, never scaled | measured per frame; tiles, 15 % `assumption` |
| Frame light | MAP of the frame's grey in log R/G, B/G, prior along (0.20) and across (0.08) the illuminant locus, applied only as far as the frame has greys | measured; priors `assumption` |
| Grey ridge | per luminance band (10), where the frame's greys sit: candidate peaks, one path through the bands by dynamic programming (mass, closeness to the roll grey or to a whole-frame cast, smoothness). Removed per pixel by its luminance only, so it cannot bleed; colour fades in the toe (little dye signal) | measured; spreads `assumption` |
| Colour noise | self-guided filter on log chromaticity, radius 90 um on the film, strength from the measured chroma noise; luminance untouched, colour edges above the noise kept | measured noise; radius `assumption` |
| Meter, tone | `trichrome.meter(adaptive)`, `trichrome.render` | `assumption` |
| Print contrast | the frame's scene log-luminance range (1 %..99 %, inner crop) onto L* with soft knees, as the negative's density range is printed; texture and clarity of L* x1.18 / x1.25 at 60 / 180 / 720 um with edge-preserving bases (no halos), black stays black. One factor per pixel, so the colour is unchanged | measured range; gains `assumption` |

Values stay signed (grain around black) until the colour noise filter; one clip at 0 after it.

Known limits: a mounted slide with no rebate in the frame is not detected (use `--kind slide`); the slide and black-and-white
paths have synthetic tests only so far; slides use camera RGB as Display P3 without a camera matrix.

The first three-channel positive (fixed frame grey and S-curve, 2026-12-18) was replaced by Adaptive Tri-Chrome on
2026-12-21. The print and lab-scanner engine that came before it (2026-11-17 to 2026-12-17: DISPE papers and cine print film, Noritsu and
Frontier scanner models, grey balance, luminance-first tone) was replaced by this engine on 2026-12-18.

`bridge.py` is the one documented exception to "module folders never import each other": ReversalForge reads NegaForge's DISPE
spectral database, film profiles and grade tools, and changes none of them. No file here may share a name with one in
`src/negaforge`. ReversalForge's own profiles for films with no data sheet are in `data/profiles` (each file's
`metadata.provenance`).

Tests: `tests/reversalforge_tests` (film model, light field, dust repair, frame tools, grey line recovery, a roll that one frame
cannot outvote, film kinds, roll stage, and Adaptive Tri-Chrome on synthetic frames: pink veil removed with a red object kept,
ridge by luminance only, colour noise without bleed, contrast without colour change). Test scans are not in the repository.
