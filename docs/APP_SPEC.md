# ColorForge app spec: how it runs, function by function (version 2.0, final, 2026-12-21)

For anyone (person or agent) who continues ColorForge. Version 2.0.0 is the author's final release; forks with creative
improvements are welcome under the same licence (PolyForm Noncommercial 1.0.0, see `CONTRIBUTING.md`). This file covers how the
running app works, the contract every module follows, the main functions, measured speeds, and open work.
Dev laptop: i7-12700H, Intel Iris Xe, 24 GB, Windows.

## 1. Runtime

| Part | Where | What it does |
|---|---|---|
| Server | `src/colorforge_app/server.py` | `ThreadingHTTPServer` on 127.0.0.1 (default port 8765; `--port N --no-browser` for tests). Standard library only |
| Worker | `server.worker()` | **One** thread that runs every heavy job from `jobs` (a `queue.Queue`): `module`, `open`, `physics`, `export`, `cine_preview`, `cine_render`. It starts ChromeForge at launch; it loads the other studios the first time their module is chosen |
| Page threads | `Handler.do_GET` | `view.jpg`, `before.jpg`, `crop.jpg`, `rev/frame.jpg`, `cine/look.jpg` run **on the request thread, alongside the worker**. Anything they read that the worker can replace must be read under a lock or as one snapshot (see NegaForge `_snap`) |
| State | `server.state` + `set_state(**k)` (under `lock`) | One dict that the pages poll at `/api/state`: `ready`, `busy`, `engine`, `message`, `error`, `file`, `generation`, `physics`, `plan`, `capture`, `seconds`, `auto_ev`, `exports`, `module`, plus `nega` / `rev` / `cine` panels |
| Studios | `server.studios[module id]`, `server.engines[module id]` | One studio object and its Python module per module. `cur()` returns the studio in use. Switching modules calls `purge()` on the others (frees their photos) |
| Output | `server.OUT` = `output/studio/` | Every export plus `history.jsonl` (settings of each export, to reproduce it) |
| Uploads | `server.INBOX` = `%TEMP%/colorforge_inbox` | Drag-and-drop copies |
| Security | `Handler._our_host`, `_local_only` | Refuses a foreign `Host` header (DNS rebinding); POST needs our host and a local client. `/api/open` and `/api/thumb` take only existing raw files |
| Thumbnails | `server.thumbs`, `make_thumb`, `THUMBS_MAX` = 600 | Strip thumbnails in memory, about 10 KB each |

Imports are flat: each folder sits on `sys.path`, and file names are unique across `src/*`; module folders never import each other (ReversalForge's `bridge.py` is the one exception, read only).

### 1.1 HTTP API

| Method | Path | Answer / job |
|---|---|---|
| GET | `/`, `/negaforge`, `/reversalforge`, `/cineforge` | Pages (`index.html` serves ChromeForge and NegaForge; `reversal.html`; `cine.html`). `page()` puts the version in `__VERSION__` |
| GET | `/modulebar.js`, `/wheels.js`, `/favicon.png` | Shared page parts |
| GET | `/api/modules` | `modules.MODULES` (the module bar) |
| GET | `/api/state` | The state dict above |
| GET | `/api/files[?near=...][&scans=1]` | Photo strip (`list_files`); `scans=1` lists scans for ReversalForge |
| GET | `/api/thumb?path=` | JPEG thumbnail |
| GET | `/api/view.jpg?<adjust>` | Preview through `cur().view(adj)` (`adjust_from(q)` reads the sliders) |
| GET | `/api/before.jpg?<adjust>` | Input picture, `cur().before(adj)` |
| GET | `/api/crop.jpg?x&y&w&h&which=film|before` | 1:1 tile, `cur().crop(...)` |
| GET | `/api/rev/frame.jpg?mirror&turns&angle` | ReversalForge crop tool: the framed scan, turned, not cropped (`rstudio.frame_view`) |
| GET | `/api/cine/look.jpg?id&<grade>` | CineForge look tile (`cinestudio.tile`) |
| POST | `/api/upload` | Drag and drop into the inbox |
| POST | `/api/browse` | Native file dialog (`browse_dialog`) |
| POST | `/api/open` `{path, physics?, purge?}` | Job `open` (raw files only; JPEG/JXL get 415) |
| POST | `/api/module` `{id}` | Job `module` |
| POST | `/api/physics` `{...}` | Job `physics` (re-opens when `input_key` changes, otherwise `run_physics`) |
| POST | `/api/export` `{format, adjust}` | Job `export` |
| POST | `/api/cine/preview`, `/api/cine/render` | CineForge jobs |
| POST | `/api/cine/look` `{do: picture, keep or forget}` | Rust version only: the user's own looks (`rust/crates/app/src/cine.rs`, `own`) |
| POST | `/api/reveal` | Shows the output folder |

## 2. The studio contract (all four modules)

Each module's engine file has the same shape, so `server.py` drives them all the same way.

| Name | Meaning |
|---|---|
| `PHYSICS_DEFAULTS` | Per-photo settings that need the worker (film, grain, denoise, frame...) |
| `ADJUST_DEFAULTS` | Live sliders, sent with each `view.jpg` (no job) |
| `FORMATS` | Export formats the page offers |
| `Studio(status=...)` | `status(**k)` reports progress into `server.state` |
| `open(path, physics)` -> `Session` | Read the file (via `ingest.load_scene`), then run physics. Sets `self.current` |
| `run_physics(s, p)` | Physics only, on the open photo |
| `input_key(p)` | Settings that need a re-read of the file (denoise, lens...) |
| `view(adj)` / `before(adj)` | Preview JPEG bytes (`PREVIEW_SIDE` = 1400 px long side in NegaForge and ReversalForge) |
| `crop(adj, x0, y0, w, h, which)` | 1:1 tile from full resolution; must equal the same region of the export |
| `export(adj, fmt, out_dir)` -> record | Full resolution file + a `history.jsonl` line |
| `purge()` | Free the photo |

## 3. Modules

### 3.1 ChromeForge (slide film): `src/chromeforge/studio.py`

Flow: `open` -> `restored_scene` (raw repair) -> `run_physics` -> `view` / `crop` / `export` through `develop`.

| Function | Job |
|---|---|
| `Studio.use(film_id)` | Loads a film card (stock + defaults) |
| `Studio.run_physics(s, p)` | `spectral_exposure.scene_to_logH` (scene -> layer log exposure) -> `first_developer_pde.apply` (optics, TIR halation; simulated films call `film_develop.apply`) -> `physical_grain.apply`. Graded cards: `_legacy_physics` (old interimage, acutance, `grain.py` / `dye_clouds.py`) |
| `Studio.develop(logH, adj, lut, upx, hdr)` | Colour stage: a baked 3D LUT (`lut`, `_baked`) on the GPU (`gpu.py`), or `develop_cpu` / `_optics_develop` for the projector and film-scanner views (`CPU_VIEWS`) |
| `Studio._graded(adj, logH)` | Calibrate wheels (`src/colorforge/wheels.py`) as layer log-exposure offsets, before the dyes |
| `Studio.export` | `jpeg_hdr` (`output.write_hdr_jpeg`, Ultra HDR gain map), `jpeg`, `jxl`, `dng` (linear) |
| `film_develop.apply(stock, lh, pitch_um, colour, edges)` | Baked development: `_tetra` (tetrahedral table, Numba), `share`, `_edges` (Numba, neighbour terms at 3 distances) |
| `physical_grain.apply(...)` | Two-scale dye-cloud grain, Parseval-calibrated to the sheet RMS at 48 µm; `grain_field.cloud_field` for the noise |
| `first_developer_pde._fft_filter` | Reflected pad + rFFT filter (scipy, all cores) |

Defaults: `film="k14"`, `grain=0.5`, `micro=1.0`, `interimage=0.6`, `real_film_texture=False`. Views: `lightbox`, `scan`, `projected`.

### 3.2 NegaForge (colour negative + darkroom print): `src/negaforge/nstudio.py`

Flow: `open` -> `run_physics` (develop the preview negative: `frontend.negative_config`, `runner.develop_negative`) -> `_print`
(tables A and B from `fastprint`) -> `view` / `crop` / `export`.

| Function | Job |
|---|---|
| `Studio._swap(s, neg, p)` / `_snap(s)` | Replace / read the negative, its settings and print tables together under `_lut_lock` |
| `Studio._print(s, D, adj, glare_from)` | Print: table A (negative density -> paper log exposure, keyed by film+paper), glare, table B (grading + paper curve, keyed by offsets and grade) |
| `Studio._lighttable(film_id, D)` | The negative as seen on a light table (negative view) |
| `Studio._develop_region(...)`, `_glare_from_preview(...)` | 1:1 tile: develop only the region (+96 px pad); glare taken from the preview |
| `Studio.export` | Develops the full negative, prints it; `jpeg`, `jxl`, `tiff` |
| `runner.develop_negative(raw, cfg, spectra)` | DISPE stages in row strips (`_row_strips`, `_pmap`, `STRIP_PX` = 2^19), plus NegaForge additions: measured-interimage DIR (`apply_dir_iie`), ISO grain (`iso_grain`) |
| `runner._cv_blur` / `_fft_blur` | Gaussian blur; sigma >= `FFT_SIGMA_PX` (100 px) by FFT |
| `fastprint.lut_a`, `lut_b_uniform`, `apply_b`, `_interp`, `glare` | Exact-sampled 3D print tables |
| `grade.make(adj)` | Calibrate grading in paper log exposure |

Rule: with the additions off, `runner` must equal the vendored DISPE engine.
`dispe_engine/` is never edited. Defaults: `film="kodak_portra_400"`, white balance and stops `native`.

### 3.3 ReversalForge (scanned negatives): `src/reversalforge/rstudio.py`

Flow: `open` (read scan, roll stage, frame) -> `run_physics` (dust, film ID, table) -> per frame `_adaptive` -> `view` / `crop` / `export`.

| Function | Job |
|---|---|
| `Studio.open(path, physics)` | `scan.read_raw` / `scan_density`, roll calibration (`scan.roll_*`), `adapt.analyse`; caches the scan so a new crop or film re-reads only what changed |
| `Studio.frame_view(mirror, turns, angle, side)` | Crop tool picture; `_geometry`, `_crop_box` |
| `Studio.run_physics(s, p)` | Dust (`dust.detect_fast`, `repair`), film ID (`film_id.identify_film`, top 3), inverse table (`_table` via `invert`) |
| `Studio._measure(s)` | Per-frame measurements, made once |
| `Studio._adaptive(s, D, adj, gain, region)` | Adaptive Tri-Chrome per frame (`adaptive_trichrome`): `veil_field`, `estimate_light`, `neutral_ridge` / `apply_ridge`, `chroma_denoise`, `print_contrast`, `saturate` |
| `Studio._trichrome(...)`, `_separate(...)` | Three-channel engine (`trichrome.py`: grey points, joint roll line, separation, meter, render) for slides and B&W |
| `Studio.render_region(...)` | Region render with padding: a 1:1 tile equals the export |
| `Studio.export` | `jpeg`, `jxl`, `tiff` |
| `bridge.py` | The one allowed cross-module import: NegaForge's spectral database (read only) plus its own films (`data/profiles`, e.g. `kodak_colorplus_200`) |

Defaults: `frame="auto"` (can be off), `film="auto"`, `denoise="high"`, `mirror`, `turns`, `angle` (±15°), `crop` (fractions).
CLI: `env\cf\python.exe src\reversalforge\rstudio.py ...` (`main`).

### 3.4 CineForge (automatic grading): `src/cineforge/cinestudio.py` (glue) + `cineforge_engine/` (the author's engine)

| Function | Job |
|---|---|
| `OPTIONS_DEFAULTS` (= `PHYSICS_DEFAULTS`), `GRADE_DEFAULTS`, `TONAL`, `FORMATS` | Options (strength, tonal, n_film, denoise, lens), Calibrate panel, scene kinds, formats |
| `Studio.open(path, options)` | CF-Scene + EV100 (`ev100`) -> `preview(s, options)`: the engine solves the looks |
| `Studio.look(s, id)`, `tile(id, g)` | Look tiles (engine output, only encoded here) |
| `Studio.render(id, fmt, out_dir, g)` | Full-size render through the engine's `finish_image`; `jpeg`, `png`, `tiff` |
| `grade(img, g)`, `graded_jpeg` | Calibrate panel on top of the chosen look |

The Rust version (`rust/crates/cine`) adds the new looks (`Options.fresh`), scene-light controls and two-light grading (`adjust.rs`), own looks (`recipe.rs`), sets, and the HDR, Display P3 and `.cube` outputs. The shared page `cine.html` shows these only when the server's state lists `cine.controls`.

The engine is the author's own design: the glue adapts to it, not the other way round. Models in `third_party/cineforge_vision`.

### 3.5 Shared core: `src/colorforge/`

| Function | Job |
|---|---|
| `ingest.load_scene(path, denoiser, lens)` | Any raw -> CF-Scene (BT.2020 D65 float32) + capture report; `route.py` picks denoise and blur removal |
| `cf_dng.py`, `camera_raw.py`, `lj92.py` | Phone DNG decoder (own tiles, `fastops.lj92_decode`), other raws via LibRaw unpack |
| `fastops.table`, `Curves` (`curves(stock)`) | Numba lookups: `amount(logH, c)`, `logH(amount, c)` |
| `fastops.by_rows(fn, h, w)` | NumPy steps in row strips (2^16 px) on threads; bit-identical. Never call Numba parallel kernels inside `fn` |
| `film.py` | Film colour maths and LUT bake (`bake_lut`, `scene_to_logH`, `auto_exposure`, `manual_white`) |
| `output.py` | `encode_jpeg`, `write_hdr_jpeg`, `write_jxl`, `write_linear_dng`, ICC profiles, gamut compression |
| `grain_field.py` | `cloud_field`, `aperture_variance`, `two_scale` (shared by ChromeForge and NegaForge grain) |
| `gpu.py` | WebGPU (wgpu) device and kernels; Iris Xe first |

## 4. Threads and exactness rules

- Numba runs on the OpenMP layer (`numba.threading_layer()` = `omp`). Physics runs only on the worker; page threads call colour stages.
- A speed edit must leave the output identical (or within float rounding), checked on reference renders. How it was done on 2026-12-21:
  NumPy elementwise steps cut into row strips (`fastops.by_rows`, `runner._pmap`) give bit-identical results; a Numba kernel without
  `fastmath` doing the same float32 ops in the same order matches NumPy exactly (`film_develop._edges`). Random fields stay sequential
  and in the same order, so grain stays the same for the same seed.
- State that the worker replaces and page threads read (NegaForge negative + tables) is swapped and read under one lock (`_swap` / `_snap`).
- The shared spectral database (`dispe_engine.spectral_data._DB_INSTANCE`) is created once; never replace it once it exists (ReversalForge adds its films to it).

## 5. Measured speed (dev laptop, 2026-12-21)

| Module | Step | Photo | Time |
|---|---|---|---|
| ChromeForge | open (input + physics) | Sony A7 V, 37 MP | 17.4 s (was 37.7) |
| ChromeForge | physics | Sony ZV-E10, 26 MP | 12.9 s (was 25.4) |
| ChromeForge | physics | iPhone XS / Samsung raw | 6.1 s / 6.4 s (were 13.1 / 14.9) |
| NegaForge | open / preview / slider / 1:1 | Sony A7 V, 37 MP | 10.9 s / 2.0 s / 0.66 s / 4.2 s |
| NegaForge | export | Sony A7 V, 37 MP | 91 s, 8 GB peak (was 416 s, 16 GB) |
| ReversalForge | open / preview / slider / export | 16 MP camera scan | 27 s / 3 s / 0.7 s / 24 s (were 38 / 7.3 / 3.05 / 66) |
| CineForge | full render | 12 MP | about 18 s |

Where time still goes (ChromeForge open, 37 MP): grain noise fields 3.5 s (8 sequential random fields), FFT filters 2.2 s, `_tetra` 1.7 s,
raw read 3.2 s. Profile every stage before and after any speed edit.

## 6. Tests

| Command | Needs the app? | Covers |
|---|---|---|
| `env\cf\python.exe -m pytest tests -q` | no | Film maths, ChromeForge v2, film development, grades, ISO grain, NegaForge print (`test_nstudio_print.py`), ReversalForge (`reversalforge_tests/`), CineForge engine (`cineforge_engine_tests/`) |

## 7. Future work

Bugs and gaps:
1. ReversalForge: very dark night frames can come out near-grey; `film_id` can confuse close films (Kodak ColorPlus 200 vs Fujifilm 400; the top 3 are shown in the page).
2. ReversalForge slides and B&W are tested only on synthetic data; real scans are needed.
3. `src/colorforge_nodes` (ComfyUI node pack) is still an empty skeleton.

Speed (keep output identical):
1. ChromeForge grain: the 8 random fields are sequential (3.5 s at 37 MP). A parallel generator would change the grain pattern, which is a look change, not a speed-up.
2. NegaForge 1:1 tile (4.2 s): `_develop_region` develops about 1 MP with a 96 px pad through every stage.
3. NegaForge export: scatter/halation and glare FFTs; DIR strip size (2^16 looked faster for DIR, slower elsewhere; timings noisy).
4. ReversalForge open (27 s): the roll stage per scan.
5. Raw read (`ingest`, about 3 s at 37 MP).

GUI:
1. ReversalForge page: the Export button is not sticky (ChromeForge's is).

