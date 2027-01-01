![ColorForge: film physics for the raw files your phone already shoots](assets/banner.png)

![Research use only](https://img.shields.io/badge/use-research%20only-b31b1b) ![Non-commercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-555)

**Version 2.0, the final release, by Huynh Ton Phuc.** A desktop colour app built with phone photographers in mind: shoot raw on your phone, open the DNG, choose a film. Four modules: **ChromeForge** simulates colour slide film, **NegaForge** simulates colour negative film printed in a darkroom, **CineForge** grades a photo like a film still, and **ReversalForge** turns camera scans of film negatives into colour pictures. Each simulates or measures rather than applying a preset. Camera raw works too.

![The same phone raw file: the phone's own preview on the left, ColorForge's Kodachrome Legacy card on the right](assets/gallery/mountain_before_after.jpg)

*One Redmi Turbo 4 Pro raw file. Left: the phone's own preview. Right: the Kodachrome Legacy card with exposure +0.7 EV and saturation -15.*

> **Research use only.** ColorForge is a personal research project, published for study and research. It is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE); commercial use is not licensed. It is not open source in the OSI sense, it is not a product, and there is no warranty or support promise.

## Project status: finished, open to new hands

Version 2.0 is the final release from the author. The project is complete and no further development is planned here. Anyone is welcome to continue it: fork it and build creative improvements, under the same licence (non-commercial). [docs/APP_SPEC.md](docs/APP_SPEC.md) maps how the app works, function by function, with measured speeds and a list of open work to start from. See [CONTRIBUTING.md](CONTRIBUTING.md).

> **Download and start, no setup.** ColorForge 2.0 also comes rewritten in Rust: the same four modules as one native program for Windows (64-bit Intel and AMD) and macOS (Apple silicon). [Download](https://github.com/huynhtonphuc-git/ColorForge/releases/latest) · [how to start it and what differs](rust/README.md). The rest of this page describes the Python program.

## Modules

| Module | What it does | Status |
|---|---|---|
| **ChromeForge** | Slide film emulation: Kodachrome (K-14) and nine E-6 films, from the makers' data sheets | Available |
| **NegaForge** | Negative film emulation: 16 negative films printed on 6 RA-4 papers or 2 cine print films, with print exposure and printer lights | Available |
| **CineForge** | Automatic cinematic grading: analyses the scene, offers looks with one recommended, renders the chosen look at full size. The Rust app adds controls in scene light, your own looks, sets and HDR files | Available |
| **ReversalForge** | Scanned film to colour: camera scans of colour negative, black-and-white and slide film. A three-channel engine reads the whole roll and sets itself from it (film kind, grey balance, uneven light, film base) | In the app, with crop, turn and straighten; also on the command line ([how](src/reversalforge/README.md)) |

## Built with phone photographers in mind

Phone raw is the starting point here, not an afterthought:

- **Noise is handled where it starts.** Small sensors are noisy, so raw is denoised on the sensor mosaic, using a noise model read from the photo itself.
- **The phone's own blur is removed before the film.** Film sharpness then acts on the scene rather than on the lens's softness. This measured profile exists only for the Redmi Turbo 4 Pro, the phone it was developed on; other phones' raw files open and go through the film, without this step.
- **Film effects are set in real sizes.** Scatter, edge effects and grain are set in micrometres on a film frame, not in pixels, so a phone photo keeps its own resolution and gets the same film structure as any other.
- **No gaming PC needed.** It was developed on a laptop with Intel Iris Xe graphics and no NVIDIA card. There, a 12.5 MP phone raw took about 7 to 21 seconds per card at full resolution.

## Gallery

Photos by Huynh Ton Phuc, shot as raw on a Redmi Turbo 4 Pro. Every card uses the same two slider changes, exposure +0.7 EV and saturation -15, and nothing is retouched. Images are reduced to fit this page, so fine grain is hard to see.

### Mountain at dawn

![Mountain photo through nine film cards](assets/gallery/mountain_cards.jpg)

### Bicycle

![Bicycle: the phone's preview beside the Kodachrome Digital card](assets/gallery/bike_before_after.jpg)

![Bicycle photo through nine film cards](assets/gallery/bike_cards.jpg)

### Tree

![Tree: the phone's preview beside the Provia Legacy card](assets/gallery/tree_before_after.jpg)

![Tree photo through nine film cards](assets/gallery/tree_cards.jpg)

## How it differs from presets and LUTs

Most film looks are a colour table or a stack of slider settings applied to a finished image. ColorForge instead follows the path light takes through film:

- **It starts from the sensor, not a finished image.** Bayer raw is read as its mosaic and denoised there, using a noise model taken from the photo itself, then brought into one working space: scene-linear BT.2020, D65, 32-bit float. Values outside 0-1 are kept.
- **Colour comes from dyes.** Scene light is projected onto each film's three layers, each layer's exposure sets a dye amount through the data-sheet curve, and the dyes filter the viewing light spectrally. Colour is an outcome of that chain rather than a target.
- **Spatial effects are physical sizes.** Light scatter, edge effects between layers and grain are set in micrometres on the film frame, so they don't depend on pixel count. Output resolution equals input resolution, except with ChromeForge's Real Film Texture switch on, which brings the image down to what the slide itself resolves.
- **Sharpness is non-linear, like chemistry.** Light first scatters in the emulsion (with halation off the base on clear-base E-6 films), then a first-developer diffusion model couples edge effects and interimage between layers; each film's model is fitted to the MTF its maker printed.
- **Grain follows the dye.** Grain is calibrated to the film's printed RMS granularity and is applied in dye amount, per layer, not added over the finished picture.
- **Film and look are separate.** Film data stays as measured. "Legacy" and "Digital" cards add a bounded grade on top, labelled as a look, not as film.
- **Input is routed by what the file is.** Bit depth, stacked versus single frame, and phone versus camera decide what happens; well-exposed high-bit files aren't "enhanced" just because they can be.
- **AI repairs, it does not colour.** AI models only contribute fine detail after a frequency split, so broad tone and colour stay with the physics. Any AI micro-contrast in an export also saves a mask of what changed.
- **It runs on modest hardware.** Developed and tested on an Intel Iris Xe laptop: vendor-neutral GPU display through WebGPU/Vulkan, AI through OpenVINO.

## The film cards

| Group | Cards |
|---|---|
| K-14, from maker data | Kodachrome 25, 64, 200 |
| E-6, from maker data | Velvia 50, Velvia 100F, Provia 100F, Astia 100F, Ektachrome E100, E100G, E100VS, EPN, 100D |
| Film plus fitted look | Kodachrome, Velvia 50 and Provia, each as Legacy and Digital |

Each card has its own curves, dyes, sensitivity, sharpness, grain and starting sliders. Also included: lens correction for camera raw, camera-sharpness and grain controls, Calibrate sliders, and a Painting oil effect. Export to HDR JPEG, JPEG, JPEG XL or linear DNG.

**Viewing the slide.** Lightbox, scan, projected screen, or a 35 mm projector (tungsten lamp, lens veil, room flare). Out-of-gamut colours are mapped at constant hue.

**Real Film Texture** (off by default). On, the photo is treated like a real slide: metered like a slide camera, developed with the film's dye bleed and grain cloud, seen through a film scanner, and brought down to the film's own resolution (about 4,500-4,800 px on the long side for most cards). Off, the photo keeps its full resolution.

## How it was calibrated

Film data comes from manufacturers' published technical data sheets, read from the drawing paths where possible. Dye data was checked against published spectral measurements of developed film. The looks were recalibrated and fused from statistics of many publicly shared pictures and scans; they were measured only, and no third-party images are in this repository. Numbers in stock files carry a provenance label: `datasheet` or `assumption`.

**Known issues, open for whoever continues the work.** Ektachrome 100D uses curves read from Kodak's data sheet; its grey balance is refitted to them. E-6 sharpness runs higher than the data sheets' MTF at 10-35 cycles/mm (the developer model's interimage term). Default exposure runs dark on backlit scenes (Real Film Texture's slide meter does not pull down for highlights). The Velvia green cast of 1.0 is fixed: the couplings of Velvia 50 and 100F are now fitted with uncertainty to a measured target.

**Be sceptical of the realism claim.** Interimage is not published by any maker and is an assumption, thickness and coupler structure in E-6 are only captured indirectly, the looks rest on small hand-picked sets, and no card has been checked against a real slide viewed next to the screen. Treat every card as an interpretation.

## Download and run (no programming needed)

You need a Windows 10 or 11 PC (64-bit), about 3 GB of free disk space and an internet connection for the first start.

1. **Download.** On this page, click the green **Code** button, then **Download ZIP**. Or download the newest version from [Releases](../../releases).
2. **Unzip.** Right-click the downloaded file, choose **Extract All…**, and pick a folder you can find again, for example `Documents`.
3. **Start.** In the unzipped folder, double-click **`Start ColorForge.bat`**.
   - If Windows says *"Windows protected your PC"*, click **More info**, then **Run anyway**. If it asks *"Do you want to run this file?"*, click **Run**. Windows asks this for every file downloaded from the internet.
   - **The first start installs ColorForge**: it downloads Python and the packages it needs (about 2 GB) into the ColorForge folder only, and takes 5 to 15 minutes. Keep the black window open. Nothing is installed elsewhere on your PC.
4. **Use it.** ColorForge opens in its own window. Open a raw photo (phone raw, camera raw or DNG; JPEG input is paused for now), choose a module at the top and a film or look, then export.

Every later start takes a few seconds. To stop ColorForge, close the black window. To remove it, delete the folder.

The app runs only on your PC, at http://127.0.0.1:8765. Nothing is uploaded. Raw sample files are not included, so open your own photos.

<details><summary>For developers</summary>

`env\setup.bat` makes the Python 3.12 environment in `env\cf`. It uses the installed `py -3.12` if there is one; otherwise it downloads [uv](https://github.com/astral-sh/uv) 0.13.7 into `env\uv`, which installs Python 3.12 there. `env\run_colorforge.bat` starts the app; add `--no-browser` to start only the server. Tests: `env\cf\python.exe -m pytest tests -q` (some tests skip because research files and sample photos aren't published). How the app works, function by function: [docs/APP_SPEC.md](docs/APP_SPEC.md).

</details>

## AI models

- **PMRID**, raw denoising. Wang, Y., Huang, H., Xu, Q., Liu, J., Liu, Y., Wang, J. *Practical Deep Raw Image Denoising on Mobile Devices.* ECCV 2020. Weights by Megvii Research, Apache-2.0. https://github.com/megvii-research/PMRID
- **Real-ESRGAN** (`realesr-general-x4v3`), optional micro-contrast. Wang, X., Xie, L., Dong, C., Shan, Y. *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data.* ICCV Workshops 2021. BSD-3-Clause. https://github.com/xinntao/Real-ESRGAN

Both architectures are re-implemented here and only the weights are loaded.

CineForge uses two optional vision models, not included. Models only measure the scene; they never set pixel colours. Without them CineForge still works, but the depth look, scene-matched film colours and the look ranker are off.

- **Depth Anything V2 Small** (Apache-2.0), near and far map for the depth look. https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf
- **SigLIP 2 base** (Apache-2.0), scene embedding. https://huggingface.co/google/siglip2-base-patch16-224

To add them, close ColorForge and double-click **`Add CineForge models.bat`** once (after the first start). It downloads about 2 GB, converts the models, deletes the downloads and keeps about 450 MB.

CineForge's look ranker (CineCritic) and its tone prior are proprietary trained models; only their weights ship, in `src/cineforge/data/models`. The film colour library holds numbers only, no frames.

## Built with

PyTorch, OpenVINO, NumPy, SciPy, OpenCV, Numba, colour-science, rawpy (LibRaw), lensfunpy (Lensfun), wgpu-py, Pillow, imagecodecs, tifffile and ExifRead. Three film cards use curves digitised by spectral_film_lut. See [NOTICE.md](NOTICE.md) for licences and all third-party credits.

## Licence

ColorForge's code, calibration, look data and trained model weights are under the [PolyForm Noncommercial License 1.0.0](LICENSE). It is published for research use; commercial use is not licensed. For anything commercial, ask first. The author keeps the right to offer other licences later. The logo and gallery photos are by Huynh Ton Phuc, under the same licence. Third-party parts keep their own licences.

Film names are trademarks of their owners and are used only to describe which film is simulated. This project isn't affiliated with or endorsed by any film maker or photographer.
