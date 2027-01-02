![ColorForge: film physics for the raw files your phone already shoots](assets/banner.png)

![One raw photo of a mountain at dawn, cut into eight strips: the phone's preview, three slide films and four CineForge looks](assets/gallery/hero.jpg)

**One raw file from a phone, eight renderings.** ColorForge is a desktop colour app for raw photos. It does not paint a filter over your picture: it works out how much light reached each layer of a film, how much dye that light leaves behind, and what you see when a lamp shines through it.

**[Download for Windows or Mac](https://github.com/huynhtonphuc-git/ColorForge/releases/latest)** · [How to start it](rust/README.md#start-it) · [How a film card works](#how-a-film-card-is-built-from-physics) · [CineForge](#cineforge-grade-a-photo-like-a-film-still) · [Honest limits](#how-it-was-calibrated)

![Research use only](https://img.shields.io/badge/use-research%20only-b31b1b) ![Non-commercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-555) ![Windows and macOS](https://img.shields.io/badge/runs%20on-Windows%20x64%20%C2%B7%20macOS%20Apple%20silicon-2b6cb0)

> **Research only. Not for sale.** ColorForge is a personal research project by Huynh Ton Phuc into how film makes colour. It is not a product: nothing here is sold, there is no paid version, and none is planned. The source is public under the [PolyForm Noncommercial License 1.0.0](LICENSE), so commercial use is not licensed. It is not open source in the OSI sense, and it comes with no warranty. It contains no LUT, preset or profile from any commercial product. Every outside part is credited in [NOTICE.md](NOTICE.md).

## Four darkrooms in one app

| | Module | What it does |
|---|---|---|
| 🎞️ | **ChromeForge** | Colour slide film: Kodachrome and nine E-6 films, built from the makers' data sheets |
| 🌗 | **NegaForge** | Colour negative film: 16 films printed on 6 darkroom papers or 2 cinema print films, with print exposure and printer lights |
| 🎬 | **CineForge** | Reads the light of your photo and offers cinematic looks for it, one recommended |
| 🔄 | **ReversalForge** | Turns camera scans of real negatives into colour pictures, learning from the whole roll ([how](src/reversalforge/README.md)) |

Everything runs on your own computer. Nothing is uploaded, and no gaming graphics card is needed.

## How a film card is built from physics

Most film looks are a colour table laid over a finished picture. A ColorForge film card is the film itself, as far as its maker described it in print. Kodak and Fujifilm drew four kinds of curves for their films. ColorForge reads those drawings and runs your photo through them.

![Four charts of Kodachrome 64: layer sensitivity, density curves, dye colours and sharpness](assets/gallery/anatomy.png)

Here is one photo on its way through those curves:

![The bicycle photo as three black and white layer exposures, three dye images and the finished slide](assets/gallery/steps.jpg)

In the full app the slide goes through more steps, in the order light and chemistry take:

```mermaid
flowchart LR
  A["Raw file<br/>light as the sensor counted it"] --> B["Film layers<br/>three exposures"]
  B --> C["Development<br/>light scatter, edge effects,<br/>layers acting on each other"]
  C --> D["Dyes and grain<br/>in each layer"]
  D --> E["Viewing lamp<br/>light box, scan or projector"]
  E --> F["Your screen"]
```

- **Development is a small chemistry model.** Developer moves between bright and dark areas and between layers. That is what sharpens edges and separates colours. Each film's model is fitted to the sharpness curve its maker printed.
- **Grain grows in the dye.** It is set to the film's printed graininess, layer by layer, not sprinkled over the finished picture.
- **Sizes are real.** Scatter, edges and grain are measured in micrometres on a 35 mm frame, so the film looks the same whether the photo has 12 or 60 megapixels.
- **Every number says where it comes from.** Film files mark each value `datasheet` or `assumption`. Makers never published how strongly the layers act on each other, so that part is an assumption and says so.
- **AI never picks a colour.** It cleans noise and may add fine detail. Tone and colour stay with the film.

The code is short enough to read: [film.py](src/colorforge/film.py) holds the colour part, and [kodachrome_64.cfstock.json](data/stocks/kodachrome_64.cfstock.json) is the film.

### Twelve slide films on the light table

![The bicycle photo on twelve slide films, shown as mounted slides](assets/gallery/lighttable.jpg)

*The same raw file on each film. Exposure +0.7 EV for all, every other control untouched.*

| Group | Cards |
|---|---|
| Kodachrome (K-14), from maker data | Kodachrome 25, 64, 200 |
| E-6, from maker data | Velvia 50, Velvia 100F, Provia 100F, Astia 100F, Ektachrome E100, E100G, E100VS, EPN, 100D |
| Film plus a fitted look, labelled as a look | Kodachrome, Velvia 50 and Provia, each as Legacy and Digital |

![Three photos split in half: the phone's preview on the left, a film card on the right](assets/gallery/pairs.jpg)

*Left half: the phone's own preview. Right half: the film card, exposure +0.7 EV.*

![The ChromeForge page of the app](assets/gallery/app_chrome.jpg)

**Real Film Texture** is a switch, off by default. On, the photo is metered like a slide camera would, gets the film's dye bleed and grain cloud, passes through a film scanner and comes down to what the film itself resolves, about 4,500 to 4,800 pixels on the long side for most cards. Off, the photo keeps its full resolution.

## CineForge: grade a photo like a film still

![One dawn photo before grading and with eight CineForge looks](assets/gallery/looks.jpg)

*Made in the app from one raw file. Exposure +0.5 EV and shadows +20 for all nine pictures, so the small versions read well here. Without them the looks are darker.*

A preset does the same thing to every photo. CineForge looks first: how bright was the scene, which colours does its light have, what is near and what is far? Then it works out looks for that light and explains each one in a line.

![The CineForge page of the app: the original, the recommended look, more looks below and the controls on the right](assets/gallery/app_cine.jpg)

- **Looks for this photo.** One recommended, others that differ from it on purpose: gentle, golden, cold, silver, black and white, and colours measured in films.
- **18 controls on the light of the scene.** They act before the picture is made for the screen, so highlights the camera recorded can come back.
- **Two lights, two hands.** When a photo has a warm and a cool light, each can be made brighter, dimmer or another colour on its own.
- **Your own looks.** Keep one you made, or measure one in a picture you like. It is solved again for every new photo.
- **Sets.** Mark photos in the strip and give them one look, each solved on its own light.
- **Files for real screens.** HDR JPEG, Display P3 in TIFF and JPEG XL, and a .cube table for other editors.

The controls, two lights, own looks, sets and these file types are in the downloadable app; the older Python version has the looks only.

No blur, no glow, no vignette, and no pixels made by AI. Its two vision models only measure the scene.

## Made for phone raw, happy with camera raw

- **Noise is handled where it starts:** on the sensor's own mosaic, with a noise model read from the photo.
- **The phone's blur is removed before the film,** so film sharpness acts on the scene and not on a soft lens. This measured profile exists only for the Redmi Turbo 4 Pro. Other phones' raw files work, without this step.
- **Output resolution is input resolution,** unless you switch Real Film Texture on.
- **Exports:** HDR JPEG, JPEG, JPEG XL or linear DNG.

## How it was calibrated

Film data comes from manufacturers' published technical data sheets, read from the drawing paths where possible. Dye data was checked against published spectral measurements of developed film. The looks were recalibrated and fused from statistics of many publicly shared pictures and scans; they were measured only, and no third-party images are in this repository. Numbers in stock files carry a provenance label: `datasheet` or `assumption`.

**Known issues, open for whoever continues the work.** Ektachrome 100D uses curves read from Kodak's data sheet; its grey balance is refitted to them. E-6 sharpness runs higher than the data sheets' MTF at 10-35 cycles/mm (the developer model's interimage term). Default exposure runs dark on backlit scenes (Real Film Texture's slide meter does not pull down for highlights). The Velvia green cast of 1.0 is fixed: the couplings of Velvia 50 and 100F are now fitted with uncertainty to a measured target.

**Be sceptical of the realism claim.** Interimage is not published by any maker and is an assumption, thickness and coupler structure in E-6 are only captured indirectly, the looks rest on small hand-picked sets, and no card has been checked against a real slide viewed next to the screen. Treat every card as an interpretation.

## Get it

**The app, no setup:** [download for Windows (64-bit) or macOS (Apple silicon)](https://github.com/huynhtonphuc-git/ColorForge/releases/latest). It is one native program written in Rust. [How to start it, and what differs from the Python version](rust/README.md).

No sample photos are included: open your own raw files.

<details><summary><b>The original Python version (Windows)</b></summary>

You need a Windows 10 or 11 PC (64-bit), about 3 GB of free disk space and an internet connection for the first start.

1. **Download.** On this page, click the green **Code** button, then **Download ZIP**.
2. **Unzip.** Right-click the downloaded file, choose **Extract All…**, and pick a folder you can find again, for example `Documents`.
3. **Start.** In the unzipped folder, double-click **`Start ColorForge.bat`**.
   - If Windows says *"Windows protected your PC"*, click **More info**, then **Run anyway**. If it asks *"Do you want to run this file?"*, click **Run**. Windows asks this for every file downloaded from the internet.
   - **The first start installs ColorForge**: it downloads Python and the packages it needs (about 2 GB) into the ColorForge folder only, and takes 5 to 15 minutes. Keep the black window open. Nothing is installed elsewhere on your PC.
4. **Use it.** ColorForge opens in its own window. Open a raw photo (phone raw, camera raw or DNG; JPEG input is paused for now), choose a module at the top and a film or look, then export.

Every later start takes a few seconds. To stop ColorForge, close the black window. To remove it, delete the folder.

The app runs only on your PC, at http://127.0.0.1:8765. Nothing is uploaded. Raw sample files are not included, so open your own photos.

**For developers.**

`env\setup.bat` makes the Python 3.12 environment in `env\cf`. It uses the installed `py -3.12` if there is one; otherwise it downloads [uv](https://github.com/astral-sh/uv) 0.13.7 into `env\uv`, which installs Python 3.12 there. `env\run_colorforge.bat` starts the app; add `--no-browser` to start only the server. Tests: `env\cf\python.exe -m pytest tests -q` (some tests skip because research files and sample photos aren't published). How the app works, function by function: [docs/APP_SPEC.md](docs/APP_SPEC.md).

</details>

## Finished, and open to new hands

Version 2.0 is the author's final release. Anyone is welcome to continue it: fork it and build on it, under the same non-commercial licence. [docs/APP_SPEC.md](docs/APP_SPEC.md) maps how the app works, function by function, with measured speeds and a list of open work. See [CONTRIBUTING.md](CONTRIBUTING.md).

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

PyTorch, OpenVINO, NumPy, SciPy, OpenCV, Numba, colour-science, rawpy (LibRaw), lensfunpy (Lensfun), wgpu-py, Pillow, imagecodecs, tifffile and ExifRead. NegaForge is inspired by [spektrafilm](https://github.com/andreavolpato/spektrafilm) by Andrea Volpato: the code is our own, and part of the film data is adapted from its profiles (CC BY-SA 4.0). Three film cards use curves digitised by spectral_film_lut. See [NOTICE.md](NOTICE.md) for licences and all third-party credits.

## Licence

ColorForge's code, calibration, look data and trained model weights are under the [PolyForm Noncommercial License 1.0.0](LICENSE). It is published for research use; commercial use is not licensed. It is not for sale. The logo and gallery photos are by Huynh Ton Phuc, under the same licence. Third-party parts keep their own licences.

Film, brand and product names are trademarks of their owners and are used only to say which film is simulated. This project is not affiliated with, sponsored or endorsed by any film maker, software company or photographer. If something here is yours and should not be, please [open an issue](https://github.com/huynhtonphuc-git/ColorForge/issues): it will be corrected, credited or removed.
