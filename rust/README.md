# ColorForge 2.0, in Rust

The same ColorForge, rewritten as one native program for Windows (64-bit Intel and AMD) and macOS (Apple silicon). No Python, no setup.

All four modules work: ChromeForge, NegaForge, ReversalForge and CineForge.

Research use only, under the [PolyForm Noncommercial License 1.0.0](../LICENSE). Third-party parts: [NOTICE.md](NOTICE.md).

## Start it

- **Windows:** unpack the zip and start `ColorForge.exe`. Windows may warn that the publisher is unknown: *More info*, then *Run anyway*. It needs Microsoft Edge WebView2, which Windows 11 already has.
- **macOS:** open the dmg and drag ColorForge to Applications. The app has no paid Apple certificate, so the first start is blocked: open *System Settings, Privacy & Security* and choose *Open Anyway*.

Exports go to `Pictures/ColorForge`.

## What differs from the Python version

Every stage was compared with the Python version; film colour, tone and sharpness agree. These differ on purpose:

- **Exposure of some camera raws.** The Rust version uses the level where each sensor really clips. Python often used the largest number the file could hold, so those photos came in darker.
- **Demosaic.** The step that gives every pixel its three colours is new (Zhang and Wu 2005, on square roots of white-balanced light). On eight photos with a known true picture its error is 4.8 dB lower than the former method's, about 40 % less, with far fewer purple and green fringes on fine lines. The sensor's own values are kept exactly. Lens correction now uses exact positions instead of 1/32 pixel steps.
- **White balance, lens data and picture size** come from a newer raw reader and lens database, so more cameras and lenses are recognised. Empty edge columns of some sensors are cut off.
- **"Before" picture.** Python applied the screen's brightness curve twice, which made it look washed out. The Rust version applies it once.
- **ChromeForge's grain** has the same strength and size, but a different random pattern. NegaForge's is the same grain for grain.
- **ReversalForge** reads a roll once, several files at a time, and keeps what it learnt in your user cache folder. It was compared with Python on artificial scans made from real film densities.
- **CineForge** is about twice as fast, its two vision models come with the download, and it offers more (see below). A second render of a look gets a number at the end of its name, not the time.
- **Previews** keep full colour resolution; Python stored their colour at half size.
- **Sensors with a 4 x 4 colour filter** that the camera did not rearrange are refused with a message.
- Rendering runs on the processor (all cores); no graphics card is used.

## New in CineForge

- **New looks.** *Recommended* is brighter, keeps its highlights and has skin of its own hue. The looks beside it differ from it by rule, and black and white is one of them. *First looks* brings back the former set, *All ideas* shows every look without a fault.
- **18 controls that work on the light of the scene**, before the picture is made for the screen, so highlights the camera recorded come back. Among them: amount of the look, background apart, colour density, skin, matte blacks, and colour filters for black and white.
- **Two lights.** In a photo with a warm and a cool light, each can be made brighter, dimmer or another colour on its own.
- **Your own looks.** Keep a look with its controls, or measure one in a picture you like; both are solved again for the light of every photo.
- **Sets.** Mark photos in the strip and render one look on all of them, each solved on its own light.
- **More file types.** HDR JPEG with a gain map, wide colour (Display P3) TIFF and JPEG XL, and a colour table (.cube) for other editors.

No blur, glow, vignette or AI-made pixels: the models only measure the scene.

## Build it

Install [Rust](https://rustup.rs), then in this folder:

```
bash packaging/models.sh
cargo run --release -p colorforge
```

The first line fetches CineForge's two vision models (224 MB); without them CineForge works, but has no depth look and does not match film colours to the scene.

`cargo test --release` checks the arithmetic; tests that need private sample photos skip themselves. `packaging/package.sh` makes the zip or dmg.

## Layout

| Folder | What |
|---|---|
| `crates/core` | images, resizing, blur, colour spaces, the `.cfb` data format |
| `crates/raw` | any raw file to one scene-linear picture: noise, demosaic, lens, phone blur |
| `crates/chrome` | ChromeForge: film physics, grain, views, grading |
| `crates/nega` | NegaForge: negative film, darkroom paper, printer lights, grading |
| `crates/rev` | ReversalForge: reading a roll, framing, dust, film model, positive |
| `crates/cine` | CineForge: scene measurement, vision models, looks, critic, grading |
| `crates/out` | JPEG, PNG, TIFF, HDR JPEG, JPEG XL, linear DNG |
| `crates/app` | the window and local server; the page is `../src/colorforge_app` |
| `data` | film data and noise model, made from the Python version by `tools/bake_*.py` |
| `tools` | data baking and comparisons with the Python version |
