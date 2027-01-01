# ColorForge 3, in Rust

The same ColorForge, rewritten as one native program for Windows (64-bit Intel and AMD) and macOS (Apple silicon). No Python, no setup.

All four modules work: ChromeForge, NegaForge, ReversalForge and CineForge.

Research use only, under the [PolyForm Noncommercial License 1.0.0](../LICENSE). Third-party parts: [NOTICE.md](NOTICE.md).

## Start it

- **Windows:** unpack the zip and start `ColorForge.exe`. Windows may warn that the publisher is unknown: *More info*, then *Run anyway*. It needs Microsoft Edge WebView2, which Windows 11 already has.
- **macOS:** open the dmg and drag ColorForge to Applications. The app has no paid Apple certificate, so the first start is blocked: open *System Settings, Privacy & Security* and choose *Open Anyway*.

Exports go to `Pictures/ColorForge`.

## What differs from 2.0

Every stage was compared with the Python version; film colour, tone and sharpness agree. These differ on purpose:

- **Exposure of some camera raws.** 3.0 uses the level where each sensor really clips. 2.0 often used the largest number the file could hold, so those photos came in darker.
- **White balance, lens data and picture size** come from a newer raw reader and lens database, so more cameras and lenses are recognised. Empty edge columns of some sensors are cut off.
- **"Before" picture.** 2.0 applied the screen's brightness curve twice, which made it look washed out. 3.0 applies it once.
- **ChromeForge's grain** has the same strength and size, but a different random pattern. NegaForge's is the same grain for grain.
- **ReversalForge** reads a roll once, several files at a time, and keeps what it learnt in your user cache folder. It was compared with 2.0 on artificial scans made from real film densities.
- **CineForge** is about twice as fast, and its two vision models come with the download. A second render of a look gets a number at the end of its name, not the time.
- **Previews** keep full colour resolution; 2.0 stored their colour at half size.
- **Sensors with a 4 x 4 colour filter** that the camera did not rearrange are refused with a message.
- Rendering runs on the processor (all cores); no graphics card is used.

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
