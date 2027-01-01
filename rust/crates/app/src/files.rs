//! The film strip: which photos it lists, and their small pictures.
use rawler::decoders::RawDecodeParams;
use rawler::rawsource::RawSource;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const THUMBS_MAX: usize = 600;

pub fn is_raw(p: &Path) -> bool {
    p.extension().is_some_and(|e| cf_raw::RAW_EXT.contains(&e.to_string_lossy().to_lowercase().as_str()))
}

fn raws(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map(|d| d.flatten().map(|e| e.path()).filter(|p| is_raw(p) && p.is_file()).collect()).unwrap_or_default();
    v.sort();
    v
}

type Thumb = Option<Arc<Vec<u8>>>;

#[derive(Default)]
pub struct Files {
    added: Mutex<Vec<PathBuf>>,
    /// folder of the photo opened last
    folder: Mutex<Option<PathBuf>>,
    thumbs: Mutex<(HashMap<PathBuf, Thumb>, VecDeque<PathBuf>)>,
}

impl Files {
    pub fn add(&self, p: &Path) {
        let mut a = self.added.lock().unwrap();
        a.retain(|q| q != p);
        a.insert(0, p.into());
    }

    pub fn opened(&self, p: &Path, inbox: &Path) {
        if let Some(d) = p.parent().filter(|d| *d != inbox) {
            *self.folder.lock().unwrap() = Some(d.into());
        }
    }

    /// near: a photo whose folder comes first. samples: the source tree's photos, when running from there.
    pub fn list(&self, near: Option<&Path>, scans: bool, samples: Option<&Path>) -> Value {
        let (mut out, mut seen) = (vec![], HashSet::new());
        let mut put = |p: PathBuf, group: &str| {
            if seen.insert(p.clone()) {
                if let Ok(m) = p.metadata() {
                    out.push(json!({"path": p.to_string_lossy(), "name": p.file_name().map(|n| n.to_string_lossy()), "group": group, "mb": (m.len() as f64 / 1e5).round() / 10.0}));
                }
            }
        };
        if let Some(d) = near.and_then(Path::parent) { raws(d).into_iter().for_each(|p| put(p, "This roll")) }
        self.added.lock().unwrap().iter().for_each(|p| put(p.clone(), "Added"));
        if !scans {
            if let Some(d) = &*self.folder.lock().unwrap() { raws(d).into_iter().for_each(|p| put(p, "This folder")) }
            if let Some(s) = samples {
                raws(s).into_iter().rev().for_each(|p| put(p, "Your photos"));
                raws(&s.join("test_formats").join("raw")).into_iter().for_each(|p| put(p, "Cameras and phones"));
            }
        }
        json!(out)
    }

    pub fn thumb(&self, p: &Path) -> Thumb {
        if let Some(t) = self.thumbs.lock().unwrap().0.get(p) {
            return t.clone();
        }
        // some broken files make a decoder panic: they just get no picture
        let t = std::panic::catch_unwind(|| embedded(p)).ok().flatten().map(Arc::new);
        let mut m = self.thumbs.lock().unwrap();
        if m.0.insert(p.into(), t.clone()).is_none() { m.1.push_back(p.into()) }
        while m.1.len() > THUMBS_MAX {
            let old = m.1.pop_front().unwrap();
            m.0.remove(&old);
        }
        t
    }
}

fn by_rawler(src: &RawSource) -> Option<(image::RgbImage, u32)> {
    let prm = RawDecodeParams::default();
    let dec = rawler::get_decoder(src).ok()?;
    let pic = dec.thumbnail_image(src, &prm).ok().flatten().or_else(|| dec.preview_image(src, &prm).ok().flatten()).or_else(|| dec.full_image(src, &prm).ok().flatten())?.to_rgb8();
    Some((pic, dec.raw_metadata(src, &prm).ok().and_then(|m| m.exif.orientation).unwrap_or(1) as u32))
}

fn embedded(p: &Path) -> Option<Vec<u8>> {
    use image::imageops::{rotate180, rotate270, rotate90, thumbnail};
    let src = RawSource::new(p).ok()?;
    let (pic, turn) = by_rawler(&src).or_else(|| {
        let (b, turn) = cf_raw::dng_preview(src.buf())?;
        Some((image::load_from_memory_with_format(b, image::ImageFormat::Jpeg).ok()?.to_rgb8(), turn))
    })?;
    // some previews are stored upright already
    let wide = pic.width() >= pic.height();
    let pic = match turn { 3 => rotate180(&pic), 6 if wide => rotate90(&pic), 8 if wide => rotate270(&pic), _ => pic };
    let w = (pic.width() as f64 * 150.0 / pic.height() as f64).round().max(1.0) as u32;
    let small = thumbnail(&pic, w, 150);
    let mut out = vec![];
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 80).encode_image(&small).ok()?;
    Some(out)
}
