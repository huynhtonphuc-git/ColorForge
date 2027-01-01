//! ColorForge shared core: image buffers and the numeric steps every module uses.
pub mod cfb;
pub mod color;
pub mod conv;
pub mod fast;
pub mod fft;
pub mod grain;
pub mod grade;
pub mod morph;
pub mod solve;
pub mod table;
pub mod wheels;
pub mod img;
pub mod ops;
pub mod rng;
pub use img::Img;

/// Writes a file whole or not at all: first under another name beside it, so that a full disk or a crash never leaves half a picture.
pub fn save(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    let part = path.with_file_name(name);
    let done = std::fs::write(&part, bytes).and_then(|_| std::fs::rename(&part, path));
    if done.is_err() { let _ = std::fs::remove_file(&part); }
    done
}
