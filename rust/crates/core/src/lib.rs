//! ColorForge shared core: image buffers and the numeric steps every module uses.
pub mod cfb;
pub mod color;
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
