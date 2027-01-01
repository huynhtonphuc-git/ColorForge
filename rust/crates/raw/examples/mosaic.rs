//! Writes the unpacked mosaic as 32-bit floats: mosaic <raw file> <out>. Prints its size.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = rawler::rawsource::RawSource::new(std::path::Path::new(&a[1])).unwrap();
    let r = rawler::decode(&src, &Default::default()).unwrap();
    println!("{} {} {:?} {:?}", r.width, r.height, r.active_area, r.whitelevel);
    std::fs::write(&a[2], r.data.as_f32().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
