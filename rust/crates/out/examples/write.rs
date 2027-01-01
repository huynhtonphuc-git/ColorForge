//! Writes every format from one developed film record: write <golden chrome .cfb> <folder>. Checked by rust/tools/check_out.py.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = cf_core::cfb::Cfb::open(&a[1]).unwrap();
    let (sdr, hdr) = (g.img("dev_lightbox").unwrap(), g.img("dev_hdr").unwrap());
    let save = |n: &str, b: Vec<u8>| std::fs::write(std::path::Path::new(&a[2]).join(n), b).unwrap();
    save("a.jpg", cf_out::jpeg(&sdr, 96, Some(cf_out::p3_icc())).unwrap());
    save("b.jpg", cf_out::jpeg(&sdr, 90, None).unwrap());
    save("a.jxl", cf_out::jxl(&sdr).unwrap());
    save("a_hdr.jpg", cf_out::hdr_jpeg(&sdr, &hdr, 95).unwrap());
    save("a.dng", cf_out::linear_dng(&hdr, "ChromeForge Kodachrome 64"));
    save("a.icc", cf_out::p3_icc().to_vec());
    if let Some(n) = a.get(3) {
        // speed at full size
        let n: usize = n.parse().unwrap();
        let big = cf_core::Img { h: sdr.h * n, w: sdr.w * n, c: 3, d: (0..sdr.h * n * sdr.w * n * 3).map(|i| { let (y, r) = (i / (sdr.w * n * 3), i % (sdr.w * n * 3)); sdr.at(y % sdr.h, r / 3 % sdr.w, r % 3) }).collect() };
        for (n, f) in [("jpeg", Box::new(|| cf_out::jpeg(&big, 96, None).unwrap().len()) as Box<dyn Fn() -> usize>), ("jxl", Box::new(|| cf_out::jxl(&big).unwrap().len())), ("hdr", Box::new(|| cf_out::hdr_jpeg(&big, &big, 95).unwrap().len())), ("dng", Box::new(|| cf_out::linear_dng(&big, "x").len()))] {
            let t = std::time::Instant::now();
            let b = f();
            println!("{n}: {:.1} MP in {:.2?}, {:.1} MB", (big.h * big.w) as f64 / 1e6, t.elapsed(), b as f64 / 1e6);
        }
    }
}
