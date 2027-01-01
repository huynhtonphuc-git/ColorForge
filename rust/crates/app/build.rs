fn main() {
    // the program's icon and name in Windows
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let icon = "../../../assets/colorforge.ico";
        println!("cargo:rerun-if-changed={icon}");
        let mut r = winresource::WindowsResource::new();
        r.set_icon(icon).set("ProductName", "ColorForge").set("FileDescription", "ColorForge");
        r.compile().expect("the program icon could not be added");
    }
}
