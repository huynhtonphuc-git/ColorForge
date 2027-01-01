//! ColorForge: the window around the page, and the engines behind it.
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]
mod chrome;
mod cine;
mod files;
mod nega;
mod rev;
mod server;

use std::path::PathBuf;
use std::sync::mpsc::Sender;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};

/// The file dialog has to open on the window's own thread, so the server asks for it here.
pub struct Browse(pub Sender<Option<PathBuf>>);

fn pick() -> Option<PathBuf> {
    let upper: Vec<String> = cf_raw::RAW_EXT.iter().map(|e| e.to_uppercase()).collect();
    let all: Vec<&str> = cf_raw::RAW_EXT.iter().copied().chain(upper.iter().map(String::as_str)).collect();
    rfd::FileDialog::new().set_title("Open a photo").add_filter("Raw photos", &all).pick_file()
}

/// A Mac app gets its shortcuts (quit, hide, copy, paste) from its menu bar.
#[cfg(target_os = "macos")]
fn menu() -> Result<muda::Menu, muda::Error> {
    use muda::{Menu, PredefinedMenuItem as P, Submenu};
    let app = Submenu::with_items("ColorForge", true, &[&P::about(None, None), &P::separator(), &P::hide(None), &P::hide_others(None), &P::separator(), &P::quit(None)])?;
    let edit = Submenu::with_items("Edit", true, &[&P::undo(None), &P::redo(None), &P::separator(), &P::cut(None), &P::copy(None), &P::paste(None), &P::select_all(None)])?;
    let window = Submenu::with_items("Window", true, &[&P::minimize(None), &P::fullscreen(None), &P::close_window(None)])?;
    let m = Menu::with_items(&[&app, &edit, &window])?;
    m.init_for_nsapp();
    Ok(m)
}

/// Film data and models: beside the program, inside the Mac app, or in the source tree.
fn data_dir() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().unwrap_or_default();
    let near = exe.parent().map(PathBuf::from).unwrap_or_default();
    let places = [std::env::var_os("COLORFORGE_DATA").map(PathBuf::from), Some(near.join("data")), Some(near.join("../Resources/data")), Some(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data")))];
    places.into_iter().flatten().find(|p| p.join("chromeforge/cards.json").is_file()).ok_or_else(|| "The ColorForge data folder is missing. Please install the app again.".into())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1));
    let windowed = !args.iter().any(|a| a == "--no-window");
    let port: u16 = value("--port").and_then(|p| p.parse().ok()).unwrap_or(0);
    let fail = |e: String| -> ! {
        eprintln!("{e}");
        if windowed { rfd::MessageDialog::new().set_title("ColorForge").set_description(&e).set_level(rfd::MessageLevel::Error).show(); }
        std::process::exit(1)
    };
    let data = data_dir().unwrap_or_else(|e| fail(e));
    if !windowed {
        let (url, server) = server::start(data, port, Box::new(pick)).unwrap_or_else(|e| fail(e));
        println!("ColorForge running at {url}");
        server.join().ok();
        return;
    }
    let events = EventLoopBuilder::<Browse>::with_user_event().build();
    let ask = std::sync::Mutex::new(events.create_proxy());
    let browse = move || {
        let (tx, rx) = std::sync::mpsc::channel();
        ask.lock().unwrap().send_event(Browse(tx)).ok()?;
        rx.recv().ok().flatten()
    };
    let (url, _server) = server::start(data, port, Box::new(browse)).unwrap_or_else(|e| fail(e));
    let icon = image::load_from_memory(server::ICON).ok().and_then(|i| { let i = i.to_rgba8(); let (w, h) = i.dimensions(); tao::window::Icon::from_rgba(i.into_raw(), w, h).ok() });
    let window = tao::window::WindowBuilder::new().with_title("ColorForge").with_window_icon(icon).with_inner_size(tao::dpi::LogicalSize::new(1600.0, 1000.0)).with_min_inner_size(tao::dpi::LogicalSize::new(980.0, 640.0)).build(&events).unwrap_or_else(|e| fail(e.to_string()));
    // the browser part keeps its files in the user's own folder: the program's folder may be read-only
    let mut context = wry::WebContext::new(dirs::data_local_dir().map(|d| d.join("ColorForge").join("webview")));
    let view = wry::WebViewBuilder::new_with_web_context(&mut context).with_url(&url).with_background_color((13, 12, 11, 255));
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let view = view.build(&window);
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let view = { use tao::platform::unix::WindowExtUnix; use wry::WebViewBuilderExtUnix; view.build_gtk(window.default_vbox().unwrap()) };
    #[cfg(target_os = "macos")]
    let _menu = menu().map_err(|e| eprintln!("no menu bar: {e}")).ok();
    let _view = view.unwrap_or_else(|e| fail(format!("The window could not be opened: {e}. On Windows, ColorForge needs Microsoft Edge WebView2.")));
    events.run(move |event, _, flow| {
        *flow = ControlFlow::Wait;
        let _keep = (&window, &_view);
        match event {
            Event::UserEvent(Browse(reply)) => { reply.send(pick()).ok(); }
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => *flow = ControlFlow::Exit,
            _ => {}
        }
    })
}
