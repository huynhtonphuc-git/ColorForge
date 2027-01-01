//! Where the time goes (Windows): looks at every thread a few hundred times a second. Each look is shared among the threads that are at work,
//! so code that runs alone weighs as much as it delays the result. Set CF_SAMPLE to a file; tools/hot.py turns the addresses into names.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[link(name = "kernel32")]
extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, process: u32) -> isize;
    fn Thread32First(h: isize, e: *mut [u32; 7]) -> i32;
    fn Thread32Next(h: isize, e: *mut [u32; 7]) -> i32;
    fn OpenThread(access: u32, inherit: i32, id: u32) -> isize;
    fn CloseHandle(h: isize) -> i32;
    fn SuspendThread(h: isize) -> u32;
    fn ResumeThread(h: isize) -> u32;
    fn GetThreadContext(h: isize, c: *mut Context) -> i32;
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentProcessId() -> u32;
    fn GetModuleHandleA(name: *const u8) -> isize;
}

#[link(name = "dbghelp")]
extern "system" {
    fn SymInitialize(process: isize, path: *const u8, all: i32) -> i32;
    fn SymFromAddr(process: isize, at: u64, off: *mut u64, s: *mut Symbol) -> i32;
}

/// SYMBOL_INFO with room for a name.
#[repr(C)]
struct Symbol { size: u32, _a: [u32; 18], len: u32, max: u32, name: [u8; 256] }

/// The function of another library that address `at` of this process lies in.
fn named(at: i64) -> String {
    let mut s = Symbol { size: 88, _a: [0; 18], len: 0, max: 255, name: [0; 256] };
    // SAFETY: the structure has the layout dbghelp asks for; -1 is this process
    let ok = unsafe { SymFromAddr(-1, at as u64, &mut 0, &mut s) };
    if ok == 0 { "?".into() } else { String::from_utf8_lossy(&s.name[..s.len.min(255) as usize]).into_owned() }
}

/// The processor state Windows fills in; Rip lies at byte 248, the flags at 48.
#[repr(C, align(16))]
struct Context([u64; 154]);

pub struct Sampler {
    stop: Arc<AtomicBool>,
    pub lap: Arc<AtomicUsize>,
    found: Arc<Mutex<BTreeMap<(usize, i64), f64>>>,
    path: String,
}

fn threads(own: u32) -> Vec<isize> {
    let mut o = vec![];
    // SAFETY: plain calls of the documented interface; the entry's first field is its size
    unsafe {
        let s = CreateToolhelp32Snapshot(4, 0);
        let mut e = [0u32; 7];
        e[0] = 28;
        let (me, mut more) = (GetCurrentProcessId(), Thread32First(s, &mut e));
        while more != 0 {
            if e[3] == me && e[2] != own { let h = OpenThread(0x1a, 0, e[2]); if h != 0 { o.push(h) } }
            more = Thread32Next(s, &mut e);
        }
        CloseHandle(s);
    }
    o
}

impl Sampler {
    pub fn start() -> Option<Sampler> {
        let path = std::env::var("CF_SAMPLE").ok()?;
        let s = Sampler { stop: Default::default(), lap: Default::default(), found: Default::default(), path };
        let (stop, lap, found) = (s.stop.clone(), s.lap.clone(), s.found.clone());
        std::thread::spawn(move || {
            // SAFETY: as above; nothing is allocated while a thread is suspended, because it may hold the allocator's lock
            unsafe {
                let base = GetModuleHandleA(std::ptr::null());
                let idle = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                let (mut list, mut tick, mut c) = (vec![], 0usize, Context([0; 154]));
                let mut at: Vec<i64> = Vec::with_capacity(256);
                while !stop.load(Ordering::Relaxed) {
                    if tick % 64 == 0 { list.drain(..).for_each(|h| { CloseHandle(h); }); list = threads(GetCurrentThreadId()) }
                    tick += 1;
                    at.clear();
                    for h in list.iter().take(256) {
                        c.0[6] = 0x100001;
                        if SuspendThread(*h) == u32::MAX { continue }
                        let ok = GetThreadContext(*h, &mut c);
                        ResumeThread(*h);
                        let ip = c.0[31] as i64;
                        if ok != 0 && !(ip >= idle as i64 && ip < idle as i64 + 0x300000) { at.push(ip - base as i64) }
                    }
                    let (mut m, l) = (found.lock().unwrap(), lap.load(Ordering::Relaxed));
                    if at.is_empty() { *m.entry((l, -1)).or_default() += 1.0 }
                    at.iter().for_each(|a| *m.entry((l, *a)).or_default() += 1.0 / at.len() as f64);
                    drop(m);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
        });
        Some(s)
    }

    pub fn finish(self, laps: &[(String, f64)]) {
        self.stop.store(true, Ordering::Relaxed);
        let m = self.found.lock().unwrap();
        let t: String = laps.iter().enumerate().map(|(i, l)| format!("lap {i} {} {}\n", l.1, l.0)).chain(m.iter().map(|((l, a), n)| format!("{l} {a} {n}\n"))).collect();
        // SAFETY: documented calls
        let base = unsafe { SymInitialize(-1, std::ptr::null(), 1); GetModuleHandleA(std::ptr::null()) } as i64;
        let far: std::collections::BTreeSet<i64> = m.keys().map(|k| k.1).filter(|a| !(-1..1 << 30).contains(a)).collect();
        let t = t + &far.iter().map(|a| format!("name {a} {}\n", named(a + base))).collect::<String>();
        std::fs::write(&self.path, t).expect("the samples could not be saved");
    }
}
