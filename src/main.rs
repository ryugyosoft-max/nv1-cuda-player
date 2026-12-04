//! NV1 CUDA Player — native window (WebView2 via wry) + real-time CUDA wavetable synth.
//!
//!   NV1Player.exe [song.mid]
//!   NV1Player.exe --render    BANK song.mid out.wav [--reverb N] [--no-lfo] [--voices N]  (offline, whole song)
//!   NV1Player.exe --rt-render BANK song.mid out.wav [--sr 44100]                          (real-time engine, no device)
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![allow(non_snake_case)]
mod audio;
mod bank;
mod cuda;
mod engine;
mod midi;
mod rt;

use audio::Cmd;
use engine::{Engine, Opts};
use rt::{Params, SongData};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

static UI: &str = include_str!("../ui/index.html");
static DEMO: &[u8] = include_bytes!("../assets/demo.mid"); // original demo tune (CC0), always available
static GPU: OnceLock<Result<cuda::Gpu, String>> = OnceLock::new();

fn gpu() -> Result<&'static cuda::Gpu, String> {
    GPU.get_or_init(cuda::Gpu::new).as_ref().map_err(|e| e.clone())
}

struct BankDef { id: &'static str, label: &'static str, sub: &'static str, path: Option<PathBuf> }

const NV1_FILES: [&str; 3] = ["NVMIDILG.BNK", "NVMIDISM.BNK", "NVMIDISM-v2.0.BNK"];

/// Find `name` in `dir`, ignoring case (bank files come in every spelling).
fn find_ci(dir: &Path, name: &str) -> Option<PathBuf> {
    std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .find(|p| p.is_file() && p.file_name().is_some_and(|f| f.to_string_lossy().eq_ignore_ascii_case(name)))
}

/// The folder the NV1 banks are read from (they are not distributed with this program):
/// %NV1_BANKS%, else the first `nv1-banks` folder next to the exe or above it that holds a bank,
/// else `nv1-banks` next to the exe (created, with a note on what to put there).
fn banks_dir() -> PathBuf {
    if let Ok(d) = std::env::var("NV1_BANKS") { return PathBuf::from(d); }
    let exe = std::env::current_exe().unwrap_or_default();
    let home = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut first = None;
    for a in home.ancestors() {
        let d = a.join("nv1-banks");
        if d.is_dir() {
            if NV1_FILES.iter().any(|f| find_ci(&d, f).is_some()) { return d; }
            first.get_or_insert(d);
        }
    }
    first.unwrap_or_else(|| {
        let d = home.join("nv1-banks");
        let _ = std::fs::create_dir_all(&d);
        let _ = std::fs::write(d.join("README.txt"), BANKS_README);
        d
    })
}

const BANKS_README: &str = "Put the NVIDIA NV1 (Diamond Edge 3D) wavetable banks here:\r\n\r\n  NVMIDILG.BNK        NV1 Large (16-bit, 6 MB)\r\n  NVMIDISM.BNK        NV1 Small (8-bit, 1 MB)\r\n  NVMIDISM-v2.0.BNK   NV1 Small from driver v2.0 (optional, rename it to this)\r\n\r\nThey are part of NVIDIA's NV1 driver package and are not distributed with this\r\nprogram. Copy them from your own driver disk / installation. Banks that are\r\nmissing are shown greyed out in the player.\r\n";

fn bank_defs() -> Vec<BankDef> {
    let bd = banks_dir();
    let sysroot = std::env::var("SystemRoot").unwrap_or("C:\\Windows".into());
    let gm = Path::new(&sysroot).join("System32").join("drivers").join("gm.dls");
    vec![
        BankDef { id: "NVMIDILG.BNK", label: "NV1 Large", sub: "16-bit · 6.0 MB", path: find_ci(&bd, "NVMIDILG.BNK") },
        BankDef { id: "NVMIDISM.BNK", label: "NV1 Small", sub: "8-bit · 1.0 MB · v2.21 default", path: find_ci(&bd, "NVMIDISM.BNK") },
        BankDef { id: "NVMIDISM-v2.0.BNK", label: "NV1 Small v2.0", sub: "8-bit · 1.0 MB", path: find_ci(&bd, "NVMIDISM-v2.0.BNK") },
        BankDef { id: "gm.dls", label: "MS GS Wavetable", sub: "Roland GS · gm.dls · Windows", path: gm.is_file().then_some(gm) },
    ]
}

fn bank_path(id: &str) -> Option<String> {
    bank_defs().into_iter().find(|b| b.id == id).and_then(|b| b.path).map(|p| p.to_string_lossy().into_owned())
}

/// first bank that is actually present (NV1 Large preferred)
fn default_bank() -> Option<&'static str> {
    bank_defs().into_iter().find(|b| b.path.is_some()).map(|b| b.id)
}

struct App {
    tx: Mutex<Sender<Cmd>>,
    sh: Arc<audio::Shared>,
    song: Mutex<Option<Arc<SongData>>>,
}

fn song_json(s: &SongData) -> Value {
    let sends: Vec<Value> = s.ch.iter().map(|c| json!([c.rev.at(0.0), c.cho.at(0.0), c.vol.at(0.0)])).collect();
    json!({"name": s.name, "dur": s.dur(), "notes": s.notes_json(), "programs": s.programs(),
           "overview": s.overview(1600), "sends": sends})
}

fn set_song(app: &App, bytes: Vec<u8>, name: String) -> Result<Value, (u16, String)> {
    if bytes.len() < 4 || (&bytes[..4] != b"MThd" && &bytes[..4] != b"RIFF") {
        return Err((400, "MIDIファイルではありません".into()));
    }
    let bytes = if &bytes[..4] == b"RIFF" { // RMID: unwrap the embedded SMF
        match bytes.windows(4).position(|w| w == b"MThd") { Some(p) => bytes[p..].to_vec(), None => bytes }
    } else { bytes };
    let s = Arc::new(SongData::parse(&bytes, name).map_err(|e| (500, e))?);
    *app.song.lock().unwrap() = Some(s.clone());
    let _ = app.tx.lock().unwrap().send(Cmd::Song(s.clone()));
    Ok(song_json(&s))
}

fn info(app: &App) -> Result<Value, String> {
    let g = gpu()?;
    let (free, total) = g.mem_info();
    let banks: Vec<Value> = bank_defs().iter()
        .map(|b| json!({"id": b.id, "label": b.label, "sub": b.sub, "available": b.path.is_some()})).collect();
    let st = app.sh.status.lock().unwrap().clone();
    Ok(json!({"gpu": {"name": g.name, "vram_total": total as f64 / 1048576.0, "vram_free": free as f64 / 1048576.0,
                      "sms": g.sms, "cc": g.cc},
              "name": app.song.lock().unwrap().as_ref().map(|s| s.name.clone()),
              "banks": banks, "demo": true, "banks_dir": banks_dir().to_string_lossy(),
              "sr": st["sr"], "device": st["device"], "error": st["error"]}))
}

fn params_from(p: &Value) -> Params {
    Params {
        bank: p["bank"].as_str().unwrap_or("NVMIDILG.BNK").to_string(),
        reverb: p["reverb"].as_f64().unwrap_or(0.0) as i32,
        vib: p["vib"].as_f64().unwrap_or(15.0),
        lfo: p["lfo"].as_bool().unwrap_or(true),
        limit32: p["limit32"].as_bool().unwrap_or(true),
        mute: p["mute"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_default(),
        looped: p["loop"].as_bool().unwrap_or(false),
        chorus: p["chorus"].as_f64().unwrap_or(0.0) as i32,
        crunch: p["crunch"].as_f64().unwrap_or(0.0) as i32,
        warp: p["warp"].as_f64().unwrap_or(0.0),
        tempo: p["tempo"].as_f64().unwrap_or(100.0) / 100.0,
        ch_pan: arr16(&p["ch_pan"], 0.0).map(|x| x as i32),
        ch_rev: arr16(&p["ch_rev"], -1.0).map(|x| x as i32),
        ch_cho: arr16(&p["ch_cho"], -1.0).map(|x| x as i32),
        ch_vib: arr16(&p["ch_vib"], 0.0),
        ch_vol: arr16(&p["ch_vol"], -1.0).map(|x| x as i32),
    }
}

fn arr16(v: &Value, def: f64) -> [f64; 16] {
    let mut a = [def; 16];
    if let Some(x) = v.as_array() { for (i, e) in x.iter().take(16).enumerate() { a[i] = e.as_f64().unwrap_or(def); } }
    a
}

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let (mut out, mut i) = (vec![], 0);
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) { out.push(v); i += 3; continue; }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn handle(app: &App, mut rq: tiny_http::Request) {
    use tiny_http::{Header, Method, Response};
    let url = rq.url().split('?').next().unwrap_or("/").to_string();
    let method = rq.method().clone();
    let mut body = vec![];
    let _ = std::io::Read::read_to_end(rq.as_reader(), &mut body);
    let hdr = |k: &str, v: &str| Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap();
    let reply = |rq: tiny_http::Request, code: u16, data: Vec<u8>, ctype: &str| {
        let r = Response::from_data(data).with_status_code(code)
            .with_header(hdr("Content-Type", ctype)).with_header(hdr("Cache-Control", "no-store"));
        let _ = rq.respond(r);
    };
    let pj: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
    let send = |c: Cmd| { let _ = app.tx.lock().unwrap().send(c); };
    let res: Result<Value, (u16, String)> = match (&method, url.as_str()) {
        (Method::Get, "/") | (Method::Get, "/index.html") => {
            return reply(rq, 200, UI.as_bytes().to_vec(), "text/html; charset=utf-8");
        }
        (Method::Get, "/api/ping") => Ok(json!({"ok": true})),
        (Method::Get, "/api/info") => info(app).map_err(|e| (500, e)),
        (Method::Get, "/api/song") => match app.song.lock().unwrap().as_ref() {
            Some(s) => Ok(song_json(s)),
            None => Err((404, "no song".into())),
        },
        (Method::Get, "/api/state") => {
            let mut st = app.sh.status.lock().unwrap().clone();
            st["pos"] = json!(app.sh.pos_sec());
            Ok(st)
        }
        (Method::Get, "/api/scope") => {
            let v = app.sh.scope();
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            return reply(rq, 200, b, "application/octet-stream");
        }
        (Method::Post, "/api/load") => {
            let name = rq.headers().iter().find(|h| h.field.equiv("X-Filename"))
                .map(|h| pct_decode(h.value.as_str())).unwrap_or("song.mid".into());
            let name = Path::new(&name).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or(name);
            set_song(app, body, name)
        }
        (Method::Post, "/api/demo") => set_song(app, DEMO.to_vec(), "nv1-demo.mid".into()),
        (Method::Post, "/api/transport") => {
            let t = pj["t"].as_f64();
            match pj["cmd"].as_str().unwrap_or("") {
                "play" => send(Cmd::Play(t)),
                "pause" => send(Cmd::Pause),
                "stop" => send(Cmd::Stop),
                "seek" => send(Cmd::Seek(t.unwrap_or(0.0))),
                _ => {}
            }
            Ok(json!({"ok": true}))
        }
        (Method::Post, "/api/params") => {
            let (rtx, rrx) = std::sync::mpsc::channel();
            send(Cmd::Params(params_from(&pj), Box::new(|id: &str| bank_path(id)), rtx));
            match rrx.recv_timeout(std::time::Duration::from_secs(20)) {
                Ok(Ok(v)) => Ok(v),
                Ok(Err(e)) => Err((500, e)),
                Err(_) => Err((500, "audio engine not responding".into())),
            }
        }
        _ => Err((404, "not found".into())),
    };
    match res {
        Ok(v) => reply(rq, 200, v.to_string().into_bytes(), "application/json"),
        Err((code, e)) => reply(rq, code, json!({"error": e}).to_string().into_bytes(), "application/json"),
    }
}

fn flag(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned()
}

fn cli_render(args: &[String]) -> Result<(), String> {
    let o = Opts {
        reverb: flag(args, "--reverb").map(|s| s.parse().unwrap()).unwrap_or(0),
        lfo: !args.iter().any(|a| a == "--no-lfo"),
        vib_cents: flag(args, "--vib-cents").map(|s| s.parse().unwrap()).unwrap_or(15.0),
        voice_limit: flag(args, "--voices").map(|s| s.parse().unwrap()).unwrap_or(32),
        mute: solo_mute(args),
    };
    let g = gpu()?;
    let eng = Engine::new(g, &args[0])?;
    let midi = std::fs::read(&args[1]).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let r = eng.render(g, &midi, &o)?;
    let tr = t.elapsed().as_secs_f64();
    std::fs::write(&args[2], engine::to_wav(&r.out)).map_err(|e| e.to_string())?;
    println!("gpu {} | {:.1} MB VRAM | render {:.3}s | {}", g.name, eng.wt_mb, tr, r.stats);
    Ok(())
}

fn solo_mute(args: &[String]) -> HashSet<usize> {
    match flag(args, "--solo").and_then(|s| s.parse::<usize>().ok()) {
        Some(c) => (0..16).filter(|&x| x != c).collect(),
        None => HashSet::new(),
    }
}

/// Drive the real-time synth without a sound card (for verification).
fn cli_rt_render(args: &[String]) -> Result<(), String> {
    let sr: f64 = flag(args, "--sr").map(|s| s.parse().unwrap()).unwrap_or(44100.0);
    let g = gpu()?;
    let mut syn = rt::Synth::new(g, sr)?;
    syn.params.reverb = flag(args, "--reverb").map(|s| s.parse().unwrap()).unwrap_or(0);
    syn.params.lfo = !args.iter().any(|a| a == "--no-lfo");
    let fl = |k: &str, d: f64| flag(args, k).map(|s| s.parse().unwrap()).unwrap_or(d);
    syn.params.warp = fl("--warp", 0.0);
    syn.params.chorus = fl("--chorus", 0.0) as i32;
    syn.params.crunch = fl("--crunch", 0.0) as i32;
    syn.set_tempo(fl("--tempo", 100.0) / 100.0);
    if let Some(js) = flag(args, "--params") { // full UI parameter set as JSON
        let mut p = params_from(&serde_json::from_str(&js).map_err(|e| e.to_string())?);
        p.bank = syn.params.bank.clone();
        syn.set_tempo(p.tempo);
        syn.params = p;
    }
    syn.params.mute = solo_mute(args);
    syn.load_bank(&args[0], &args[0])?;
    let midi = std::fs::read(&args[1]).map_err(|e| e.to_string())?;
    syn.set_song(Arc::new(SongData::parse(&midi, "x".into())?));
    let t = Instant::now();
    let mut out: Vec<f32> = vec![];
    let mut blocks = 0;
    while !syn.finished() { out.extend(syn.render_block()?); blocks += 1; }
    let el = t.elapsed().as_secs_f64();
    let b = engine::to_wav(&out);
    let mut b = b;
    b[24..28].copy_from_slice(&(sr as u32).to_le_bytes());
    b[28..32].copy_from_slice(&((sr as u32) * 4).to_le_bytes());
    std::fs::write(&args[2], b).map_err(|e| e.to_string())?;
    println!("rt: {blocks} blocks of {} | {:.1}s audio in {:.2}s | kernel {:.0}us/block proc {:.0}us/block | upload {:.2}ms | peak {} stolen {}",
             rt::BLOCK, out.len() as f64 / 2.0 / sr, el, syn.stats.kernel_us, syn.stats.proc_us, syn.upload_ms, syn.peak, syn.stolen);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(|s| s.as_str());
    if mode == Some("--render") || mode == Some("--rt-render") {
        let r = if mode == Some("--render") { cli_render(&args[1..]) } else { cli_rt_render(&args[1..]) };
        if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
        return;
    }
    let g = match gpu() { Ok(g) => g, Err(e) => { eprintln!("{e}"); std::process::exit(1) } };
    let (tx, sh) = audio::start(g);
    let app = Arc::new(App { tx: Mutex::new(tx), sh, song: Mutex::new(None) });
    // load the default bank into the VRAM slot right away
    { let (rtx, _rrx) = std::sync::mpsc::channel();
      let _ = app.tx.lock().unwrap().send(Cmd::Params(Params { bank: default_bank().unwrap_or("NVMIDILG.BNK").into(), ..Params::default() },
                                                         Box::new(|id: &str| bank_path(id)), rtx)); }
    if let Some(p) = args.iter().find(|a| !a.starts_with("--") && Path::new(a).is_file()) {
        if let Ok(b) = std::fs::read(p) {
            let name = Path::new(p).file_name().unwrap().to_string_lossy().into_owned();
            let _ = set_song(&app, b, name);
        }
    }
    let server = Arc::new(tiny_http::Server::http("127.0.0.1:0").expect("http server"));
    let port = server.server_addr().to_ip().unwrap().port();
    { let (app, server) = (app.clone(), server.clone());
      std::thread::spawn(move || for rq in server.incoming_requests() {
          let app = app.clone();
          std::thread::spawn(move || handle(&app, rq));
      }); }
    if args.iter().any(|a| a == "--serve") {
        println!("http://127.0.0.1:{port}/");
        loop { std::thread::park(); }
    }
    run_window(port);
}

fn run_window(port: u16) {
    use tao::{dpi::LogicalSize, event::{Event, WindowEvent}, event_loop::{ControlFlow, EventLoop}, window::WindowBuilder};
    use wry::{WebContext, WebViewBuilder, WebViewBuilderExtWindows};
    let el = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("NV1 · CUDA Wavetable Player")
        .with_inner_size(LogicalSize::new(1440.0, 920.0))
        .with_min_inner_size(LogicalSize::new(960.0, 640.0))
        .build(&el).expect("window");
    let data = std::env::var("LOCALAPPDATA").map(|d| PathBuf::from(d).join("NV1Player").join("webview2")).ok();
    let mut ctx = WebContext::new(data);
    let _wv = WebViewBuilder::new_with_web_context(&mut ctx)
        .with_url(format!("http://127.0.0.1:{port}/"))
        .with_background_color((5, 7, 10, 255))
        .with_autoplay(true)
        .with_browser_accelerator_keys(false) // no Ctrl+F / Ctrl+P / F5 etc.
        .with_default_context_menus(false)    // no Edge right-click menu
        .with_general_autofill_enabled(false)
        .with_new_window_req_handler(|_, _| wry::NewWindowResponse::Deny)
        .build(&window).expect("webview");
    el.run(move |ev, _, cf| {
        *cf = ControlFlow::Wait;
        if let Event::WindowEvent { event: WindowEvent::CloseRequested, .. } = ev {
            *cf = ControlFlow::Exit;
            std::process::exit(0);
        }
    });
}
