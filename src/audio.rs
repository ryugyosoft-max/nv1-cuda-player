//! Audio thread: owns the real-time Synth and the WASAPI output stream (cpal).
//! The synth renders 512-frame blocks a few blocks ahead of the sound card;
//! pause/stop/seek fade the queued audio out in 5 ms and drop it, so no note
//! is ever left hanging.
use crate::cuda::Gpu;
use crate::rt::{Params, SongData, Synth, BLOCK};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::*};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub enum Cmd {
    Song(Arc<SongData>),
    Play(Option<f64>),
    Pause,
    Stop,
    Seek(f64),
    Params(Params, Box<dyn Fn(&str) -> Option<String> + Send>, Sender<Result<Value, String>>),
}

struct Blk { d: Vec<f32>, rd: usize, frame: f64, rate: f64, epoch: u64 }

const SCOPE: usize = 4096;

pub struct Shared {
    ring: Mutex<VecDeque<Blk>>,
    cut_gen: AtomicU64,
    pos: AtomicI64,
    scope: Mutex<(Vec<f32>, usize)>,
    pub status: Mutex<Value>,
    pub sr: Mutex<f64>,
}

impl Shared {
    pub fn pos_sec(&self) -> f64 { self.pos.load(Relaxed) as f64 / *self.sr.lock().unwrap() }
    pub fn scope(&self) -> Vec<f32> {
        let s = self.scope.lock().unwrap();
        let (b, w) = (&s.0, s.1);
        (0..SCOPE).map(|i| b[(w + i) % SCOPE]).collect()
    }
}

pub fn start(gpu: &'static Gpu) -> (Sender<Cmd>, Arc<Shared>) {
    let (tx, rx) = channel();
    let sh = Arc::new(Shared {
        ring: Mutex::new(VecDeque::new()), cut_gen: AtomicU64::new(0), pos: AtomicI64::new(0),
        scope: Mutex::new((vec![0.0; SCOPE], 0)), status: Mutex::new(json!({})), sr: Mutex::new(44100.0),
    });
    let sh2 = sh.clone();
    std::thread::spawn(move || {
        if let Err(e) = run(gpu, rx, sh2.clone()) {
            *sh2.status.lock().unwrap() = json!({"error": e});
        }
    });
    (tx, sh)
}

fn build<T: SizedSample + FromSample<f32>>(dev: &cpal::Device, cfg: cpal::StreamConfig, sh: Arc<Shared>)
    -> Result<cpal::Stream, String> {
    let ch = cfg.channels as usize;
    let fade_n = (0.005 * cfg.sample_rate as f64) as usize;
    let (mut faded_epoch, mut fl) = (0u64, 0usize);
    dev.build_output_stream(cfg, move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
        let cut = sh.cut_gen.load(Acquire);
        let mut ring = sh.ring.lock().unwrap();
        let mut mono = Vec::with_capacity(data.len() / ch);
        for fr in data.chunks_mut(ch) {
            let (mut l, mut r) = (0f32, 0f32);
            loop {
                let Some(b) = ring.front_mut() else { break };
                if b.epoch < cut {
                    // stale audio (paused / seeked / bank switched): 5 ms fade, then drop
                    if faded_epoch != cut { faded_epoch = cut; fl = fade_n; }
                    if fl == 0 { ring.retain(|b| b.epoch >= cut); continue; }
                    let g = fl as f32 / fade_n as f32;
                    fl -= 1;
                    l = b.d[2 * b.rd] * g; r = b.d[2 * b.rd + 1] * g;
                } else {
                    l = b.d[2 * b.rd]; r = b.d[2 * b.rd + 1];
                    sh.pos.store((b.frame + b.rd as f64 * b.rate) as i64, Relaxed);
                }
                b.rd += 1;
                if b.rd * 2 >= b.d.len() { ring.pop_front(); }
                break;
            }
            fr[0] = T::from_sample(l);
            if ch > 1 { fr[1] = T::from_sample(r); }
            for x in fr.iter_mut().skip(2) { *x = T::from_sample(0.0); }
            mono.push(0.5 * (l + r));
        }
        drop(ring);
        let mut s = sh.scope.lock().unwrap();
        for x in mono { let w = s.1; s.0[w] = x; s.1 = (w + 1) % SCOPE; }
    }, |e| eprintln!("audio: {e}"), None).map_err(|e| e.to_string())
}

fn run(gpu: &'static Gpu, rx: Receiver<Cmd>, sh: Arc<Shared>) -> Result<(), String> {
    let host = cpal::default_host();
    let dev = host.default_output_device().ok_or("no audio output device")?;
    let dcfg = dev.default_output_config().map_err(|e| e.to_string())?;
    let fmt = dcfg.sample_format();
    let cfg: cpal::StreamConfig = dcfg.into();
    let sr = cfg.sample_rate as f64;
    *sh.sr.lock().unwrap() = sr;
    let dev_name = dev.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "default".into());
    let stream = match fmt {
        SampleFormat::F32 => build::<f32>(&dev, cfg, sh.clone()),
        SampleFormat::I16 => build::<i16>(&dev, cfg, sh.clone()),
        SampleFormat::I32 => build::<i32>(&dev, cfg, sh.clone()),
        f => Err(format!("unsupported sample format {f:?}")),
    }?;
    stream.play().map_err(|e| e.to_string())?;

    let mut syn = Synth::new(gpu, sr)?;
    let target = BLOCK * 4; // ~43 ms ahead at 48 kHz
    let (mut playing, mut epoch, mut ended) = (false, 0u64, false);
    let flush = |epoch: &mut u64| { *epoch += 1; sh.cut_gen.store(*epoch, Release); };
    loop {
        // ---- commands ----
        let first = if playing { rx.try_recv().ok() } else { rx.recv_timeout(Duration::from_millis(30)).ok() };
        let mut cmds: Vec<Cmd> = first.into_iter().collect();
        while let Ok(c) = rx.try_recv() { cmds.push(c); }
        for c in cmds {
            match c {
                Cmd::Song(s) => {
                    flush(&mut epoch);
                    syn.set_song(s);
                    sh.pos.store(0, Relaxed);
                    playing = false; ended = false;
                }
                Cmd::Play(t) => {
                    if syn.song.is_none() { continue; }
                    flush(&mut epoch);
                    let mut p = t.unwrap_or_else(|| sh.pos_sec());
                    if ended || p >= syn.song.as_ref().unwrap().dur() { p = 0.0; }
                    syn.seek(p, true);
                    sh.pos.store(syn.frame, Relaxed);
                    playing = true; ended = false;
                }
                Cmd::Pause => {
                    flush(&mut epoch);
                    syn.all_off();
                    playing = false;
                }
                Cmd::Stop => {
                    flush(&mut epoch);
                    syn.seek(0.0, false);
                    sh.pos.store(0, Relaxed);
                    playing = false;
                }
                Cmd::Seek(t) => {
                    flush(&mut epoch);
                    syn.seek(t, playing);
                    sh.pos.store(syn.frame, Relaxed);
                    ended = false;
                }
                Cmd::Params(p, path_of, reply) => {
                    let old = syn.params.clone();
                    syn.params = p.clone();
                    syn.set_tempo(p.tempo);
                    let mut res = Ok(());
                    if p.bank != old.bank || syn.wt_mb == 0.0 {
                        // swap the VRAM wavetable: fade out, transfer, re-strike held notes
                        let at = sh.pos_sec();
                        flush(&mut epoch);
                        res = match path_of(&p.bank) {
                            Some(path) => syn.load_bank(&p.bank, &path),
                            None => Err("unknown bank".into()),
                        };
                        if syn.song.is_some() { syn.seek(at, playing); }
                    } else {
                        for c in p.mute.difference(&old.mute) { syn.fade_channel(*c); }
                    }
                    let (free, _) = gpu.mem_info();
                    let _ = reply.send(res.map(|_| json!({"bank": p.bank, "wt_mb": syn.wt_mb, "wt_cap_mb": syn.wt_cap_mb,
                        "upload_ms": syn.upload_ms, "vram_free": free as f64 / 1048576.0})));
                }
            }
        }
        // ---- render ahead ----
        let mut rendered = false;
        if playing {
            let queued: usize = sh.ring.lock().unwrap().iter().filter(|b| b.epoch == epoch).map(|b| b.d.len() / 2 - b.rd).sum();
            if queued < target {
                let (frame, rate) = (syn.song_pos(), syn.rate);
                let d = syn.render_block()?;
                sh.ring.lock().unwrap().push_back(Blk { d, rd: 0, frame, rate, epoch });
                rendered = true;
                if syn.finished() {
                    if syn.params.looped { syn.seek(0.0, false); } else { playing = false; ended = true; }
                }
            }
        }
        // ---- status for the UI ----
        let (slots, lev, active) = syn.snapshot();
        *sh.status.lock().unwrap() = json!({
            "playing": playing, "ended": ended, "sr": sr, "block": BLOCK, "device": dev_name,
            "latency_ms": (target + BLOCK) as f64 / sr * 1e3,
            "nvox": active, "peak": syn.peak, "stolen": syn.stolen,
            "kernel_us": syn.stats.kernel_us, "proc_us": syn.stats.proc_us,
            "block_us": BLOCK as f64 / sr * 1e6,
            "slots": slots, "chlev": lev, "wt_mb": syn.wt_mb, "bank": syn.params.bank, "tempo": syn.rate,
        });
        if playing && !rendered { std::thread::sleep(Duration::from_millis(1)); }
    }
}
