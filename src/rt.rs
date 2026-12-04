//! Real-time NV1 synth: a MIDI sequencer feeds note/controller events to a
//! voice engine that renders ~10 ms blocks on the GPU (one CUDA launch per
//! block), like the NV1 mixing its 32 channels on the fly. Note-offs are only
//! known when they arrive; nothing is pre-rendered.
use crate::bank::{self, Bank, Env};
use crate::cuda::{DevBuf, Gpu};
use crate::engine::{make_ir, vc, vib_depth};
use crate::midi::{self, Channel, Note};
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

pub const BLOCK: usize = 512;
const NI: usize = 7;
const NF: usize = 17;
const WT_RESERVE: usize = 4 << 20; // VRAM wavetable slot: 4M samples = 8 MB (> NV1 Large)

pub struct SongData {
    pub name: String,
    pub notes: Vec<Note>,
    pub ch: Vec<Channel>,
    pub total: f64,
}

impl SongData {
    pub fn parse(bytes: &[u8], name: String) -> Result<SongData, String> {
        let s = midi::parse(bytes)?;
        Ok(SongData { name, notes: s.notes, ch: s.ch, total: s.total })
    }
    pub fn dur(&self) -> f64 { self.total + 1.0 }
    /// note list for the piano roll (sequencer view of the file)
    pub fn notes_json(&self) -> Vec<Value> {
        let r4 = |x: f64| (x * 1e4).round() / 1e4;
        let mut v: Vec<&Note> = self.notes.iter().collect();
        v.sort_by(|a, b| a.t_on.partial_cmp(&b.t_on).unwrap());
        v.iter().map(|n| {
            let p = if n.c == 9 { -1 } else { self.ch[n.c].prog.at(n.t_on) as i32 };
            json!({"t": r4(n.t_on), "d": r4(n.t_off - n.t_on), "r": r4(n.t_off - n.t_on), "c": n.c, "k": n.key,
                   "v": n.vel, "p": p, "s": -1})
        }).collect()
    }
    /// loudness-ish overview from note activity (no pre-render)
    pub fn overview(&self, n: usize) -> Vec<f64> {
        let dur = self.dur();
        let mut b = vec![0f64; n];
        for x in &self.notes {
            let vol = (self.ch[x.c].vol.at(x.t_on) / 127.0).powi(2) * (self.ch[x.c].expr.at(x.t_on) / 127.0).powi(2);
            let e = (x.vel as f64 / 127.0).powi(2) * vol * if x.c == 9 { 0.6 } else { 1.0 };
            let i0 = ((x.t_on / dur) * n as f64) as usize;
            let i1 = (((x.t_off + 0.25) / dur) * n as f64).ceil() as usize;
            for i in i0..i1.min(n) { b[i] += e; }
        }
        let m = b.iter().cloned().fold(1e-9, f64::max);
        b.iter().map(|x| ((x / m).sqrt() * 1e4).round() / 1e4).collect()
    }
    pub fn programs(&self) -> Value {
        let mut m = serde_json::Map::new();
        for c in 0..16 { m.insert(c.to_string(), json!(self.ch[c].prog.at(0.0) as i32)); }
        Value::Object(m)
    }
}

#[derive(Clone, PartialEq)]
pub struct Params {
    pub bank: String, pub reverb: i32, pub vib: f64, pub lfo: bool, pub limit32: bool,
    pub mute: HashSet<usize>, pub looped: bool,
    // master FX / "mystery knobs"
    pub chorus: i32, pub crunch: i32, pub warp: f64, pub tempo: f64,
    // per part: pan offset, reverb/chorus amount (-1 = follow the master knob; reverb also
    // keeps the MIDI file's CC91 balance), extra vibrato (cents)
    pub ch_pan: [i32; 16], pub ch_rev: [i32; 16], pub ch_cho: [i32; 16], pub ch_vib: [f64; 16],
    pub ch_vol: [i32; 16], // part volume (-1 = follow the MIDI file's CC7)
}
impl Default for Params {
    fn default() -> Self {
        Params { bank: "NVMIDILG.BNK".into(), reverb: 0, vib: 15.0, lfo: true, limit32: true, mute: HashSet::new(), looped: false,
                 chorus: 0, crunch: 0, warp: 0.0, tempo: 1.0,
                 ch_pan: [0; 16], ch_rev: [-1; 16], ch_cho: [-1; 16], ch_vib: [0.0; 16], ch_vol: [-1; 16] }
    }
}

#[derive(Clone)]
struct Voice {
    note: usize, c: usize, key: u8, vel: u8, drum: bool,
    env: Env, pan_sp: i32, woff: i64, ln: i64, ls: i64, ll: i64, looped: bool, base_inc: f64,
    start: i64,        // output frame of age 0
    rel_age: i64,      // -1 while held
    fade_start: f64, fade_len: f64, fadein: f64,
    pos: f64,          // sample position at age max(block a0, 0)
    slot: i32,
}

impl Voice {
    fn end_age(&self, sr: f64) -> i64 {
        let mut e = i64::MAX;
        if self.drum { e = e.min((self.ln as f64 / self.base_inc) as i64 + 1); }
        if !self.looped { e = e.min((self.ln as f64 / self.base_inc * 1.06) as i64 + 2); }
        if !self.drum && self.rel_age >= 0 { e = e.min(self.rel_age + (self.env.rel * sr) as i64 + 1); }
        if self.fade_start >= 0.0 { e = e.min((self.fade_start + self.fade_len).ceil() as i64); }
        e
    }
    fn level(&self, age: i64, sr: f64) -> f64 {
        let att = ((self.env.att * sr) as i64).max(1) as f64;
        let dec = (self.env.dec * sr).max(1.0);
        let sus_db = 20.0 * self.env.sus.max(1e-5).log10();
        let env_at = |t: f64| if t < att { t / att } else { 10f64.powf(sus_db.max((t - att) / dec * sus_db) / 20.0) };
        let a = if self.rel_age >= 0 && age >= self.rel_age {
            env_at((self.rel_age - 1).max(0) as f64) * 10f64.powf(-5.0 * (age - self.rel_age) as f64 / (self.env.rel * sr).max(1.0))
        } else { env_at(age as f64) };
        a * self.vel as f64 / 127.0
    }
}

/// Uniformly partitioned FFT convolution reverb (overlap-save), real-time.
struct Reverb {
    p: usize,
    h: [Vec<Vec<Complex<f32>>>; 2],
    fdl: Vec<Vec<Complex<f32>>>,
    idx: usize,
    prev: Vec<f32>,
    delay: VecDeque<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    live: bool,
    idle: usize,
}
impl Reverb {
    fn new(sr: f64) -> Reverb {
        let ir = make_ir(sr);
        let n = BLOCK;
        let mut pl = RealFftPlanner::<f32>::new();
        let (fwd, inv) = (pl.plan_fft_forward(2 * n), pl.plan_fft_inverse(2 * n));
        let p = ir[0].len().div_ceil(n);
        let h = [0, 1].map(|c| (0..p).map(|k| {
            let mut buf = vec![0f32; 2 * n];
            let seg = &ir[c][k * n..((k + 1) * n).min(ir[c].len())];
            buf[..seg.len()].copy_from_slice(seg);
            let mut sp = fwd.make_output_vec();
            fwd.process(&mut buf, &mut sp).unwrap();
            sp
        }).collect::<Vec<_>>());
        let mut delay = VecDeque::new();
        delay.resize((0.02 * sr) as usize, 0.0);
        Reverb { p, fdl: vec![vec![Complex::default(); n + 1]; p], h, idx: 0, prev: vec![0.0; n], delay, fwd, inv, live: false, idle: usize::MAX / 2 }
    }
    fn reset(&mut self) {
        for x in &mut self.fdl { x.iter_mut().for_each(|c| *c = Complex::default()); }
        self.prev.iter_mut().for_each(|x| *x = 0.0);
        self.delay.iter_mut().for_each(|x| *x = 0.0);
        self.live = false;
        self.idle = usize::MAX / 2;
    }
    /// convolves the (stereo, summed to mono) send bus and adds the wet signal into `out`
    fn process(&mut self, bus: &[f32], out: &mut [f32], gain: f32) {
        let n = BLOCK;
        if bus.iter().any(|x| *x != 0.0) { self.idle = 0; } else { self.idle += 1; }
        if gain <= 0.0 || self.idle > self.p + 4 { if self.live { self.reset(); } return; } // tail finished
        self.live = true;
        let mut buf = vec![0f32; 2 * n];
        buf[..n].copy_from_slice(&self.prev);
        for i in 0..n {
            self.delay.push_back(0.5 * (bus[2 * i] + bus[2 * i + 1]));
            buf[n + i] = self.delay.pop_front().unwrap();
        }
        self.prev.copy_from_slice(&buf[n..]);
        self.idx = (self.idx + 1) % self.p;
        self.fwd.process(&mut buf, &mut self.fdl[self.idx]).unwrap();
        let g = gain / (2 * n) as f32;
        for c in 0..2 {
            let mut acc = vec![Complex::<f32>::default(); n + 1];
            for k in 0..self.p {
                let x = &self.fdl[(self.idx + self.p - k) % self.p];
                let h = &self.h[c][k];
                for b in 0..=n { acc[b] += x[b] * h[b]; }
            }
            acc[0].im = 0.0; acc[n].im = 0.0;
            let mut y = vec![0f32; 2 * n];
            self.inv.process(&mut acc, &mut y).unwrap();
            for i in 0..n { out[2 * i + c] += y[n + i] * g; }
        }
    }
}

/// Stereo chorus: two modulated delay taps per side (13 ms ± 3.5 ms, 0.7 Hz), wet only.
struct Chorus { buf: [Vec<f32>; 2], w: usize, ph: f64, sr: f64 }
impl Chorus {
    fn new(sr: f64) -> Chorus { Chorus { buf: [vec![0.0; 4096], vec![0.0; 4096]], w: 0, ph: 0.0, sr } }
    fn process(&mut self, bus: &[f32], out: &mut [f32], gain: f32) {
        let len = self.buf[0].len();
        for i in 0..BLOCK {
            for c in 0..2 { self.buf[c][self.w] = bus[2 * i + c]; }
            if gain > 0.0 {
                for c in 0..2 {
                    let mut acc = 0.0f32;
                    for tap in 0..2 {
                        let d = (0.013 + 0.0035 * (self.ph + (c * 2 + tap) as f64 * PI / 2.0).sin()) * self.sr;
                        let rp = self.w as f64 - d + len as f64;
                        let (i0, fr) = (rp.floor() as usize % len, (rp - rp.floor()) as f32);
                        let x = &self.buf[(c + tap) % 2]; // cross taps for width
                        acc += x[i0] * (1.0 - fr) + x[(i0 + 1) % len] * fr;
                    }
                    out[2 * i + c] += acc * 0.5 * gain;
                }
            }
            self.w = (self.w + 1) % len;
            self.ph += 2.0 * PI * 0.7 / self.sr;
        }
        self.ph %= 2.0 * PI;
    }
}

pub struct BlockStats { pub kernel_us: f64, pub proc_us: f64 }

pub struct Synth {
    gpu: &'static Gpu,
    pub sr: f64,
    pub song: Option<Arc<SongData>>,
    pub params: Params,
    bank_id: String,
    bank: Option<Bank>,
    offs: HashMap<usize, (i64, i64)>,
    wt: Option<DevBuf>,
    pub wt_mb: f64,
    pub wt_cap_mb: f64,
    pub upload_ms: f64,
    gain: f64,
    ev: Vec<(i64, u8, usize)>, // (frame, 0=off/1=on, note index)
    ev_i: usize,
    pub frame: i64,      // output (real-time) frame counter
    base_real: i64,      // tempo mapping: output frame <-> song frame
    base_song: f64,
    pub rate: f64,       // song frames per output frame (Tempo knob)
    voices: Vec<Voice>,
    slots: Vec<Option<usize>>, // index into voices (rebuilt on retire)
    pub stolen: u64,
    pub peak: usize,
    rev: Reverb,
    cho: Chorus,
    crush: (usize, [f32; 2]),
    // GPU scratch
    cap: usize,
    b_i: Option<DevBuf>, b_d: Option<DevBuf>, b_f: Option<DevBuf>, b_out: DevBuf,
    pub stats: BlockStats,
}

impl Synth {
    pub fn new(gpu: &'static Gpu, sr: f64) -> Result<Synth, String> {
        let b_out = gpu.alloc(BLOCK * 6 * 4)?;
        Ok(Synth {
            gpu, sr, song: None, params: Params::default(), bank_id: String::new(), bank: None,
            offs: HashMap::new(), wt: None, wt_mb: 0.0, wt_cap_mb: 0.0, upload_ms: 0.0, gain: 0.35,
            ev: vec![], ev_i: 0, frame: 0, base_real: 0, base_song: 0.0, rate: 1.0, voices: vec![], slots: vec![None; 32], stolen: 0, peak: 0,
            rev: Reverb::new(sr), cho: Chorus::new(sr), crush: (0, [0.0; 2]), cap: 0, b_i: None, b_d: None, b_f: None, b_out,
            stats: BlockStats { kernel_us: 0.0, proc_us: 0.0 },
        })
    }

    /// Transfer a bank into the VRAM wavetable slot (old contents are discarded).
    pub fn load_bank(&mut self, id: &str, path: &str) -> Result<(), String> {
        if self.bank_id == id { return Ok(()); }
        let bank = bank::load(path)?;
        let mut keys: Vec<usize> = bank.pcm.keys().copied().collect();
        keys.sort();
        let mut wt: Vec<i16> = vec![];
        let mut offs = HashMap::new();
        for k in keys {
            let x = &bank.pcm[&k];
            offs.insert(k, (wt.len() as i64, x.len() as i64));
            wt.extend_from_slice(x);
        }
        self.all_off();
        let t = Instant::now();
        let need = wt.len() * 2;
        if self.wt.as_ref().map_or(true, |b| b.bytes < need) {
            self.wt = None; // free the old slot first
            let bytes = (WT_RESERVE * 2).max(need + need / 4);
            self.wt = Some(self.gpu.alloc(bytes)?);
        }
        let slot = self.wt.as_ref().unwrap();
        self.gpu.htod(slot, &wt)?;
        self.gpu.sync()?;
        self.upload_ms = t.elapsed().as_secs_f64() * 1e3;
        self.wt_cap_mb = slot.bytes as f64 / 1048576.0;
        self.wt_mb = need as f64 / 1048576.0;
        self.gain = 0.35 * if bank.is_dls { 2.6 } else { 1.0 };
        self.bank = Some(bank);
        self.offs = offs;
        self.bank_id = id.to_string();
        Ok(())
    }

    pub fn set_song(&mut self, song: Arc<SongData>) {
        let sr = self.sr;
        let mut ev = vec![];
        for (i, n) in song.notes.iter().enumerate() {
            ev.push(((n.t_on * sr) as i64, 1u8, i));
            ev.push(((n.t_on * sr) as i64 + (((n.t_off - n.t_on) * sr) as i64).max(1), 0u8, i));
        }
        ev.sort();
        self.ev = ev;
        self.song = Some(song);
        self.stolen = 0;
        self.peak = 0;
        self.seek(0.0, false);
    }

    pub fn all_off(&mut self) {
        self.voices.clear();
        self.slots = vec![None; 32];
        self.rev.reset();
    }

    pub fn end_frame(&self) -> i64 { self.song.as_ref().map_or(0, |s| (s.total * self.sr) as i64) }

    /// song position (in song frames) at an output frame
    pub fn song_at(&self, f: i64) -> f64 { self.base_song + (f - self.base_real) as f64 * self.rate }
    fn real_of(&self, sf: f64) -> i64 { self.base_real + ((sf - self.base_song) / self.rate).floor() as i64 }
    pub fn song_pos(&self) -> f64 { self.song_at(self.frame) }
    /// Tempo knob: re-anchor the clock so playback continues from where it is.
    pub fn set_tempo(&mut self, r: f64) {
        let r = r.clamp(0.25, 4.0);
        if r == self.rate { return; }
        self.base_song = self.song_at(self.frame);
        self.base_real = self.frame;
        self.rate = r;
    }
    fn warp(&self) -> f64 { 2f64.powf(self.params.warp / 12.0) }

    /// Jump the sequencer. Held notes at that point are re-struck mid-note
    /// (with a short fade-in) so pads don't go silent after a seek.
    pub fn seek(&mut self, t: f64, chase: bool) {
        self.all_off();
        self.frame = (t.max(0.0) * self.sr) as i64;
        self.base_real = self.frame;
        self.base_song = self.frame as f64;
        self.ev_i = self.ev.partition_point(|e| e.0 < self.frame);
        if !chase { return; }
        let Some(song) = self.song.clone() else { return };
        let f = self.frame;
        for (i, n) in song.notes.iter().enumerate() {
            let on = (n.t_on * self.sr) as i64;
            let off = on + (((n.t_off - n.t_on) * self.sr) as i64).max(1);
            if n.c == 9 || on >= f || off <= f || self.params.mute.contains(&n.c) { continue; }
            let on_real = self.real_of(on as f64);
            self.note_on(&song, i, on_real, Some(f));
        }
    }

    fn note_on(&mut self, song: &SongData, ni: usize, at: i64, chase_from: Option<i64>) {
        let n = &song.notes[ni];
        let Some(bank) = self.bank.as_ref() else { return };
        let drum = n.c == 9;
        let layers = if drum { bank.drums.get(&n.key) } else { bank.melodic.get(&(song.ch[n.c].prog.at(n.t_on) as u8)) };
        let Some(layers) = layers else { return };
        let (k16, v16) = (n.key as u16, n.vel as u16);
        let mut new = vec![];
        for L in layers {
            let Some(sp) = L.splits.iter().find(|s| s.kl <= k16 && k16 <= s.kh && s.vl <= v16 && v16 <= s.vh) else { continue };
            let (woff, ln) = self.offs[&sp.doff];
            let semis = if drum && !sp.keytrack { (sp.tune - 0.5) / 100.0 } else { n.key as f64 - sp.root as f64 + sp.tune / 100.0 };
            new.push(Voice {
                note: ni, c: n.c, key: n.key, vel: n.vel, drum, env: L.env.clone(), pan_sp: sp.pan, woff, ln,
                ls: sp.ls, ll: sp.ll, looped: sp.ll > 0 && sp.fmt != 1, base_inc: sp.rate * 2f64.powf(semis / 12.0) / self.sr,
                start: at, rel_age: -1, fade_start: -1.0, fade_len: 1.0, fadein: -1.0, pos: 0.0, slot: -1,
            });
        }
        for mut v in new {
            if let Some(f) = chase_from {
                let age = f - at;
                if age >= v.end_age(self.sr) { continue; }
                let C = &song.ch[v.c];
                let t = self.song_at(f) / self.sr;
                let inc = v.base_inc * 2f64.powf(C.bend.at(t) / 12.0) * self.warp();
                let (w, d, k) = self.vib_params(&v, C, t);
                v.pos = inc * (age as f64 + k * (vc(age as f64, d, w) - vc(0.0, d, w)));
                if !v.looped && v.pos >= v.ln as f64 { continue; }
                v.fadein = age as f64;
            }
            if self.params.limit32 { self.allocate(&mut v, at); }
            self.voices.push(v);
            self.peak = self.peak.max(self.voices.len());
        }
    }

    /// NV1 32-channel allocation with voice stealing (same rules as the offline engine).
    fn allocate(&mut self, v: &mut Voice, t: i64) {
        let sr = self.sr;
        for s in self.slots.iter_mut() {
            if let Some(u) = *s { let u = &self.voices[u]; if u.start.saturating_add(u.end_age(sr)) <= t { *s = None; } }
        }
        let si = if let Some(f) = self.slots.iter().position(|s| s.is_none()) { f } else {
            let vs = &self.voices;
            let rel_at = |u: usize| if vs[u].drum { vs[u].start } else if vs[u].rel_age >= 0 { vs[u].start + vs[u].rel_age } else { i64::MAX };
            let rel: Vec<usize> = (0..32).filter(|&q| rel_at(self.slots[q].unwrap()) <= t).collect();
            let key = |q: usize| if rel.is_empty() { vs[self.slots[q].unwrap()].start } else { rel_at(self.slots[q].unwrap()) };
            let pool: Vec<usize> = if rel.is_empty() { (0..32).collect() } else { rel.clone() };
            let mut best = pool[0];
            for &q in &pool[1..] { if key(q) < key(best) { best = q; } }
            let ui = self.slots[best].unwrap();
            let fade_n = (0.002 * sr) as i64;
            let u = &mut self.voices[ui];
            let cut = (t - u.start + fade_n).max(1);
            if cut < u.end_age(sr) {
                u.fade_start = (cut - fade_n).max(0) as f64;
                u.fade_len = (cut as f64 - u.fade_start).max(1.0);
            }
            self.stolen += 1;
            best
        };
        self.slots[si] = Some(self.voices.len());
        v.slot = si as i32;
    }

    fn vib_params(&self, v: &Voice, C: &Channel, t: f64) -> (f64, f64, f64) {
        let rate = if v.env.vib_rate > 0.0 { v.env.vib_rate } else { 5.5 };
        let w = if self.params.lfo && !v.drum { 2.0 * PI * rate / self.sr } else { 0.0 };
        let d = v.env.vib_delay * self.sr;
        let dep = vib_depth(&v.env, C.modw.at(t), self.params.vib).unwrap_or(0.0) + self.params.ch_vib[v.c] / 100.0;
        let k = if w > 0.0 && dep > 0.0 { dep * 2f64.ln() / 12.0 } else { 0.0 };
        (w, d, k)
    }

    /// Fade out every voice of a channel (mute) — 5 ms.
    pub fn fade_channel(&mut self, c: usize) {
        let f = self.frame;
        let n = (0.005 * self.sr) as f64;
        for v in &mut self.voices {
            if v.c == c && v.fade_start < 0.0 { v.fade_start = ((f - v.start).max(0)) as f64; v.fade_len = n; }
        }
    }

    pub fn finished(&self) -> bool {
        let end = self.end_frame() as f64;
        let pos = self.song_pos();
        (pos >= end && self.voices.is_empty() && self.ev_i >= self.ev.len()) || pos >= end + 8.0 * self.sr
    }

    /// Render the next BLOCK frames (interleaved stereo).
    pub fn render_block(&mut self) -> Result<Vec<f32>, String> {
        let tp = Instant::now();
        let n = BLOCK as i64;
        let (b0, b1) = (self.frame, self.frame + n);
        let sr = self.sr;
        let song = self.song.clone();
        // ---- retire finished voices ----
        let before = self.voices.len();
        let mut keep = Vec::with_capacity(before);
        let mut remap = vec![usize::MAX; before];
        for (i, v) in self.voices.drain(..).enumerate() {
            let a0 = b0 - v.start;
            let dead = a0 >= v.end_age(sr);
            if !dead { remap[i] = keep.len(); keep.push(v); }
        }
        self.voices = keep;
        for s in self.slots.iter_mut() {
            if let Some(i) = *s { *s = if remap[i] == usize::MAX { None } else { Some(remap[i]) }; }
        }
        // ---- sequencer: events inside this block, in time order ----
        if let Some(song) = &song {
            let s1 = self.song_at(b1);
            while self.ev_i < self.ev.len() && (self.ev[self.ev_i].0 as f64) < s1 {
                let (sf, kind, ni) = self.ev[self.ev_i];
                let fr = self.real_of(sf as f64).max(b0);
                self.ev_i += 1;
                let nt = &song.notes[ni];
                if self.params.mute.contains(&nt.c) { continue; }
                if kind == 0 {
                    for v in &mut self.voices {
                        if v.note == ni && !v.drum && v.rel_age < 0 { v.rel_age = (fr - v.start).max(1); }
                    }
                } else {
                    if nt.c == 9 && matches!(nt.key, 42 | 44 | 46) {
                        for v in &mut self.voices { // hi-hat choke: closed/pedal cut the open hat
                            if v.drum && v.key == 46 && v.start < fr && v.fade_start < 0.0 {
                                let dt = nt.t_on - song.notes[v.note].t_on;
                                v.fade_start = ((dt * sr / self.rate) as i64 + 1) as f64; v.fade_len = 1e-3;
                            }
                        }
                    }
                    self.note_on(song, ni, fr, None);
                }
            }
        }
        // ---- per-voice parameters for this block (controllers at block start) ----
        let nv = self.voices.len();
        let mut vi: Vec<i64> = Vec::with_capacity(nv * NI);
        let mut vd: Vec<f64> = Vec::with_capacity(nv * 2);
        let mut vf: Vec<f32> = Vec::with_capacity(nv * NF);
        let mut incs = Vec::with_capacity(nv);
        let warp = self.warp();
        if let Some(song) = &song {
            for v in &self.voices {
                let C = &song.ch[v.c];
                let t = self.song_at(b0.max(v.start)) / sr;
                let inc = warp * if v.drum { v.base_inc } else { v.base_inc * 2f64.powf(C.bend.at(t) / 12.0) };
                let (w, d, k) = self.vib_params(v, C, t);
                let cv = if self.params.ch_vol[v.c] >= 0 { self.params.ch_vol[v.c] as f64 } else { C.vol.at(t) };
                let vol = (cv / 127.0).powi(2) * (C.expr.at(t) / 127.0).powi(2);
                let p = (C.pan.at(t) + (v.pan_sp - 64 + self.params.ch_pan[v.c]) as f64).clamp(0.0, 127.0) / 127.0;
                // per-part knob overrides the master; otherwise master (x CC91/40 for reverb)
                let pr = self.params.ch_rev[v.c];
                let rs = if pr >= 0 { pr as f64 } else { (self.params.reverb as f64 * C.rev.at(t) / 40.0).min(127.0) } / 127.0;
                let pc = self.params.ch_cho[v.c];
                let cs = if pc >= 0 { pc as f64 } else { self.params.chorus as f64 } / 127.0;
                let g = vol * v.env.gain * (v.vel as f64 / 127.0).powi(2);
                let e = &v.env;
                vi.extend_from_slice(&[b0 - v.start, v.woff, v.ln, v.ls, v.ll, v.rel_age, v.end_age(sr)]);
                vd.extend_from_slice(&[v.pos, inc]);
                let trem = if self.params.lfo { e.trem_depth } else { 0.0 };
                vf.extend_from_slice(&[k as f32, w as f32, d as f32, ((e.att * sr) as i64).max(1) as f32,
                    (e.dec * sr).max(1.0) as f32, (20.0 * e.sus.max(1e-5).log10()) as f32, (e.rel * sr).max(1.0) as f32,
                    v.looped as i32 as f32, trem as f32, (2.0 * PI * e.trem_rate / sr) as f32,
                    v.fade_start as f32, v.fade_len as f32, v.fadein as f32,
                    (g * (p * PI / 2.0).cos()) as f32, (g * (p * PI / 2.0).sin()) as f32, rs as f32, cs as f32]);
                incs.push((inc, k, w, d));
            }
        }
        // ---- GPU: one launch renders every voice for this block ----
        let mut bus = vec![0f32; BLOCK * 6];
        let mut kus = 0.0;
        if nv > 0 && self.wt.is_some() {
            if nv > self.cap {
                self.cap = nv.next_power_of_two().max(64);
                self.b_i = Some(self.gpu.alloc(self.cap * NI * 8)?);
                self.b_d = Some(self.gpu.alloc(self.cap * 2 * 8)?);
                self.b_f = Some(self.gpu.alloc(self.cap * NF * 4)?);
            }
            let (bi, bd, bf) = (self.b_i.as_ref().unwrap(), self.b_d.as_ref().unwrap(), self.b_f.as_ref().unwrap());
            self.gpu.htod(bi, &vi)?; self.gpu.htod(bd, &vd)?; self.gpu.htod(bf, &vf)?;
            self.gpu.zero(&self.b_out, BLOCK * 6)?;
            let tk = Instant::now();
            let (mut a_wt, mut a_nv, mut a_nf, mut a_i, mut a_d, mut a_f, mut a_o) =
                (self.wt.as_ref().unwrap().ptr, nv as i32, BLOCK as i32, bi.ptr, bd.ptr, bf.ptr, self.b_out.ptr);
            let mut args: Vec<*mut c_void> = vec![&mut a_wt as *mut _ as _, &mut a_nv as *mut _ as _, &mut a_nf as *mut _ as _,
                &mut a_i as *mut _ as _, &mut a_d as *mut _ as _, &mut a_f as *mut _ as _, &mut a_o as *mut _ as _];
            let total = nv * BLOCK;
            self.gpu.launch_rt(total.div_ceil(256) as u32, 256, &mut args)?;
            self.gpu.dtoh_f32(&self.b_out, &mut bus)?; // synchronous: waits for the kernel
            kus = tk.elapsed().as_secs_f64() * 1e6;
        }
        // ---- advance voice state to the end of the block ----
        for (v, &(inc, k, w, d)) in self.voices.iter_mut().zip(&incs) {
            let a0 = b0 - v.start;
            let a1 = a0 + n;
            if a1 <= 0 { continue; }
            let s = a0.max(0) as f64;
            v.pos += inc * ((a1 as f64 - s) + k * (vc(a1 as f64, d, w) - vc(s, d, w)));
        }
        self.frame = b1;
        // ---- master: dry + reverb return + chorus return, crunch, soft limiter ----
        let gm = self.gain as f32;
        let mut out = vec![0f32; BLOCK * 2];
        let (mut rb, mut cb) = (vec![0f32; BLOCK * 2], vec![0f32; BLOCK * 2]);
        for i in 0..BLOCK {
            for c in 0..2 {
                out[2 * i + c] = bus[6 * i + c] * gm;
                rb[2 * i + c] = bus[6 * i + 2 + c] * gm;
                cb[2 * i + c] = bus[6 * i + 4 + c] * gm;
            }
        }
        self.cho.process(&cb, &mut out, 1.2);
        // chorus also feeds the reverb a little, like a GS synth
        for (r, c) in rb.iter_mut().zip(&cb) { *r += c * 0.1; }
        self.rev.process(&rb, &mut out, 0.9);
        if self.params.crunch > 0 {
            let c = self.params.crunch as f64 / 100.0;
            let hold = 1 + (c * 7.0).round() as usize;           // sample-rate reduction (down to ~6 kHz)
            let q = 2f32.powf((15.0 - c * 11.0) as f32);          // bit depth (down to ~5 bits)
            for i in 0..BLOCK {
                if self.crush.0 == 0 { for ch in 0..2 { self.crush.1[ch] = (out[2 * i + ch] * q).round() / q; } }
                out[2 * i] = self.crush.1[0]; out[2 * i + 1] = self.crush.1[1];
                self.crush.0 = (self.crush.0 + 1) % hold;
            }
        }
        for x in out.iter_mut() {
            let a = x.abs();
            if a > 0.9 { *x = x.signum() * (0.9 + 0.1 * ((a - 0.9) / 0.1).tanh()); }
        }
        let pus = tp.elapsed().as_secs_f64() * 1e6;
        self.stats.kernel_us = self.stats.kernel_us * 0.9 + kus * 0.1;
        self.stats.proc_us = self.stats.proc_us * 0.9 + pus * 0.1;
        Ok(out)
    }

    /// Live view for the UI: 32 hardware slots (or the first 32 voices) + channel levels.
    pub fn snapshot(&self) -> (Vec<Value>, Vec<f64>, usize) {
        let f = self.frame;
        let mut lev = vec![0f64; 16];
        let mut slots = vec![Value::Null; 32];
        let mut active = 0;
        for (i, v) in self.voices.iter().enumerate() {
            let age = f - v.start;
            if age < 0 { continue; }
            active += 1;
            let mut l = v.level(age, self.sr).min(1.0);
            if v.fade_start >= 0.0 && age as f64 >= v.fade_start { l = 0.0; }
            lev[v.c] = lev[v.c].max(l);
            let s = if self.params.limit32 { v.slot } else { i as i32 };
            if (0..32).contains(&s) {
                let cur = slots[s as usize]["l"].as_f64().unwrap_or(-1.0);
                if l > cur { slots[s as usize] = json!({"c": v.c, "l": (l * 1000.0).round() / 1000.0}); }
            }
        }
        (slots, lev, active)
    }
}
