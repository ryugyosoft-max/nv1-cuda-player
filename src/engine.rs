//! NV1 CUDA engine: bank resident in VRAM, one GPU thread per voice-frame.
//! Port of nv1cuda.py (build_voices / _render / reverb).
use crate::bank::{self, Bank, Env};
use crate::cuda::{DevBuf, Gpu};
use crate::midi::{self, Channel};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::ffi::c_void;
use std::time::Instant;

pub const SR: f64 = 44100.0;
const SRI: i64 = 44100;

pub struct Opts { pub reverb: i32, pub lfo: bool, pub vib_cents: f64, pub voice_limit: usize, pub mute: HashSet<usize> }

pub struct Engine {
    bank: Bank,
    offs: HashMap<usize, (i64, i64)>, // data offset -> (wavetable offset, length)
    wt_d: DevBuf,
    pub wt_mb: f64,
    gain: f64,
}

pub struct Rendered { pub out: Vec<f32>, pub stats: Value }

pub(crate) struct Vox<'a> {
    c: usize, vel: u8, drum: bool, env: &'a Env, sp: &'a bank::Split,
    woff: i64, ln: i64, looped: bool, base_inc: f64, n_on: i64, n_total: i64, i0: i64, t_on: f64,
    fade: f64, slot: i32,
}

pub fn vc(x: f64, d: f64, w: f64) -> f64 {
    if w <= 0.0 || x <= d { 0.0 } else { (1.0 - (w * (x - d)).cos()) / w }
}

/// Vibrato depth in semitones (None = off). Same rule as nv1play.lfo_vibrato.
pub fn vib_depth(env: &Env, modw: f64, vib_cents: f64) -> Option<f64> {
    let base = match env.vib_cents_abs {
        Some(c) => c / 100.0,
        None => if env.vib_rate > 0.0 { env.vib_depth * vib_cents / 100.0 } else { 0.0 },
    };
    let d = base + modw / 127.0 * env.mod_cents / 100.0;
    if d > 0.0 { Some(d) } else { None }
}

impl Engine {
    pub fn new(gpu: &Gpu, path: &str) -> Result<Engine, String> {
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
        let wt_d = gpu.upload(&wt)?; // <- the bank lives in VRAM
        let gain = 0.35 * if bank.is_dls { 2.6 } else { 1.0 };
        Ok(Engine { wt_mb: (wt.len() * 2) as f64 / 1048576.0, bank, offs, wt_d, gain })
    }

    pub fn render(&self, gpu: &Gpu, midi_bytes: &[u8], o: &Opts) -> Result<Rendered, String> {
        let t0 = Instant::now();
        let song = midi::parse(midi_bytes)?;
        let ch = &song.ch;
        let out_len = ((song.total + 6.0) * SR) as i64;

        // hi-hat choke: closed/pedal (42,44) cut open (46)
        let mut hh: Vec<(f64, u8)> = song.notes.iter().filter(|n| n.c == 9 && matches!(n.key, 42 | 44 | 46))
            .map(|n| (n.t_on, n.key)).collect();
        hh.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut choke: HashMap<u64, Option<f64>> = HashMap::new();
        for i in 0..hh.len() {
            if hh[i].1 == 46 { choke.insert(hh[i].0.to_bits(), hh.get(i + 1).map(|x| x.0)); }
        }

        let mut vox: Vec<Vox> = vec![];
        for n in &song.notes {
            if o.mute.contains(&n.c) { continue; }
            let drum = n.c == 9;
            let prog = if drum { -1 } else { ch[n.c].prog.at(n.t_on) as i32 };
            let layers = if drum { self.bank.drums.get(&n.key) } else { self.bank.melodic.get(&(prog as u8)) };
            let Some(layers) = layers else { continue };
            let (k16, v16) = (n.key as u16, n.vel as u16);
            for L in layers {
                let Some(sp) = L.splits.iter().find(|s| s.kl <= k16 && k16 <= s.kh && s.vl <= v16 && v16 <= s.vh) else { continue };
                let env = &L.env;
                let (woff, ln) = self.offs[&sp.doff];
                let looped = sp.ll > 0 && sp.fmt != 1;
                let semis = if drum && !sp.keytrack { (sp.tune - 0.5) / 100.0 }
                            else { n.key as f64 - sp.root as f64 + sp.tune / 100.0 };
                let base_inc = sp.rate * 2f64.powf(semis / 12.0) / SR;
                let n_on = (((n.t_off - n.t_on) * SR) as i64).max(1);
                let mut n_total;
                if drum {
                    n_total = (ln as f64 / base_inc) as i64 + 1;
                    if n.key == 46 {
                        if let Some(Some(tc)) = choke.get(&n.t_on.to_bits()) {
                            if *tc != 0.0 { n_total = n_total.min(((tc - n.t_on) * SR) as i64 + 1); }
                        }
                    }
                } else {
                    n_total = n_on + (env.rel * SR) as i64 + 1;
                    if !looped { n_total = n_total.min((ln as f64 / base_inc * 1.06) as i64 + 2); }
                }
                let i0 = (n.t_on * SR) as i64;
                n_total = n_total.min(out_len - i0);
                if n_total <= 0 { continue; }
                vox.push(Vox { c: n.c, vel: n.vel, drum, env, sp, woff, ln, looped, base_inc,
                               n_on, n_total, i0, t_on: n.t_on, fade: -1.0, slot: -1 });
            }
        }

        // ---- NV1 32-channel allocation (voice stealing) ----
        vox.sort_by_key(|v| v.i0);
        let mut stolen = 0;
        if o.voice_limit > 0 {
            let fade_n = (0.002 * SR) as i64;
            let mut slots: Vec<Option<usize>> = vec![None; o.voice_limit];
            for vi in 0..vox.len() {
                let t = vox[vi].i0;
                for s in slots.iter_mut() {
                    if let Some(u) = *s { if vox[u].i0 + vox[u].n_total <= t { *s = None; } }
                }
                let si = if let Some(f) = slots.iter().position(|s| s.is_none()) { f } else {
                    let rel_at = |u: usize| if vox[u].drum { vox[u].i0 } else { vox[u].i0 + vox[u].n_on };
                    let rel: Vec<usize> = (0..slots.len()).filter(|&q| rel_at(slots[q].unwrap()) <= t).collect();
                    let key = |q: usize| if rel.is_empty() { vox[slots[q].unwrap()].i0 } else { rel_at(slots[q].unwrap()) };
                    let pool: Vec<usize> = if rel.is_empty() { (0..slots.len()).collect() } else { rel.clone() };
                    let mut best = pool[0];
                    for &q in &pool[1..] { if key(q) < key(best) { best = q; } }
                    let u = slots[best].unwrap();
                    let cut = (t - vox[u].i0 + fade_n).max(1);
                    if cut < vox[u].n_total {
                        vox[u].n_total = cut;
                        vox[u].fade = (cut - fade_n).max(0) as f64;
                    }
                    stolen += 1;
                    best
                };
                slots[si] = Some(vi);
                vox[vi].slot = si as i32;
            }
        }
        let mut ev: Vec<(i64, i32)> = vec![];
        for v in &vox {
            ev.push((v.i0, 1));
            ev.push((v.i0 + if v.fade >= 0.0 { v.fade as i64 } else { v.n_total }, -1));
        }
        ev.sort();
        let (mut cur, mut peak_poly) = (0, 0);
        for (_, d) in ev { cur += d; peak_poly = peak_poly.max(cur); }

        // ---- per-voice parameters + controller segments ----
        let mut vi_: Vec<i64> = vec![];
        let mut vf: Vec<f32> = vec![];
        let mut vstart: Vec<i64> = vec![0];
        let (mut s_i0, mut s_pos, mut s_inc, mut s_k, mut s_gl, mut s_gr) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for v in &vox {
            let C: &Channel = &ch[v.c];
            let (env, sp) = (v.env, v.sp);
            let t_end = v.t_on + v.n_total as f64 / SR;
            let vib_rate = if env.vib_rate > 0.0 { env.vib_rate } else { 5.5 };
            let w = if o.lfo && !v.drum { 2.0 * PI * vib_rate / SR } else { 0.0 };
            let d = env.vib_delay * SR;
            let mut cuts: Vec<i64> = vec![0];
            let tls = [(&C.bend, true), (&C.vol, false), (&C.expr, false), (&C.pan, false), (&C.modw, true)];
            for (tl, pitchy) in tls {
                if v.drum && pitchy { continue; }
                for &tc in &tl.t {
                    if v.t_on < tc && tc < t_end { cuts.push(((tc - v.t_on) * SR - 1e-9).ceil() as i64); }
                }
            }
            cuts.sort();
            cuts.dedup();
            cuts.retain(|&x| x < v.n_total);
            let seg0 = s_i0.len() as i64;
            let mut pos = 0.0f64;
            for (j, &si) in cuts.iter().enumerate() {
                let tt = v.t_on + si as f64 / SR;
                let bend = if v.drum { 0.0 } else { C.bend.at(tt) };
                let inc = v.base_inc * 2f64.powf(bend / 12.0);
                let mut k = 0.0;
                if w > 0.0 {
                    if let Some(dep) = vib_depth(env, C.modw.at(tt), o.vib_cents) { k = dep * 2f64.ln() / 12.0; }
                }
                let vol = (C.vol.at(tt) / 127.0).powi(2) * (C.expr.at(tt) / 127.0).powi(2);
                let p = (C.pan.at(tt) + (sp.pan - 64) as f64).clamp(0.0, 127.0) / 127.0;
                let g = vol * env.gain * (v.vel as f64 / 127.0).powi(2);
                s_i0.push(si as i32); s_pos.push(pos); s_inc.push(inc); s_k.push(k as f32);
                s_gl.push((g * (p * PI / 2.0).cos()) as f32); s_gr.push((g * (p * PI / 2.0).sin()) as f32);
                let nxt = if j + 1 < cuts.len() { cuts[j + 1] } else { v.n_total };
                pos += inc * ((nxt - si) as f64 + k * (vc(nxt as f64, d, w) - vc(si as f64, d, w)));
            }
            let sus_db = 20.0 * env.sus.max(1e-5).log10();
            let trem = if o.lfo { env.trem_depth } else { 0.0 };
            vi_.extend_from_slice(&[v.i0, v.woff, v.ln, sp.ls, sp.ll, v.n_on, seg0, cuts.len() as i64]);
            vf.extend_from_slice(&[((env.att * SR) as i64).max(1) as f32, (env.dec * SR).max(1.0) as f32, sus_db as f32,
                                   (env.rel * SR).max(1.0) as f32, v.looped as i32 as f32, v.drum as i32 as f32,
                                   w as f32, d as f32, trem as f32, (2.0 * PI * env.trem_rate / SR) as f32, v.fade as f32]);
            vstart.push(vstart.last().unwrap() + v.n_total);
        }
        let nvox = vox.len();
        let total = *vstart.last().unwrap();
        let t1 = Instant::now();

        // ---- GPU ----
        let ol = out_len.max(1) as usize;
        let mut kernel_ms = 0.0;
        let mut out = if nvox == 0 { vec![0f32; SRI as usize * 2] } else {
            let b_vs = gpu.upload(&vstart)?; let b_vi = gpu.upload(&vi_)?; let b_vf = gpu.upload(&vf)?;
            let b_i0 = gpu.upload(&s_i0)?; let b_pos = gpu.upload(&s_pos)?; let b_inc = gpu.upload(&s_inc)?;
            let b_k = gpu.upload(&s_k)?; let b_gl = gpu.upload(&s_gl)?; let b_gr = gpu.upload(&s_gr)?;
            let b_out = gpu.zeros_f32(ol * 2)?;
            let (mut a_wt, mut a_vs, mut nv, mut a_vi, mut a_vf, mut a_i0, mut a_pos, mut a_inc, mut a_k,
                 mut a_gl, mut a_gr, mut a_tot, mut a_ol, mut a_out) =
                (self.wt_d.ptr, b_vs.ptr, nvox as i32, b_vi.ptr, b_vf.ptr, b_i0.ptr, b_pos.ptr, b_inc.ptr,
                 b_k.ptr, b_gl.ptr, b_gr.ptr, total, ol as i64, b_out.ptr);
            let mut args: Vec<*mut c_void> = vec![
                &mut a_wt as *mut _ as _, &mut a_vs as *mut _ as _, &mut nv as *mut _ as _,
                &mut a_vi as *mut _ as _, &mut a_vf as *mut _ as _, &mut a_i0 as *mut _ as _,
                &mut a_pos as *mut _ as _, &mut a_inc as *mut _ as _, &mut a_k as *mut _ as _,
                &mut a_gl as *mut _ as _, &mut a_gr as *mut _ as _, &mut a_tot as *mut _ as _,
                &mut a_ol as *mut _ as _, &mut a_out as *mut _ as _];
            let threads = 256u32;
            let blocks = ((total + 255) / 256) as u32;
            gpu.sync()?;
            let tk = Instant::now();
            gpu.launch(blocks, threads, &mut args)?;
            gpu.sync()?;
            kernel_ms = tk.elapsed().as_secs_f64() * 1e3;
            gpu.download_f32(&b_out, ol * 2)?
        };
        let t3 = Instant::now();
        for x in out.iter_mut() { *x *= self.gain as f32; }
        trim(&mut out, SRI as usize / 2);
        normalize(&mut out);
        if o.reverb > 0 {
            out = reverb(&out, o.reverb);
            trim(&mut out, 1);
            normalize(&mut out);
        }
        let post_ms = t3.elapsed().as_secs_f64() * 1e3;
        let stats = json!({"voices": nvox, "mframes": total as f64 / 1e6, "prep": (t1 - t0).as_secs_f64(),
            "kernel_ms": kernel_ms, "post_ms": post_ms, "peak_poly": peak_poly, "stolen": stolen, "wt_mb": self.wt_mb});
        Ok(Rendered { out, stats })
    }
}

/// Cut trailing silence (< 1e-4), keeping `keep` frames after the last sound.
fn trim(out: &mut Vec<f32>, keep: usize) {
    let n = out.len() / 2;
    if let Some(last) = (0..n).rev().find(|&i| out[2 * i].abs().max(out[2 * i + 1].abs()) > 1e-4) {
        out.truncate((last + keep).min(n) * 2);
    }
}
fn normalize(out: &mut [f32]) {
    let peak = out.iter().fold(0f32, |m, x| m.max(x.abs()));
    if peak > 0.98 { for x in out.iter_mut() { *x *= 0.98 / peak; } }
}

/// Stereo hall-ish impulse response (rt60 2.2 s), unit energy per channel.
pub fn make_ir(sr: f64) -> [Vec<f32>; 2] {
    let rt60 = 2.2;
    let n = (rt60 * 1.2 * sr) as usize;
    let mut s: u64 = 0x9E3779B97F4A7C15;
    let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
    let mut ir = [vec![0f32; n], vec![0f32; n]];
    let fade = (0.005 * sr) as usize;
    for c in 0..2 {
        let mut acc = 0.0f64;
        for i in 0..n {
            let t = i as f64 / sr;
            let g = (-2.0 * rnd().max(1e-300).ln()).sqrt() * (2.0 * PI * rnd()).cos(); // Box-Muller
            let x = g * 10f64.powf(-3.0 * t / rt60);
            let a = (-2.0 * PI * (6000.0 * 10f64.powf(-t / rt60) + 800.0) / sr).exp();
            acc = a * acc + (1.0 - a) * x;
            ir[c][i] = (acc * if i < fade { i as f64 / (fade - 1) as f64 } else { 1.0 }) as f32;
        }
    }
    let e = ir.iter().map(|v| v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt()).fold(0.0, f64::max);
    for v in ir.iter_mut() { for x in v.iter_mut() { *x /= e as f32; } }
    ir
}

/// Global reverb (mono send -> stereo IR), FFT overlap-add on the CPU. The NV1 had none.
fn reverb(out: &[f32], send: i32) -> Vec<f32> {
    use realfft::RealFftPlanner;
    let ir = make_ir(SR);
    let n_ir = ir[0].len();
    let n = out.len() / 2;
    let pd = (0.02 * SR) as usize;
    let block = 1 << 17;
    let nfft = (block + n_ir - 1).next_power_of_two();
    let mono: Vec<f32> = (0..n).map(|i| 0.5 * (out[2 * i] + out[2 * i + 1])).collect();
    let mut pl = RealFftPlanner::<f32>::new();
    let fwd = pl.plan_fft_forward(nfft);
    let inv = pl.plan_fft_inverse(nfft);
    let m = n + n_ir - 1;
    let scale = send as f32 / 127.0 * 0.9 / nfft as f32;
    let mut wet = vec![vec![0f32; n + nfft]; 2];
    std::thread::scope(|sc| {
        for (c, w) in wet.iter_mut().enumerate() {
            let (fwd, inv, ir, mono) = (fwd.clone(), inv.clone(), &ir[c], &mono);
            sc.spawn(move || {
                let mut buf = fwd.make_input_vec();
                buf[..n_ir].copy_from_slice(ir);
                let mut h = fwd.make_output_vec();
                fwd.process(&mut buf, &mut h).unwrap();
                let mut x = fwd.make_output_vec();
                let mut y = inv.make_output_vec();
                for s in (0..n).step_by(block) {
                    let e = (s + block).min(n);
                    buf.iter_mut().for_each(|v| *v = 0.0);
                    buf[..e - s].copy_from_slice(&mono[s..e]);
                    fwd.process(&mut buf, &mut x).unwrap();
                    for (a, b) in x.iter_mut().zip(&h) { *a *= b; }
                    inv.process(&mut x, &mut y).unwrap();
                    for (i, v) in y.iter().enumerate() { w[s + i] += v * scale; }
                }
            });
        }
    });
    let len = n + pd + n_ir;
    let mut res = vec![0f32; len * 2];
    for i in 0..m.min(len - pd) {
        res[2 * (pd + i)] = wet[0][i];
        res[2 * (pd + i) + 1] = wet[1][i];
    }
    for i in 0..n * 2 { res[i] += out[i]; }
    res
}

pub fn to_wav(out: &[f32]) -> Vec<u8> {
    let n = out.len();
    let mut b = Vec::with_capacity(44 + n * 2);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&((36 + n * 2) as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&44100u32.to_le_bytes());
    b.extend_from_slice(&(44100u32 * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&((n * 2) as u32).to_le_bytes());
    for &x in out { b.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()); }
    b
}
