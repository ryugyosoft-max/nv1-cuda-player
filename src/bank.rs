//! Sound banks: NVIDIA NV1 NVBK (.BNK) and DLS Level 1 (Windows gm.dls).
//! Port of nv1play.Bank and dlsbank.DLSBank.
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Env {
    pub att: f64, pub dec: f64, pub sus: f64, pub rel: f64, pub gain: f64,
    pub vib_depth: f64, pub vib_delay: f64, pub vib_rate: f64,
    pub trem_depth: f64, pub trem_rate: f64,
    pub vib_cents_abs: Option<f64>, // DLS: absolute LFO->pitch depth (cents)
    pub mod_cents: f64,             // CC1 -> vibrato depth (cents at 127)
}

#[derive(Clone, Debug)]
pub struct Split {
    pub kl: u16, pub kh: u16, pub vl: u16, pub vh: u16,
    pub tune: f64, pub root: i32, pub pan: i32,
    pub ls: i64, pub ll: i64, pub fmt: u32, pub rate: f64,
    pub doff: usize, pub keytrack: bool,
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub env: Env,
    pub splits: Vec<Split>,
}

pub struct Bank {
    pub melodic: HashMap<u8, Vec<Layer>>,
    pub drums: HashMap<u8, Vec<Layer>>,
    pub is_dls: bool,
    /// decoded int16 samples per data offset
    pub pcm: HashMap<usize, Vec<i16>>,
}

fn u16le(d: &[u8], o: usize) -> u16 { u16::from_le_bytes([d[o], d[o + 1]]) }
fn i16le(d: &[u8], o: usize) -> i16 { i16::from_le_bytes([d[o], d[o + 1]]) }
fn u32le(d: &[u8], o: usize) -> u32 { u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) }
fn i32le(d: &[u8], o: usize) -> i32 { i32::from_le_bytes(d[o..o + 4].try_into().unwrap()) }

fn mulaw(b: u8) -> i16 {
    let u = (!b) as i32 & 0xff;
    let mag = ((((u & 0x0f) << 3) + 0x84) << ((u >> 4) & 7)) - 0x84;
    (if u & 0x80 != 0 { -mag } else { mag }) as i16
}

pub fn load(path: &str) -> Result<Bank, String> {
    let d = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if path.to_lowercase().ends_with(".dls") { dls(&d) } else { nvbk(&d) }
}

// ---------------------------------------------------------------- NVBK
fn nvbk(d: &[u8]) -> Result<Bank, String> {
    let mut lists: HashMap<[u8; 4], usize> = HashMap::new();
    let mut o = 0x3c;
    while o + 8 <= d.len() {
        let sz = u32le(d, o + 4) as usize;
        if &d[o..o + 4] == b"LIST" {
            lists.insert(d[o + 8..o + 12].try_into().unwrap(), o + 12);
        }
        if &d[o + 8..o + 12] == b"nvld" { break; }
        o += 8 + sz + (sz & 1);
    }
    let g = |k: &[u8; 4]| lists.get(k).copied().ok_or("not an NV1 bank".to_string());
    let (lp0, ll0, lm0, ld0) = (g(b"nvlp")?, g(b"nvll")?, g(b"nvlm")?, g(b"nvld")?);
    let mut b = Bank { melodic: HashMap::new(), drums: HashMap::new(), is_dls: false, pcm: HashMap::new() };
    let mut o = lp0;
    loop {
        let e = ll0 + u32le(d, o) as usize;
        o += 4;
        if e + 12 > d.len() || &d[e..e + 4] != b"nvly" { break; }
        let (kind, num, n) = (d[e + 8], d[e + 9], u16le(d, e + 10) as usize);
        let layers: Vec<Layer> = (0..n).map(|i| nv_layer(d, lm0 + u32le(d, e + 12 + 4 * i) as usize)).collect();
        if kind != 0 { b.drums.insert(num, layers); } else { b.melodic.insert(num, layers); }
    }
    // decode every referenced sample
    let mut fmts: HashMap<usize, u32> = HashMap::new();
    for L in b.melodic.values().chain(b.drums.values()).flatten() {
        for sp in &L.splits { fmts.insert(sp.doff, sp.fmt); }
    }
    for (doff, fmt) in fmts {
        let o = ld0 + doff;
        let n = u32le(d, o + 4) as usize;
        let raw = &d[o + 8..o + 8 + n];
        let x: Vec<i16> = match fmt {
            0 => (0..n / 2).map(|i| i16le(raw, 2 * i)).collect(),
            1 => raw.iter().map(|&c| mulaw(c)).collect(),
            _ => raw.iter().map(|&c| ((c as i32 - 128) * 256) as i16).collect(),
        };
        b.pcm.insert(doff, x);
    }
    Ok(b)
}

fn nv_layer(d: &[u8], o: usize) -> Layer {
    let sz = u32le(d, o + 4) as usize;
    let ms = &d[o + 8..o + 8 + sz];
    let (att, dec, sus, rel) = (u32le(ms, 2), u32le(ms, 6), u32le(ms, 10), u32le(ms, 14));
    let gain = u16le(ms, 64) as f64 / 1024.0;
    let vdep = (i32le(ms, 18) as f64).abs() / 2f64.powi(31);
    let (vdly, vrate) = (u32le(ms, 22), u32le(ms, 26));
    let (tdep, trate) = (u32le(ms, 38), u32le(ms, 42));
    let env = Env {
        att: att as f64 / 65536.0 / 1000.0, dec: dec as f64 / 65536.0 / 1000.0,
        sus: sus as f64 / 2f64.powi(32), rel: rel as f64 / 65536.0 / 1000.0, gain,
        vib_depth: vdep, vib_delay: vdly as f64 / 65536.0 / 1000.0, vib_rate: vrate as f64 / 65536.0,
        trem_depth: if trate != 0 { tdep as f64 / 2f64.powi(32) } else { 0.0 },
        trem_rate: trate as f64 / 65536.0,
        vib_cents_abs: None, mod_cents: 50.0,
    };
    let o2 = o + 8 + sz + (sz & 1);
    let lsz = u32le(d, o2 + 4) as usize;
    let (mut p, end) = (o2 + 12, o2 + 8 + lsz);
    let mut splits = vec![];
    while p < end {
        let sz = u32le(d, p + 4) as usize;
        let q = p + 8;
        let fmt = u32le(d, q + 30);
        let bps = if fmt == 0 { 2 } else { 1 };
        let mut ll = u32le(d, q + 26);
        if ll == 0xffffffff { ll = 0; }
        splits.push(Split {
            kl: d[q] as u16, kh: d[q + 1] as u16, vl: d[q + 2] as u16, vh: d[q + 3] as u16,
            tune: i32le(d, q + 12) as f64 / 2f64.powi(24), root: d[q + 16] as i32, pan: d[q + 17] as i32,
            ls: (u32le(d, q + 22) / bps) as i64, ll: (ll / bps) as i64, fmt,
            rate: u32le(d, q + 34) as f64 / 65536.0, doff: u32le(d, q + 38) as usize, keytrack: false,
        });
        p += 8 + sz + (sz & 1);
    }
    Layer { env, splits }
}

// ---------------------------------------------------------------- DLS
const SRC_NONE: u16 = 0; const SRC_LFO: u16 = 1; const CTL_CC1: u16 = 0x81;
const DST_ATTEN: u16 = 1; const DST_PITCH: u16 = 3; const DST_PAN: u16 = 4;
const DST_LFO_FREQ: u16 = 0x104; const DST_LFO_DELAY: u16 = 0x105;
const DST_EG1_ATT: u16 = 0x206; const DST_EG1_DEC: u16 = 0x207;
const DST_EG1_REL: u16 = 0x209; const DST_EG1_SUS: u16 = 0x20A;

/// (id, data offset, size, list type)
fn chunks(d: &[u8], mut o: usize, end: usize) -> Vec<([u8; 4], usize, usize, Option<[u8; 4]>)> {
    let mut v = vec![];
    while o + 8 <= end.min(d.len()) {
        let id: [u8; 4] = d[o..o + 4].try_into().unwrap();
        let sz = u32le(d, o + 4) as usize;
        let typ = if &id == b"LIST" || &id == b"RIFF" { Some(d[o + 8..o + 12].try_into().unwrap()) } else { None };
        v.push((id, o + 8, sz, typ));
        o += 8 + sz + (sz & 1);
    }
    v
}
fn sub(d: &[u8], o: usize, end: usize) -> HashMap<[u8; 4], (usize, usize)> {
    chunks(d, o, end).into_iter().map(|(c, oo, ss, t)| (t.unwrap_or(c), (oo, ss))).collect()
}

#[derive(Default, Clone)]
struct Art { k: HashMap<u16, i32>, vib: Option<f64>, vib_cc1: Option<f64> }

fn art(d: &[u8], o: usize, sz: usize) -> Art {
    let mut a = Art::default();
    for (c, oo, _, _) in chunks(d, o + 4, o + sz) {
        if &c != b"art1" { continue; }
        let (cb, n) = (u32le(d, oo) as usize, u32le(d, oo + 4) as usize);
        for i in 0..n {
            let b = oo + cb + 12 * i;
            let (src, ctl, dst, scale) = (u16le(d, b), u16le(d, b + 2), u16le(d, b + 4), i32le(d, b + 8));
            if src == SRC_NONE && ctl == SRC_NONE {
                a.k.insert(dst, scale);
            } else if src == SRC_LFO && dst == DST_PITCH {
                if ctl == CTL_CC1 { a.vib_cc1 = Some(scale as f64 / 65536.0) } else { a.vib = Some(scale as f64 / 65536.0) }
            } else if src == SRC_LFO && dst == DST_ATTEN && ctl == SRC_NONE {
                // tremolo: not used by the engine
            }
        }
    }
    a
}

fn tc(v: Option<i32>) -> f64 {
    match v { None | Some(i32::MIN) => 0.0, Some(v) => 2f64.powf(v as f64 / 65536.0 / 1200.0) }
}

struct Wsmp { unity: u16, fine: i16, gain_db: f64, ls: i64, ll: i64 }
fn wsmp(d: &[u8], o: usize) -> Wsmp {
    let cb = u32le(d, o) as usize;
    let nloops = u32le(d, o + 16);
    let (ls, ll) = if nloops != 0 { (u32le(d, o + cb + 8) as i64, u32le(d, o + cb + 12) as i64) } else { (0, 0) };
    Wsmp { unity: u16le(d, o + 4), fine: i16le(d, o + 6), gain_db: i32le(d, o + 8) as f64 / 655360.0, ls, ll }
}

fn dls(d: &[u8]) -> Result<Bank, String> {
    if &d[0..4] != b"RIFF" || &d[8..12] != b"DLS " { return Err("not a DLS file".into()); }
    let mut ptbl = vec![];
    let mut wvpl0 = 0;
    let mut ins = vec![];
    for (c, o, sz, t) in chunks(d, 12, d.len()) {
        if &c == b"ptbl" {
            let (cb, n) = (u32le(d, o) as usize, u32le(d, o + 4) as usize);
            ptbl = (0..n).map(|i| u32le(d, o + cb + 4 * i) as usize).collect();
        } else if t == Some(*b"wvpl") {
            wvpl0 = o + 4;
        } else if t == Some(*b"lins") {
            ins = chunks(d, o + 4, o + sz).into_iter()
                .filter(|(c, _, _, t)| c == b"LIST" && *t == Some(*b"ins ")).map(|x| (x.1, x.2)).collect();
        }
    }
    let mut b = Bank { melodic: HashMap::new(), drums: HashMap::new(), is_dls: true, pcm: HashMap::new() };
    for (o, sz) in ins {
        let s = sub(d, o + 4, o + sz);
        let ih = s[b"insh"].0;
        let (bank, prog) = (u32le(d, ih + 4), u32le(d, ih + 8));
        let drum = bank & 0x8000_0000 != 0;
        if (bank >> 8) & 0x7f != 0 || bank & 0x7f != 0 { continue; } // GS variations
        if drum && prog != 0 { continue; } // Standard kit only
        let ins_art = s.get(b"lart").map(|&(o, z)| art(d, o, z)).unwrap_or_default();
        let mut layers = vec![];
        let (ro, rsz) = s[b"lrgn"];
        for (_, oo, ss, t) in chunks(d, ro + 4, ro + rsz) {
            if t != Some(*b"rgn ") { continue; }
            let r = sub(d, oo + 4, oo + ss);
            let h = r[b"rgnh"].0;
            let (kl, kh, vl, vh) = (u16le(d, h), u16le(d, h + 2), u16le(d, h + 4), u16le(d, h + 6));
            let widx = u32le(d, r[b"wlnk"].0 + 8) as usize;
            // wave
            let wo = wvpl0 + ptbl[widx];
            let wsz = u32le(d, wo + 4) as usize;
            let ws_ = sub(d, wo + 12, wo + 8 + wsz);
            let fo = ws_[b"fmt "].0;
            let (rate, bits) = (u32le(d, fo + 4), u16le(d, fo + 14));
            let (doff, dlen) = ws_[b"data"];
            let ws = if let Some(&(o, _)) = r.get(b"wsmp") { wsmp(d, o) } else { wsmp(d, ws_[b"wsmp"].0) };
            let mut a = ins_art.clone();
            if let Some(&(o, z)) = r.get(b"lart") {
                let ra = art(d, o, z);
                a.k.extend(ra.k);
                if ra.vib.is_some() { a.vib = ra.vib; }
                if ra.vib_cc1.is_some() { a.vib_cc1 = ra.vib_cc1; }
            }
            // envelope
            let att = tc(a.k.get(&DST_EG1_ATT).copied());
            let dec = tc(a.k.get(&DST_EG1_DEC).copied());
            let rel = tc(a.k.get(&DST_EG1_REL).copied());
            let sus_pct = *a.k.get(&DST_EG1_SUS).unwrap_or(&(1000 << 16)) as f64 / 65536.0 / 10.0;
            let sus_db = -96.0 * (1.0 - sus_pct.clamp(0.0, 100.0) / 100.0);
            let dec_to_sus = if sus_db < 0.0 { dec * (-sus_db / 96.0).min(1.0) } else { 0.0 };
            let lfo_hz = a.k.get(&DST_LFO_FREQ)
                .map(|&v| 440.0 * 2f64.powf((v as f64 / 65536.0 - 6900.0) / 1200.0)).unwrap_or(5.0);
            let env = Env {
                att, dec: dec_to_sus.max(1e-4), sus: 10f64.powf(sus_db / 20.0), rel: rel * 100.0 / 96.0,
                gain: 10f64.powf(ws.gain_db / 20.0), vib_depth: 0.0,
                vib_delay: tc(a.k.get(&DST_LFO_DELAY).copied()), vib_rate: lfo_hz,
                trem_depth: 0.0, trem_rate: 0.0,
                vib_cents_abs: Some(a.vib.unwrap_or(0.0)), mod_cents: a.vib_cc1.unwrap_or(50.0),
            };
            let pan_pct = *a.k.get(&DST_PAN).unwrap_or(&0) as f64 / 65536.0 / 10.0;
            let sp = Split {
                kl, kh, vl, vh, tune: ws.fine as f64, root: ws.unity as i32,
                pan: (64.0 + pan_pct * 127.0 / 100.0).round_ties_even() as i32, ls: ws.ls, ll: ws.ll,
                fmt: if bits == 16 { 0 } else { 3 }, rate: rate as f64, doff, keytrack: true,
            };
            if !b.pcm.contains_key(&doff) {
                let raw = &d[doff..doff + dlen];
                let x: Vec<i16> = if bits == 16 {
                    (0..dlen / 2).map(|i| i16le(raw, 2 * i)).collect()
                } else {
                    raw.iter().map(|&c| ((c as i32 - 128) * 256) as i16).collect()
                };
                b.pcm.insert(doff, x);
            }
            layers.push(Layer { env, splits: vec![sp] });
        }
        if drum {
            for L in &layers {
                let sp = &L.splits[0];
                for k in sp.kl..=sp.kh.min(127) {
                    b.drums.entry(k as u8).or_default().push(L.clone());
                }
            }
        } else {
            b.melodic.insert(prog as u8, layers);
        }
    }
    Ok(b)
}
