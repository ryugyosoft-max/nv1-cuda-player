"""NV1 wavetable engine on CUDA.

The whole NVBK sample memory is uploaded to VRAM as int16 (like the NV1 DMA-ing
the bank from system RAM), every note/layer becomes a GPU "voice", and one
kernel renders all voices in parallel (1 thread = 1 voice x 1 output frame,
atomicAdd mix). Optional: per-instrument LFOs (vibrato/tremolo, which the NV1
had in hardware), the NV1's 32-channel limit with voice stealing, and an
add-on FFT reverb (cuFFT; the real chip had no reverb).

usage: python nv1cuda.py BANK.BNK song.mid out.wav [--reverb 40] [--play]
"""
import argparse, time, subprocess
import numpy as np
import cupy as cp
import nv1play as nv

SR = nv.SR
NVF = 11  # floats per voice

KERNEL = r'''
__device__ __forceinline__ double vib_c(double x, double d, double w) {
    // integral of sin(w (t-d)) for t in [d, x]  (0 before the delay)
    if (w <= 0.0 || x <= d) return 0.0;
    return (1.0 - cos(w * (x - d))) / w;
}

extern "C" __global__
void nv1_voices(const short* __restrict__ wt,          // all samples, int16, VRAM
                const long long* __restrict__ vstart,   // prefix sum of frames per voice (nv+1)
                const int nvoices,
                const long long* __restrict__ vparam_i, // out_start, wt_off, ln, ls, ll, n_on, seg0, nseg
                const float* __restrict__ vparam_f,     // att, dec, sus_db, rel, looped, drum,
                                                        // vib_w, vib_d, trem_depth, trem_w, fade_start
                const int* __restrict__ seg_i0,
                const double* __restrict__ seg_pos0,
                const double* __restrict__ seg_inc,
                const float* __restrict__ seg_k,        // vibrato depth (relative pitch, per segment)
                const float* __restrict__ seg_gl,
                const float* __restrict__ seg_gr,
                const long long total,
                const long long out_len,
                float* __restrict__ out)                // interleaved stereo
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    int lo = 0, hi = nvoices - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (vstart[mid] <= gid) lo = mid; else hi = mid - 1;
    }
    const int v = lo;
    const long long i = gid - vstart[v];
    const long long n_total = vstart[v + 1] - vstart[v];
    const long long* P = vparam_i + 8LL * v;
    const float* F = vparam_f + 11LL * v;
    const long long o = P[0] + i;
    if (o >= out_len) return;

    int a = (int)P[6], b = (int)P[6] + (int)P[7] - 1;
    while (a < b) {
        int m = (a + b + 1) >> 1;
        if (seg_i0[m] <= i) a = m; else b = m - 1;
    }
    const double w = F[6], d = F[7];
    double pos = seg_pos0[a] + seg_inc[a] * ((double)(i - seg_i0[a])
                 + (double)seg_k[a] * (vib_c((double)i, d, w) - vib_c((double)seg_i0[a], d, w)));
    const long long ln = P[2], ls = P[3], ll = P[4];
    if (F[4] > 0.5f) {
        if (pos >= (double)(ls + ll)) pos = ls + fmod(pos - ls, (double)ll);
    } else if (pos >= (double)ln) return;
    if (pos < 0.0) pos = 0.0;
    long long ip = (long long)pos;
    float fr = (float)(pos - ip);
    const short* x = wt + P[1];
    float y0 = x[ip] * (1.0f / 32768.0f);
    float y1 = (ip + 1 < ln) ? x[ip + 1] * (1.0f / 32768.0f) : 0.0f;
    float sig = y0 * (1.0f - fr) + y1 * fr;

    const float att = F[0], dec = F[1], sus_db = F[2], rel = F[3];
    const long long n_on = P[5];
    auto env_at = [&](float t) -> float {
        if (t < att) return t / att;
        float db = fmaxf(sus_db, (t - att) / dec * sus_db);
        return powf(10.0f, db / 20.0f);
    };
    float amp;
    if (F[5] < 0.5f && i >= n_on) {
        float lvl = n_on > 0 ? env_at((float)(n_on - 1)) : 0.0f;
        amp = lvl * powf(10.0f, (-100.0f * (float)(i - n_on) / rel) / 20.0f);
    } else {
        amp = env_at((float)i);
    }
    if (F[8] > 0.0f)  // tremolo (LFO2)
        amp *= 1.0f - F[8] * (0.5f - 0.5f * cosf(F[9] * (float)i));
    if (F[10] >= 0.0f && (float)i >= F[10])  // stolen voice: short fade-out
        amp *= (float)(n_total - i) / fmaxf(1.0f, (float)n_total - F[10]);
    float g = sig * amp;
    atomicAdd(&out[2 * o],     g * seg_gl[a]);
    atomicAdd(&out[2 * o + 1], g * seg_gr[a]);
}
'''


def build_wavetable(bank):
    """Pack every referenced sample into one int16 array (the 'VRAM bank')."""
    offs, chunks, pos = {}, [], 0
    for layers in list(bank.melodic.values()) + list(bank.drums.values()):
        for L in layers:
            for sp in L['splits']:
                k = sp['doff']
                if k in offs:
                    continue
                x = bank.pcm(sp)[:-1]
                q = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
                offs[k] = (pos, len(q))
                chunks.append(q); pos += len(q)
    return np.concatenate(chunks), offs


def _vc(x, d, w):
    if w <= 0 or x <= d:
        return 0.0
    return (1 - np.cos(w * (x - d))) / w


def build_voices(bank, midi_path, wt_offs, lfo=True, vib_cents=15.0, voice_limit=0,
                 mute=()):
    notes, ch, total = nv.parse_midi(midi_path)
    out_len = int((total + 6) * SR)
    hh = sorted([(n[3], n[1]) for n in notes if n[0] == 9 and n[1] in (42, 44, 46)])
    choke_at = {}
    for i, (t0, k) in enumerate(hh):
        if k == 46:
            choke_at[t0] = next((tt for tt, kk in hh[i + 1:] if kk in (42, 44, 46)), None)

    vox = []  # one dict per voice (host side)
    for c, key, vel, t_on, t_off in notes:
        if c in mute:
            continue
        drum = c == 9
        prog = -1 if drum else int(ch[c]['prog'].at(t_on))
        layers = bank.drums.get(key) if drum else bank.melodic[prog]
        if not layers:
            continue
        for L in layers:
            sp = next((s for s in L['splits'] if s['kl'] <= key <= s['kh']
                       and s['vl'] <= vel <= s['vh']), None)
            if sp is None:
                continue
            env = L['env']
            woff, ln = wt_offs[sp['doff']]
            looped = sp['ll'] > 0 and sp['fmt'] != 1
            semis = ((sp['tune'] - 0.5) / 100 if drum and not sp.get('keytrack')
                     else key - sp['root'] + sp['tune'] / 100)
            base_inc = sp['rate'] * 2 ** (semis / 12) / SR
            n_on = max(1, int((t_off - t_on) * SR))
            if drum:
                n_total = int(ln / base_inc) + 1
                if key == 46 and choke_at.get(t_on):
                    n_total = min(n_total, int((choke_at[t_on] - t_on) * SR) + 1)
            else:
                n_total = n_on + int(env['rel'] * SR) + 1
                if not looped:
                    n_total = min(n_total, int(ln / base_inc * 1.06) + 2)
            i0 = int(t_on * SR)
            n_total = min(n_total, out_len - i0)
            if n_total <= 0:
                continue
            vox.append(dict(c=c, key=key, vel=vel, prog=prog, drum=drum, env=env, sp=sp,
                            woff=woff, ln=ln, looped=looped, base_inc=base_inc, n_on=n_on,
                            n_total=n_total, i0=i0, t_on=t_on, fade=-1.0, slot=-1))

    # ---- NV1 32-channel allocation (voice stealing) ----
    vox.sort(key=lambda v: v['i0'])
    peak_poly, stolen = 0, 0
    slots = [None] * max(voice_limit, 1)
    if voice_limit > 0:
        for v in vox:
            t = v['i0']
            for s_, u in enumerate(slots):
                if u is not None and u['i0'] + u['n_total'] <= t:
                    slots[s_] = None
            free = [s_ for s_, u in enumerate(slots) if u is None]
            if free:
                s_ = free[0]
            else:  # steal: oldest released voice, else oldest voice
                def rel_at(u):
                    return u['i0'] if u['drum'] else u['i0'] + u['n_on']
                rel = [s_ for s_, u in enumerate(slots) if rel_at(u) <= t]
                pool = rel if rel else range(len(slots))
                s_ = min(pool, key=lambda q: (rel_at(slots[q]) if rel else slots[q]['i0']))
                u = slots[s_]
                cut = max(1, t - u['i0'] + int(0.002 * SR))
                if cut < u['n_total']:
                    u['n_total'] = cut
                    u['fade'] = float(max(0, cut - int(0.002 * SR)))
                stolen += 1
            slots[s_] = v; v['slot'] = s_
    # peak polyphony (after limiting)
    ev = sorted([(v['i0'], 1) for v in vox] +
                [(v['i0'] + (int(v['fade']) if v['fade'] >= 0 else v['n_total']), -1) for v in vox])
    cur = 0
    for _, dlt in ev:
        cur += dlt; peak_poly = max(peak_poly, cur)

    VI, VF, NF = [], [], []
    S_i0, S_pos, S_inc, S_k, S_gl, S_gr = [], [], [], [], [], []
    for v in vox:
        c, drum, env, sp, n_total, t_on = v['c'], v['drum'], v['env'], v['sp'], v['n_total'], v['t_on']
        t_end = t_on + n_total / SR
        # vibrato setup
        vib_rate = env['vib_rate'] if env['vib_rate'] > 0 else 5.5
        w = 2 * np.pi * vib_rate / SR if (lfo and not drum) else 0.0
        d = env['vib_delay'] * SR
        cuts = {0}
        for name in ('bend', 'vol', 'expr', 'pan', 'mod'):
            if drum and name in ('bend', 'mod'):
                continue
            for tc in ch[c][name].t:
                if t_on < tc < t_end:
                    cuts.add(int(np.ceil((tc - t_on) * SR - 1e-9)))
        cuts = sorted(x for x in cuts if x < n_total)
        seg0 = len(S_i0)
        pos = 0.0
        for j, si in enumerate(cuts):
            tt = t_on + si / SR
            bend = 0.0 if drum else ch[c]['bend'].at(tt)
            inc = v['base_inc'] * 2 ** (bend / 12)
            k = 0.0
            if w > 0:
                _, dep = nv.lfo_vibrato(env, ch[c]['mod'].at(tt), vib_cents)
                k = float(dep) * np.log(2) / 12 if dep is not None else 0.0
            vol = (ch[c]['vol'].at(tt) / 127) ** 2 * (ch[c]['expr'].at(tt) / 127) ** 2
            p = min(max(ch[c]['pan'].at(tt) + (sp['pan'] - 64), 0), 127) / 127
            g = vol * env['gain'] * (v['vel'] / 127) ** 2
            S_i0.append(si); S_pos.append(pos); S_inc.append(inc); S_k.append(k)
            S_gl.append(g * np.cos(p * np.pi / 2)); S_gr.append(g * np.sin(p * np.pi / 2))
            nxt = cuts[j + 1] if j + 1 < len(cuts) else n_total
            pos += inc * ((nxt - si) + k * (_vc(nxt, d, w) - _vc(si, d, w)))
        sus_db = 20 * np.log10(max(env['sus'], 1e-5))
        trem = env['trem_depth'] if lfo else 0.0
        VI.append([v['i0'], v['woff'], v['ln'], sp['ls'], sp['ll'], v['n_on'], seg0, len(cuts)])
        VF.append([max(1, int(env['att'] * SR)), max(1.0, env['dec'] * SR), sus_db,
                   max(1.0, env['rel'] * SR), float(v['looped']), float(drum),
                   w, d, trem, 2 * np.pi * env['trem_rate'] / SR, v['fade']])
        NF.append(n_total)
    meta = [dict(t=round(v['t_on'], 4), d=round(v['n_total'] / SR, 4),
                 r=round(v['n_on'] / SR, 4), c=v['c'], k=v['key'], v=v['vel'],
                 p=v['prog'], s=v['slot']) for v in vox]
    return dict(VI=np.array(VI, np.int64).reshape(-1, 8), VF=np.array(VF, np.float32).reshape(-1, NVF),
                NF=np.array(NF, np.int64), S_i0=np.array(S_i0, np.int32),
                S_pos=np.array(S_pos, np.float64), S_inc=np.array(S_inc, np.float64),
                S_k=np.array(S_k, np.float32),
                S_gl=np.array(S_gl, np.float32), S_gr=np.array(S_gr, np.float32),
                out_len=out_len, meta=meta, peak_poly=peak_poly, stolen=stolen,
                programs={c: int(ch[c]['prog'].at(0)) for c in range(16)})


def gpu_reverb(out_d, send, predelay=0.02, block=1 << 17):
    """Overlap-add FFT convolution on the GPU, block-batched to keep VRAM low."""
    ir = nv.make_ir()
    n_ir = len(ir)
    pd = int(predelay * SR)
    nfft = 1 << (block + n_ir - 1).bit_length()
    mono = out_d.mean(axis=1)
    nblk = -(-len(mono) // block)
    x = cp.zeros(nblk * block, cp.float32); x[:len(mono)] = mono
    L = nblk * block + nfft
    wet = cp.zeros((L, 2), cp.float32)
    H = cp.fft.rfft(cp.asarray(ir.T, cp.float32), nfft, axis=1)
    batch = 4
    for k0 in range(0, nblk, batch):
        kb = min(batch, nblk - k0)
        X = cp.fft.rfft(x[k0 * block:(k0 + kb) * block].reshape(kb, block), nfft, axis=1)
        for c in range(2):
            y = cp.fft.irfft(X * H[c][None, :], nfft, axis=1)
            for j in range(kb):
                s = (k0 + j) * block
                wet[s:s + nfft, c] += y[j]
            del y
        del X
    del x, H
    res = cp.zeros((len(out_d) + pd + n_ir, 2), cp.float32)
    m = len(out_d) + n_ir - 1
    res[pd:pd + m] = wet[:m] * (send / 127 * 0.9)
    res[:len(out_d)] += out_d
    del wet
    cp.get_default_memory_pool().free_all_blocks()
    return res


_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = cp.RawKernel(KERNEL, 'nv1_voices', options=('-std=c++17',))
    return _kernel


def _render(bank, offs, wt_d, midi_path, gain=0.35, reverb=0, verbose=False, **opts):
    t0 = time.perf_counter()
    V = build_voices(bank, midi_path, offs, **opts)
    t1 = time.perf_counter()
    mp = cp.get_default_memory_pool()
    nvox = len(V['NF'])
    if nvox == 0:
        return np.zeros((SR, 2), np.float32), 0.0, dict(voices=0, mframes=0, prep=t1 - t0,
                                                         kernel_ms=0, post_ms=0, peak_poly=0,
                                                         stolen=0), V
    vstart = np.concatenate(([0], np.cumsum(V['NF']))).astype(np.int64)
    total = int(vstart[-1])
    args = [cp.asarray(a) for a in (V['VI'].ravel(), V['VF'].ravel(), V['S_i0'], V['S_pos'],
                                     V['S_inc'], V['S_k'], V['S_gl'], V['S_gr'])]
    vstart_d = cp.asarray(vstart)
    out_d = cp.zeros((V['out_len'], 2), cp.float32)
    k = _get_kernel()
    threads = 256
    blocks = (total + threads - 1) // threads
    cp.cuda.Device().synchronize(); t2 = time.perf_counter()
    k((blocks,), (threads,), (wt_d, vstart_d, np.int32(nvox), *args,
                              np.int64(total), np.int64(V['out_len']), out_d))
    cp.cuda.Device().synchronize(); t3 = time.perf_counter()
    del args, vstart_d
    out_d *= gain
    nz = cp.nonzero(cp.abs(out_d).max(axis=1) > 1e-4)[0]
    if len(nz):
        out_d = out_d[:int(nz[-1]) + SR // 2]
    peak = float(cp.abs(out_d).max())
    if peak > 0.98:
        out_d *= 0.98 / peak
    if reverb > 0:
        out_d = gpu_reverb(out_d, reverb)
        nz = cp.nonzero(cp.abs(out_d).max(axis=1) > 1e-4)[0]
        out_d = out_d[:int(nz[-1]) + 1]
        p2 = float(cp.abs(out_d).max())
        if p2 > 0.98:
            out_d *= 0.98 / p2
    cp.cuda.Device().synchronize(); t4 = time.perf_counter()
    out = cp.asnumpy(out_d)
    del out_d
    mp.free_all_blocks()
    stats = dict(voices=nvox, mframes=total / 1e6, prep=t1 - t0, kernel_ms=(t3 - t2) * 1e3,
                 post_ms=(t4 - t3) * 1e3, peak_poly=V['peak_poly'], stolen=V['stolen'])
    if verbose:
        print('voices            : %d (%d segments), %.1f M voice-frames, peak poly %d, stolen %d'
              % (nvox, len(V['S_i0']), total / 1e6, V['peak_poly'], V['stolen']))
        print('host prep         : %.2f s' % (t1 - t0))
        print('GPU voice kernel  : %.1f ms  (%d blocks x %d threads)' % ((t3 - t2) * 1e3, blocks, threads))
        print('GPU post%s : %.1f ms' % ('+reverb' if reverb else '       ', (t4 - t3) * 1e3))
    return out, peak, stats, V


class Engine:
    """Keeps one NV1 bank resident in VRAM and renders MIDI files with it."""
    def __init__(s, bank_path):
        s.bank = nv.load_bank(bank_path)
        wt, s.offs = build_wavetable(s.bank)
        s.wt_bytes, s.wt_len = wt.nbytes, len(wt)
        s.wt_d = cp.asarray(wt)                 # <- the bank lives in VRAM
        s.stats = {}
        s.voices = None
        # DLS sets (gm.dls) are mastered ~8 dB quieter than the NV1 banks
        s.gain = 0.35 * (2.6 if bank_path.lower().endswith('.dls') else 1.0)

    def render(s, midi_path, reverb=0, gain=None, verbose=False, **opts):
        gain = s.gain if gain is None else gain
        out, peak, s.stats, V = _render(s.bank, s.offs, s.wt_d, midi_path, gain, reverb,
                                        verbose, **opts)
        s.stats['wt_mb'] = s.wt_bytes / 2**20
        s.voices = V
        return out


def render_gpu(bank, midi_path, gain=0.35, reverb=0, verbose=True, **opts):
    wt, offs = build_wavetable(bank)
    if verbose:
        print('wavetable in VRAM : %.1f MB int16 (%d samples)' % (wt.nbytes / 2**20, len(wt)))
    out, peak, _, _ = _render(bank, offs, cp.asarray(wt), midi_path, gain, reverb, verbose, **opts)
    return out, peak


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('bank'); ap.add_argument('midi'); ap.add_argument('out')
    ap.add_argument('--reverb', type=int, default=0)
    ap.add_argument('--no-lfo', action='store_true')
    ap.add_argument('--vib-cents', type=float, default=15.0)
    ap.add_argument('--voices', type=int, default=32, help='voice limit (0 = unlimited)')
    ap.add_argument('--play', action='store_true')
    a = ap.parse_args()
    out, peak = render_gpu(nv.load_bank(a.bank), a.midi, reverb=a.reverb, lfo=not a.no_lfo,
                           vib_cents=a.vib_cents, voice_limit=a.voices)
    nv.write_wav(a.out, out)
    print('wrote %s  %.1fs' % (a.out, len(out) / SR))
    if a.play:
        subprocess.run(['ffplay', '-nodisp', '-autoexit', '-loglevel', 'error', a.out])
