"""NV1 (Diamond Edge 3D) wavetable software renderer.

Reads the NVidia NVBK bank format (NVMIDISM.BNK / NVMIDILG.BNK) and renders a
Standard MIDI File to WAV.

Bank layout as read by this loader (all little-endian):
  RIFF 'NVBK' > 'nvbk' chunk, containing:
    LIST INFO
    LIST nvlp  : u32 offsets (relative to nvll data) of 189 'nvly' entries
                 0..127 = GM programs, 128..188 = drum notes 27..87
    LIST nvll  : 'nvly' { u8 kind(0=melodic,1=drum), u8 prog/note, u16 nlayers,
                          u32 layer_off[nlayers] (relative to nvlm data) }
    LIST nvlm  : per layer: 'nvms' (74 bytes, envelope/gain) + LIST nvls of 'nvsp'
                 nvms: u16 ?, u32 attack_ms(16.16), u32 decay_ms(16.16),
                       u32 sustain(0..2^32), u32 release_ms(16.16), ... ,
                       u16 @64 gain (1024 = 1.0)
                 nvsp (42 bytes): u8 keylo,keyhi,vello,velhi; u32 0; u32 len;
                       s32 tune (Q8.24; samples are in tune without it -> treated as cents); u8 root; u8 pan; u16 0; u16 0;
                       u32 loopstart; u32 looplen; u32 fmt; u32 rate(16.16 Hz);
                       u32 data_off (relative to nvld data, points at 'data')
                 fmt 0 = 16-bit signed PCM (len/loop in bytes), 1 = 8-bit mu-law, 3 = 8-bit unsigned
    LIST nvld  : 'data' chunks
"""
import struct, sys, wave, argparse
import numpy as np
import mido

SR = 44100


class Bank:
    def __init__(s, path):
        d = s.d = open(path, 'rb').read()
        lists = {}
        o = 0x3c
        while o + 8 <= len(d):
            cid = d[o:o + 4]; sz = struct.unpack_from('<I', d, o + 4)[0]
            if cid == b'LIST':
                lists[d[o + 8:o + 12]] = o + 12
            if d[o + 8:o + 12] == b'nvld':
                break
            o += 8 + sz + (sz & 1)
        lp0, ll0, lm0, s.ld0 = lists[b'nvlp'], lists[b'nvll'], lists[b'nvlm'], lists[b'nvld']
        s.melodic = {}
        s.drums = {}
        o = lp0
        while True:
            po = struct.unpack_from('<I', d, o)[0]; o += 4
            e = ll0 + po
            if d[e:e + 4] != b'nvly':
                break
            kind, num, n = struct.unpack_from('<BBH', d, e + 8)
            offs = struct.unpack_from('<%dI' % n, d, e + 12)
            layers = [s._layer(lm0 + x) for x in offs]
            (s.drums if kind else s.melodic)[num] = layers
        s._cache = {}

    def _layer(s, o):
        d = s.d
        sz = struct.unpack_from('<I', d, o + 4)[0]
        ms = d[o + 8:o + 8 + sz]
        att, dec, sus, rel = struct.unpack_from('<IIII', ms, 2)
        gain = struct.unpack_from('<H', ms, 64)[0] / 1024.0
        # LFO1 = vibrato (depth s32 Q31 @18, delay ms 16.16 @22, rate Hz 16.16 @26)
        # LFO2 = tremolo (depth u32 Q32 @38, rate Hz 16.16 @42), present when set
        vdep = abs(struct.unpack_from('<i', ms, 18)[0]) / 2**31
        vdly, vrate = struct.unpack_from('<II', ms, 22)
        tdep, trate = struct.unpack_from('<II', ms, 38)
        env = dict(att=att / 65536 / 1000, dec=dec / 65536 / 1000,
                   sus=sus / 2**32, rel=rel / 65536 / 1000, gain=gain,
                   vib_depth=vdep, vib_delay=vdly / 65536 / 1000, vib_rate=vrate / 65536,
                   trem_depth=tdep / 2**32 if trate else 0.0, trem_rate=trate / 65536)
        o2 = o + 8 + sz + (sz & 1)
        lsz = struct.unpack_from('<I', d, o2 + 4)[0]
        p, end = o2 + 12, o2 + 8 + lsz
        splits = []
        while p < end:
            sz = struct.unpack_from('<I', d, p + 4)[0]
            (kl, kh, vl, vh, _, ln, tune, root, pan, _, _, ls, ll, fmt, rate,
             doff) = struct.unpack_from('<BBBBIIiBBHHIIIII', d, p + 8)
            bps = 2 if fmt == 0 else 1
            if ll == 0xffffffff:
                ll = 0
            splits.append(dict(kl=kl, kh=kh, vl=vl, vh=vh, tune=tune / 2**24, root=root,
                               pan=pan, ls=ls // bps, ll=ll // bps, fmt=fmt,
                               rate=rate / 65536, doff=doff))
            p += 8 + sz + (sz & 1)
        return dict(env=env, splits=splits)

    def pcm(s, sp):
        k = sp['doff']
        if k not in s._cache:
            o = s.ld0 + k
            n = struct.unpack_from('<I', s.d, o + 4)[0]
            raw = s.d[o + 8:o + 8 + n]
            if sp['fmt'] == 0:
                x = np.frombuffer(raw, '<i2').astype(np.float32) / 32768
            elif sp['fmt'] == 1:  # G.711 mu-law
                u = ~np.frombuffer(raw, np.uint8).astype(np.int32) & 0xff
                mag = (((u & 0x0f) << 3) + 0x84 << ((u >> 4) & 7)) - 0x84
                x = np.where(u & 0x80, -mag, mag).astype(np.float32) / 32768
            else:
                x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
            s._cache[k] = np.append(x, 0.0).astype(np.float32)
        return s._cache[k]


def load_bank(path):
    """NV1 .BNK or DLS (.dls, e.g. Windows gm.dls)."""
    if path.lower().endswith('.dls'):
        import dlsbank
        return dlsbank.DLSBank(path)
    return Bank(path)


class Timeline:
    """Piecewise-constant controller value over time."""
    def __init__(s, init):
        s.t = [0.0]; s.v = [init]

    def set(s, t, v):
        if t == s.t[-1]:
            s.v[-1] = v
        else:
            s.t.append(t); s.v.append(v)

    def at(s, t):
        return s.v[np.searchsorted(s.t, t, 'right') - 1]

    def sample(s, times):
        idx = np.searchsorted(np.array(s.t), times, 'right') - 1
        return np.array(s.v, dtype=np.float64)[idx]


def parse_midi(path):
    mf = mido.MidiFile(path)
    t = 0.0
    ch = [dict(prog=Timeline(0), vol=Timeline(100), expr=Timeline(127), pan=Timeline(64),
               bend=Timeline(0.0), mod=Timeline(0), sus=False, rpn=[127, 127], brange=2.0)
          for _ in range(16)]
    active = {}
    sustained = {}
    notes = []

    def end_note(c, n, t):
        if (c, n) in active:
            st, vel = active.pop((c, n))
            notes.append([c, n, vel, st, t])

    for msg in mf:
        t += msg.time
        if msg.is_meta:
            continue
        c = getattr(msg, 'channel', None)
        if msg.type == 'note_on' and msg.velocity > 0:
            end_note(c, msg.note, t)
            sustained.pop((c, msg.note), None)
            active[(c, msg.note)] = (t, msg.velocity)
        elif msg.type in ('note_off', 'note_on'):
            if ch[c]['sus'] and (c, msg.note) in active:
                sustained[(c, msg.note)] = True
            else:
                end_note(c, msg.note, t)
        elif msg.type == 'program_change':
            ch[c]['prog'].set(t, msg.program)
        elif msg.type == 'pitchwheel':
            ch[c]['bend'].set(t, msg.pitch / 8192 * ch[c]['brange'])
        elif msg.type == 'control_change':
            cc, v = msg.control, msg.value
            if cc == 7: ch[c]['vol'].set(t, v)
            elif cc == 11: ch[c]['expr'].set(t, v)
            elif cc == 10: ch[c]['pan'].set(t, v)
            elif cc == 1: ch[c]['mod'].set(t, v)
            elif cc == 101: ch[c]['rpn'][0] = v
            elif cc == 100: ch[c]['rpn'][1] = v
            elif cc == 6 and ch[c]['rpn'] == [0, 0]: ch[c]['brange'] = float(v)
            elif cc == 64:
                on = v >= 64
                if ch[c]['sus'] and not on:
                    for (cc_, n) in list(sustained):
                        if cc_ == c:
                            sustained.pop((cc_, n)); end_note(c, n, t)
                ch[c]['sus'] = on
            elif cc in (120, 123):
                for (cc_, n) in list(active):
                    if cc_ == c: end_note(c, n, t)
    for (c, n) in list(active):
        end_note(c, n, t)
    return notes, ch, t


def envelope(env, n_on, n_total, drum):
    """dB-linear ADSR. Returns amplitude per output sample."""
    out = np.empty(n_total, np.float32)
    a = max(1, int(env['att'] * SR))
    t = np.arange(n_total, dtype=np.float32)
    sus_db = 20 * np.log10(max(env['sus'], 1e-5))  # floor at -100 dB
    dec_n = max(1.0, env['dec'] * SR)
    # attack (linear amplitude), then decay toward sustain in dB
    db = np.where(t < a, 0.0, np.maximum(sus_db, (t - a) / dec_n * sus_db))
    amp = np.where(t < a, t / a, 10 ** (db / 20)).astype(np.float32)
    if not drum and n_on < n_total:
        lvl = amp[n_on - 1] if n_on > 0 else 0.0
        rel_n = max(1.0, env['rel'] * SR)
        tr = t[n_on:] - n_on
        amp[n_on:] = lvl * 10 ** ((-100.0 * tr / rel_n) / 20)
    out[:] = amp
    return out


def lfo_vibrato(env, mod, vib_cents):
    """Vibrato rate (Hz) and depth (semitones; scalar or per-sample array).
    Bank depth (0..1) x vib_cents is always on; CC1 adds up to 50 cents (GM style)."""
    if 'vib_cents_abs' in env:  # DLS: absolute depth from the articulation
        base = env['vib_cents_abs'] / 100
    else:
        base = env['vib_depth'] * vib_cents / 100 if env['vib_rate'] > 0 else 0.0
    depth = base + np.asarray(mod, dtype=np.float64) / 127 * env.get('mod_cents', 50.0) / 100
    if not np.any(depth > 0):
        return None, None
    rate = env['vib_rate'] if env['vib_rate'] > 0 else 5.5
    return rate, depth


def render(bank, midi_path, gain=0.35, lfo=True, vib_cents=15.0):
    notes, ch, total = parse_midi(midi_path)
    out = np.zeros((int((total + 6) * SR), 2), np.float32)
    # hi-hat choke: closed/pedal (42,44) cut open (46)
    choke_at = {}
    hh = sorted([(n[3], n[1]) for n in notes if n[0] == 9 and n[1] in (42, 44, 46)])
    for i, (t0, k) in enumerate(hh):
        if k == 46:
            nxt = next((tt for tt, kk in hh[i + 1:] if kk in (42, 44, 46)), None)
            choke_at[t0] = nxt
    for c, key, vel, t_on, t_off in notes:
        drum = c == 9
        if drum:
            layers = bank.drums.get(key)
            if not layers:
                continue
        else:
            layers = bank.melodic[int(ch[c]['prog'].at(t_on))]
        for L in layers:
            sp = next((s for s in L['splits'] if s['kl'] <= key <= s['kh']
                       and s['vl'] <= vel <= s['vh']), None)
            if sp is None:
                continue
            env = L['env']
            x = bank.pcm(sp)
            ln = len(x) - 1
            looped = sp['ll'] > 0 and sp['fmt'] != 1
            if drum and not sp.get('keytrack'):
                semis = (sp['tune'] - 0.5) / 100
            else:
                semis = key - sp['root'] + sp['tune'] / 100
            base_inc = sp['rate'] * 2 ** (semis / 12) / SR
            n_on = max(1, int((t_off - t_on) * SR))
            if drum:
                n_total = int(ln / base_inc) + 1
                if key == 46 and choke_at.get(t_on):
                    n_total = min(n_total, int((choke_at[t_on] - t_on) * SR) + 1)
            else:
                rel_n = int(env['rel'] * SR) + 1
                n_total = n_on + rel_n
                if not looped:
                    n_total = min(n_total, int(ln / base_inc * 1.06) + 2)
            i0 = int(t_on * SR)
            n_total = min(n_total, len(out) - i0)
            if n_total <= 0:
                continue
            times = t_on + np.arange(n_total) / SR
            bend = ch[c]['bend'].sample(times)
            inc = base_inc * 2 ** (bend / 12) if not drum else np.full(n_total, base_inc)
            if lfo and not drum:
                vr, vd = lfo_vibrato(env, ch[c]['mod'].sample(times), vib_cents)
                if vr is not None:
                    k = vd * np.log(2) / 12
                    i = np.arange(n_total); d = int(env['vib_delay'] * SR)
                    inc = inc * (1 + np.where(i >= d, k * np.sin(2 * np.pi * vr / SR * (i - d)), 0.0))
            pos = np.concatenate(([0.0], np.cumsum(inc)[:-1]))
            if looped:
                le = sp['ls'] + sp['ll']
                over = pos >= le
                pos[over] = sp['ls'] + np.mod(pos[over] - sp['ls'], sp['ll'])
            else:
                valid = pos < ln
                n_total = int(valid.sum()) if not valid.all() else n_total
                pos = pos[:n_total]; times = times[:n_total]
            ip = pos.astype(np.int64)
            fr = (pos - ip).astype(np.float32)
            sig = x[ip] * (1 - fr) + x[np.minimum(ip + 1, ln)] * fr
            amp = envelope(env, n_on, n_total, drum)
            if lfo and env['trem_depth'] > 0:
                amp = amp * (1 - env['trem_depth'] * (0.5 - 0.5 * np.cos(
                    2 * np.pi * env['trem_rate'] / SR * np.arange(n_total)))).astype(np.float32)
            vol = (ch[c]['vol'].sample(times) / 127) ** 2 * (ch[c]['expr'].sample(times) / 127) ** 2
            p = np.clip(ch[c]['pan'].sample(times) + (sp['pan'] - 64), 0, 127) / 127
            g = sig * amp * vol * env['gain'] * (vel / 127) ** 2
            out[i0:i0 + n_total, 0] += (g * np.cos(p * np.pi / 2)).astype(np.float32)
            out[i0:i0 + n_total, 1] += (g * np.sin(p * np.pi / 2)).astype(np.float32)
    out *= gain
    # trim trailing silence
    nz = np.nonzero(np.abs(out).max(axis=1) > 1e-4)[0]
    out = out[:nz[-1] + SR // 2] if len(nz) else out
    peak = np.abs(out).max()
    if peak > 0.98:
        out *= 0.98 / peak
    return out, peak


def make_ir(rt60=2.2, seed=1):
    """Stereo hall-ish impulse response, unit energy per channel."""
    rng = np.random.default_rng(seed)
    n = int(rt60 * 1.2 * SR)
    t = np.arange(n) / SR
    decay = 10 ** (-3 * t / rt60)  # -60 dB at rt60
    ir = rng.standard_normal((n, 2)) * decay[:, None]
    # darken the tail: one-pole lowpass whose cutoff falls over time
    a = np.exp(-2 * np.pi * (6000 * 10 ** (-t / rt60) + 800) / SR)
    for c in range(2):
        y = np.empty(n); acc = 0.0
        x = ir[:, c]
        for i in range(n):  # cheap enough (~100k samples)
            acc = a[i] * acc + (1 - a[i]) * x[i]
            y[i] = acc
        ir[:, c] = y
    ir[:int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR))[:, None]
    ir /= np.sqrt((ir ** 2).sum(axis=0)).max()
    return ir


def reverb(out, send, rt60=2.2, predelay=0.02, seed=1):
    """Global hall-ish reverb. send = 0..127 (GM CC91 style). The NV1 has no
    reverb of its own; this is an add-on effect."""
    if send <= 0:
        return out
    ir = make_ir(rt60, seed)
    n = len(ir)
    pd = int(predelay * SR)
    L = len(out) + pd + n
    nfft = 1 << (L - 1).bit_length()
    res = np.zeros((L, 2), np.float32)
    dry = out.astype(np.float64)
    mono = dry.mean(axis=1)
    M = np.fft.rfft(mono, nfft)
    for c in range(2):
        wet = np.fft.irfft(M * np.fft.rfft(ir[:, c], nfft), nfft)[:len(out) + n]
        res[pd:pd + len(wet), c] = wet
    res *= send / 127 * 0.9
    res[:len(out)] += out
    nz = np.nonzero(np.abs(res).max(axis=1) > 1e-4)[0]
    res = res[:nz[-1] + 1]
    peak = np.abs(res).max()
    if peak > 0.98:
        res *= 0.98 / peak
    return res


def write_wav(path, out):
    pcm = (np.clip(out, -1, 1) * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('bank')
    ap.add_argument('midi')
    ap.add_argument('out')
    ap.add_argument('--reverb', type=int, default=0, help='global reverb send 0-127')
    a = ap.parse_args()
    b = load_bank(a.bank)
    out, peak = render(b, a.midi)
    out = reverb(out, a.reverb)
    write_wav(a.out, out)
    print('wrote %s  %.1fs  raw peak %.2f' % (a.out, len(out) / SR, peak))
