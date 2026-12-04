"""DLS Level 1 loader (e.g. Windows' gm.dls = Microsoft GS Wavetable Synth's
Roland GS sound set) producing the same bank interface as nv1play.Bank, so the
NV1 CPU/GPU engines can play it.

Each DLS region becomes one engine "layer" with a single key/velocity split and
its own articulation (EG1 ADSR, vibrato LFO, pan).
"""
import struct
import numpy as np

# DLS1 connection constants
SRC_NONE, SRC_LFO, SRC_KEYVEL, SRC_KEYNUM = 0x0000, 0x0001, 0x0002, 0x0003
CTL_CC1 = 0x0081
DST_ATTEN, DST_PITCH, DST_PAN = 0x0001, 0x0003, 0x0004
DST_LFO_FREQ, DST_LFO_DELAY = 0x0104, 0x0105
DST_EG1_ATT, DST_EG1_DEC, DST_EG1_REL, DST_EG1_SUS = 0x0206, 0x0207, 0x0209, 0x020A


def _tc(v):
    """timecents (x65536) -> seconds; 0x80000000 means 0."""
    if v == -0x80000000:
        return 0.0
    return 2 ** (v / 65536 / 1200)


class DLSBank:
    def __init__(s, path):
        d = s.d = open(path, 'rb').read()
        assert d[:4] == b'RIFF' and d[8:12] == b'DLS '
        s.waves = []          # (fmt, data_off, data_len, wsmp)
        s.ptbl = []
        ins_chunks = []
        for cid, o, sz, typ in s._chunks(12, len(d)):
            if cid == b'ptbl':
                cb, n = struct.unpack_from('<II', d, o)
                s.ptbl = list(struct.unpack_from('<%dI' % n, d, o + cb))
            elif cid == b'LIST' and typ == b'wvpl':
                s.wvpl0 = o + 4
            elif cid == b'LIST' and typ == b'lins':
                ins_chunks = [(oo, ss) for c2, oo, ss, t2 in s._chunks(o + 4, o + sz)
                              if c2 == b'LIST' and t2 == b'ins ']
        s.melodic, s.drums = {}, {}
        s.names = {}
        for o, sz in ins_chunks:
            s._instrument(o + 4, o + sz)
        s._cache = {}

    def _chunks(s, o, end):
        d = s.d
        while o + 8 <= end:
            cid = d[o:o + 4]; sz = struct.unpack_from('<I', d, o + 4)[0]
            typ = d[o + 8:o + 12] if cid in (b'LIST', b'RIFF') else None
            yield cid, o + 8, sz, typ
            o += 8 + sz + (sz & 1)

    def _sub(s, o, end):
        return {(c if t is None else t): (oo, ss) for c, oo, ss, t in s._chunks(o, end)}

    def _art(s, o, sz):
        """Parse an lart LIST (data offset, size) -> dict of articulation values."""
        a = {}
        for c, oo, ss, t in s._chunks(o + 4, o + sz):
            if c != b'art1':
                continue
            cb, n = struct.unpack_from('<II', s.d, oo)
            for i in range(n):
                src, ctl, dst, trn, scale = struct.unpack_from('<HHHHi', s.d, oo + cb + 12 * i)
                if src == SRC_NONE and ctl == SRC_NONE:
                    a[dst] = scale
                elif src == SRC_LFO and dst == DST_PITCH:
                    a['vib_cc1' if ctl == CTL_CC1 else 'vib'] = scale / 65536  # cents
                elif src == SRC_LFO and dst == DST_ATTEN and ctl == SRC_NONE:
                    a['trem'] = scale / 65536 / 10  # dB
        return a

    def _wsmp(s, o):
        cb, unity, fine, atten, opts, nloops = struct.unpack_from('<IHhiII', s.d, o)
        ls = ll = 0
        if nloops:
            _, _, ls, ll = struct.unpack_from('<IIII', s.d, o + cb)
        return dict(unity=unity, fine=fine, gain_db=atten / 655360, ls=ls, ll=ll)

    def _wave(s, idx):
        o = s.wvpl0 + s.ptbl[idx]
        assert s.d[o:o + 4] == b'LIST'
        sz = struct.unpack_from('<I', s.d, o + 4)[0]
        sub = s._sub(o + 12, o + 8 + sz)
        fo = sub[b'fmt '][0]
        tag, ch, rate, _, align, bits = struct.unpack_from('<HHIIHH', s.d, fo)
        do, dl = sub[b'data']
        ws = s._wsmp(sub[b'wsmp'][0]) if b'wsmp' in sub else None
        return dict(rate=rate, bits=bits, ch=ch, doff=do, dlen=dl, wsmp=ws)

    def _instrument(s, o, end):
        d = s.d
        sub = s._sub(o, end)
        nreg, bank, prog = struct.unpack_from('<III', d, sub[b'insh'][0])
        drum = bool(bank & 0x80000000)
        msb, lsb = (bank >> 8) & 0x7f, bank & 0x7f
        if msb or lsb:
            return  # GS variation banks: only the capital tones
        if drum and prog != 0:
            return  # only the Standard kit
        ins_art = s._art(*sub[b'lart']) if b'lart' in sub else {}
        name = b''
        if b'INFO' in sub:
            isub = s._sub(sub[b'INFO'][0] + 4, sub[b'INFO'][0] + sub[b'INFO'][1])
            if b'INAM' in isub:
                oo, ss = isub[b'INAM']; name = d[oo:oo + ss].split(b'\0')[0]
        layers = []
        ro, rsz = sub[b'lrgn']
        for c, oo, ss, t in s._chunks(ro + 4, ro + rsz):
            if t != b'rgn ':
                continue
            r = s._sub(oo + 4, oo + ss)
            kl, kh, vl, vh, opts, kgroup = struct.unpack_from('<HHHHHH', d, r[b'rgnh'][0])
            _, _, _, widx = struct.unpack_from('<HHII', d, r[b'wlnk'][0])
            wv = s._wave(widx)
            ws = s._wsmp(r[b'wsmp'][0]) if b'wsmp' in r else wv['wsmp']
            art = dict(ins_art)
            if b'lart' in r:
                art.update(s._art(*r[b'lart']))
            layers.append(dict(env=s._env(art, ws), splits=[s._split(kl, kh, vl, vh, ws, wv, art, drum)]))
        if drum:
            for L in layers:
                sp = L['splits'][0]
                for k in range(sp['kl'], sp['kh'] + 1):
                    s.drums.setdefault(k, []).append(L)
        else:
            s.melodic[prog] = layers
            s.names[prog] = name.decode('latin1').strip()

    def _env(s, a, ws):
        att = _tc(a.get(DST_EG1_ATT, -0x80000000))
        dec = _tc(a.get(DST_EG1_DEC, -0x80000000))
        rel = _tc(a.get(DST_EG1_REL, -0x80000000))
        sus_pct = a.get(DST_EG1_SUS, 1000 << 16) / 65536 / 10  # 0..100 %
        sus_db = -96.0 * (1 - max(0.0, min(100.0, sus_pct)) / 100)
        # DLS decay/release = time for a full 96 dB fall; engine wants time to sustain / 100 dB
        dec_to_sus = dec * min(1.0, -sus_db / 96.0) if sus_db < 0 else 0.0
        lfo_hz = 440 * 2 ** ((a[DST_LFO_FREQ] / 65536 - 6900) / 1200) if DST_LFO_FREQ in a else 5.0
        return dict(att=att, dec=max(dec_to_sus, 1e-4), sus=10 ** (sus_db / 20),
                    rel=rel * 100 / 96, gain=10 ** (ws['gain_db'] / 20),
                    vib_depth=0.0, vib_delay=_tc(a.get(DST_LFO_DELAY, -0x80000000)),
                    vib_rate=lfo_hz, vib_cents_abs=a.get('vib', 0.0),
                    mod_cents=a.get('vib_cc1', 50.0),
                    trem_depth=0.0, trem_rate=0.0)

    def _split(s, kl, kh, vl, vh, ws, wv, a, drum):
        pan_pct = a.get(DST_PAN, 0) / 65536 / 10  # -50..50 %
        ll = ws['ll']
        return dict(kl=kl, kh=kh, vl=vl, vh=vh, tune=float(ws['fine']), root=ws['unity'],
                    pan=int(round(64 + pan_pct * 127 / 100)), ls=ws['ls'], ll=ll,
                    fmt=0 if wv['bits'] == 16 else 3, rate=float(wv['rate']),
                    doff=wv['doff'], dlen=wv['dlen'], bits=wv['bits'], keytrack=True)

    def pcm(s, sp):
        k = sp['doff']
        if k not in s._cache:
            raw = s.d[k:k + sp['dlen']]
            if sp['bits'] == 16:
                x = np.frombuffer(raw[:len(raw) // 2 * 2], '<i2').astype(np.float32) / 32768
            else:
                x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
            s._cache[k] = np.append(x, 0.0).astype(np.float32)
        return s._cache[k]
