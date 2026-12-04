"""Generates assets/demo.mid 窶・"Silicon Dawn", an original demo tune for NV1 CUDA Player.

Written for this project and dedicated to the public domain (CC0). It exercises the
things the player does: pads, arpeggios, bass, a lead with pitch bend and mod-wheel
vibrato, brass stabs, drums with an open hi-hat that gets choked, per-part
reverb/chorus sends (CC91/CC93) and a ritardando at the end.

    python tools/make_demo.py            (needs: pip install mido)
"""
import os
import mido

TPB = 480
BAR = TPB * 4
E = TPB // 2  # eighth note

CHORDS = {  # name: (bass root midi, triad midi in the middle register)
    'Am': (45, [57, 60, 64]), 'F': (41, [53, 57, 60]), 'C': (36, [55, 60, 64]),
    'G': (43, [55, 59, 62]), 'E': (40, [56, 59, 64]), 'Dm': (38, [53, 57, 62]),
}
INTRO = ['Am', 'F', 'C', 'G']
A = ['Am', 'F', 'C', 'G', 'Am', 'F', 'C', 'E']
B = ['Dm', 'G', 'C', 'Am', 'F', 'G', 'E', 'E']
OUTRO = ['Am', 'F', 'G', 'Am']
SONG = INTRO + A + B + A + OUTRO + ['Am']

MEL_A = [  # (beat, length in beats, note) per bar
    [(0, 1, 76), (1, 1, 81), (2, .5, 79), (2.5, .5, 76), (3, 1, 72)],
    [(0, 1.5, 77), (1.5, .5, 76), (2, 1, 72), (3, 1, 74)],
    [(0, 1, 76), (1, 1, 79), (2, 1, 84), (3, .5, 83), (3.5, .5, 81)],
    [(0, 2, 83), (2, 2, 79)],
    [(0, 1, 81), (1, 1, 84), (2, .5, 83), (2.5, .5, 81), (3, 1, 79)],
    [(0, 3, 81), (3, .5, 79), (3.5, .5, 77)],
    [(0, 1, 76), (1, 1, 79), (2, 1, 76), (3, 1, 72)],
    [(0, 4, 80)],
]
MEL_B = [
    [(0, 1, 86), (1, 1, 89), (2, .5, 88), (2.5, .5, 86), (3, 1, 84)],
    [(0, 2, 83), (2, 2, 86)],
    [(0, 1, 84), (1, 1, 88), (2, 1, 91), (3, 1, 88)],
    [(0, 4, 81)],
    [(0, 1, 89), (1, 1, 88), (2, 1, 86), (3, 1, 84)],
    [(0, 3, 86), (3, 1, 83)],
    [(0, 1, 80), (1, 1, 83), (2, 2, 88)],
    [(0, 4, 88)],
]


def main():
    ev = {c: [] for c in (0, 1, 2, 3, 4, 9)}  # channel -> [(tick, order, msg)]

    def add(c, t, msg, order=1):
        ev[c].append((int(t), order, msg))

    def note(c, t, dur, n, vel):
        add(c, t, mido.Message('note_on', channel=c, note=n, velocity=vel))
        add(c, t + dur, mido.Message('note_off', channel=c, note=n, velocity=0), order=0)

    def cc(c, t, num, val):
        add(c, t, mido.Message('control_change', channel=c, control=num, value=int(val)), order=0)

    setup = {  # program, volume, pan, reverb, chorus
        0: (48, 92, 64, 80, 40),   # String Ensemble 窶・pad
        1: (4, 84, 38, 60, 30),    # Electric Piano 1 窶・arpeggio
        2: (33, 104, 64, 20, 0),   # Fingered Bass
        3: (80, 90, 84, 50, 10),   # Square Lead
        4: (61, 88, 92, 55, 0),    # Brass Section
        9: (0, 100, 64, 40, 0),    # drums
    }
    for c, (prog, vol, pan, rev, cho) in setup.items():
        add(c, 0, mido.Message('program_change', channel=c, program=prog), order=0)
        for num, v in ((7, vol), (10, pan), (91, rev), (93, cho), (11, 127)):
            cc(c, 0, num, v)
        # pitch-bend range: 2 semitones (RPN 0)
        for num, v in ((101, 0), (100, 0), (6, 2), (101, 127), (100, 127)):
            cc(c, 0, num, v)

    n_intro, n_a = len(INTRO), len(A)
    for bar, name in enumerate(SONG):
        t0 = bar * BAR
        root, triad = CHORDS[name]
        last = bar == len(SONG) - 1
        intro = bar < n_intro
        sec_b = n_intro + n_a <= bar < n_intro + n_a + len(B)
        outro = bar >= len(SONG) - 1 - len(OUTRO)
        # pad: whole-note chords (a swell on the intro)
        for k, n in enumerate(triad + [triad[0] - 12]):
            note(0, t0, BAR * (2 if last else 1) - 10, n, 70 + 6 * k % 12)
        if intro:
            for s in range(8):
                cc(0, t0 + s * BAR // 8, 11, 70 + 57 * (bar * 8 + s) / (n_intro * 8))
        # arpeggio: up/down through the chord in 8ths
        if not last:
            seq = triad + [triad[0] + 12, triad[2] + 12, triad[0] + 12] + triad[1:][::-1]
            for s in range(8):
                note(1, t0 + s * E, E - 20, seq[s % len(seq)], 62 + (18 if s % 4 == 0 else 0))
        # bass
        if not intro and not last:
            pat = [0, 0, 12, 0, 7, 0, 12, 0]
            for s, d in enumerate(pat):
                note(2, t0 + s * E, E - 40, root + d, 96 if s % 2 == 0 else 78)
        elif last:
            note(2, t0, BAR * 2, root, 100)
        # lead (A and B sections)
        sec = bar - n_intro
        if 0 <= sec < n_a * 2 + len(B) and not intro:
            if sec < n_a:
                mel, i = MEL_A, sec
            elif sec < n_a + len(B):
                mel, i = MEL_B, sec - n_a
            else:
                mel, i = MEL_A, sec - n_a - len(B)
            for beat, ln, n in mel[i]:
                note(3, t0 + beat * TPB, ln * TPB - 30, n, 100)
            if i == 7:  # long last note: scoop up with the bend, then mod-wheel vibrato
                for s in range(13):
                    add(3, t0 + s * 30, mido.Message('pitchwheel', channel=3, pitch=int(-4096 * (1 - s / 12))))
                for s in range(17):
                    cc(3, t0 + TPB + s * 90, 1, min(127, s * 8))
                cc(3, t0 + BAR - 10, 1, 0)
        # brass stabs in section B
        if sec_b:
            for beat in (0, 1.5, 3.5) if bar % 2 else (0, 2.5):
                for n in triad:
                    note(4, t0 + beat * TPB, E - 30, n, 104)
        # drums
        if not intro and not last:
            for s in range(8):
                t = t0 + s * E
                if s in (0, 3, 4) or (s == 6 and sec_b):
                    note(9, t, E, 36, 112 if s == 0 else 96)      # kick
                if s in (2, 6):
                    note(9, t, E, 38, 108)                         # snare
                if s == 7:
                    note(9, t, E, 46, 90)                          # open hat (choked by the next closed hat)
                else:
                    note(9, t, E // 2, 42, 84 if s % 2 == 0 else 64)  # closed hat
            if (bar - n_intro) % 8 == 0:
                note(9, t0, BAR, 49, 110)                          # crash on each section start
            if (bar - n_intro) % 8 == 7:                           # tom fill on the last beat
                for k, n in enumerate((50, 48, 47, 45)):
                    note(9, t0 + 3 * TPB + k * TPB // 4, TPB // 4, n, 100 + 5 * k)
        elif intro and bar == n_intro - 1:
            for k in range(8):
                note(9, t0 + 2 * TPB + k * TPB // 4, TPB // 4, 38, 50 + 8 * k)  # snare roll into A
        elif last:
            note(9, t0, BAR, 49, 112)
            note(9, t0, BAR, 36, 112)

    mf = mido.MidiFile(type=1, ticks_per_beat=TPB)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage('track_name', name='Silicon Dawn (NV1 CUDA Player demo, CC0)', time=0))
    meta.append(mido.MetaMessage('time_signature', numerator=4, denominator=4, time=0))
    tempo_map = [(0, 100)]
    end_bar = len(SONG) - 3
    for k, bpm in enumerate((96, 92, 86, 80, 74)):  # ritardando over the last bars
        tempo_map.append((end_bar * BAR + k * BAR // 2, bpm))
    last = 0
    for t, bpm in tempo_map:
        meta.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(bpm), time=t - last))
        last = t
    mf.tracks.append(meta)
    names = {0: 'Strings', 1: 'E.Piano', 2: 'Bass', 3: 'Lead', 4: 'Brass', 9: 'Drums'}
    for c, lst in ev.items():
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage('track_name', name=names[c], time=0))
        last = 0
        for t, _, msg in sorted(lst, key=lambda x: (x[0], x[1])):
            tr.append(msg.copy(time=t - last))
            last = t
        mf.tracks.append(tr)
    out = os.path.join(os.path.dirname(__file__), '..', 'assets', 'demo.mid')
    mf.save(out)
    print('wrote', os.path.normpath(out), '%.1f s' % mf.length)


if __name__ == '__main__':
    main()
