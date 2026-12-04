//! Standard MIDI File -> notes + per-channel controller timelines
//! (same semantics as nv1play.parse_midi on top of mido).
use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};

/// Piecewise-constant controller value over time.
#[derive(Clone)]
pub struct Timeline { pub t: Vec<f64>, pub v: Vec<f64> }
impl Timeline {
    fn new(init: f64) -> Self { Timeline { t: vec![0.0], v: vec![init] } }
    fn set(&mut self, t: f64, v: f64) {
        if t == *self.t.last().unwrap() { *self.v.last_mut().unwrap() = v } else { self.t.push(t); self.v.push(v) }
    }
    pub fn at(&self, t: f64) -> f64 {
        let i = self.t.partition_point(|&x| x <= t); // bisect_right
        self.v[i.max(1) - 1]
    }
}

#[derive(Clone)]
pub struct Channel {
    pub prog: Timeline, pub vol: Timeline, pub expr: Timeline, pub pan: Timeline,
    pub bend: Timeline, pub modw: Timeline,
    pub rev: Timeline, pub cho: Timeline, // CC91 reverb send / CC93 chorus send
    sus: bool, rpn: [u8; 2], brange: f64,
}

pub struct Note { pub c: usize, pub key: u8, pub vel: u8, pub t_on: f64, pub t_off: f64 }

pub struct Song { pub notes: Vec<Note>, pub ch: Vec<Channel>, pub total: f64 }

pub fn parse(bytes: &[u8]) -> Result<Song, String> {
    let smf = Smf::parse(bytes).map_err(|e| format!("MIDI parse error: {e}"))?;
    // merge tracks by absolute tick (stable, track order), like mido.merge_tracks
    let mut ev = vec![];
    for tr in &smf.tracks {
        let mut tick = 0u64;
        for e in tr {
            tick += e.delta.as_int() as u64;
            ev.push((tick, e.kind));
        }
    }
    ev.sort_by_key(|e| e.0);
    let (tpb, smpte) = match smf.header.timing {
        Timing::Metrical(t) => (t.as_int() as f64, None),
        Timing::Timecode(fps, sub) => (1.0, Some(1.0 / (fps.as_f32() as f64 * sub as f64))),
    };
    let mut tempo = 500000.0;
    let mut ch: Vec<Channel> = (0..16).map(|_| Channel {
        prog: Timeline::new(0.0), vol: Timeline::new(100.0), expr: Timeline::new(127.0),
        pan: Timeline::new(64.0), bend: Timeline::new(0.0), modw: Timeline::new(0.0),
        rev: Timeline::new(40.0), cho: Timeline::new(0.0),
        sus: false, rpn: [127, 127], brange: 2.0,
    }).collect();
    // insertion-ordered like Python dicts: (channel, note, start, vel) / (channel, note)
    let mut active: Vec<(usize, u8, f64, u8)> = vec![];
    let mut sustained: Vec<(usize, u8)> = vec![];
    let mut notes = vec![];
    fn end_note(notes: &mut Vec<Note>, active: &mut Vec<(usize, u8, f64, u8)>, c: usize, n: u8, t: f64) {
        if let Some(i) = active.iter().position(|a| a.0 == c && a.1 == n) {
            let (_, _, st, vel) = active.remove(i);
            notes.push(Note { c, key: n, vel, t_on: st, t_off: t });
        }
    }
    let (mut t, mut last) = (0.0f64, 0u64);
    for (tick, kind) in ev {
        let dt = tick - last;
        last = tick;
        if dt > 0 {
            t += match smpte { Some(s) => dt as f64 * s, None => dt as f64 * tempo * 1e-6 / tpb };
        }
        match kind {
            TrackEventKind::Meta(MetaMessage::Tempo(us)) => tempo = us.as_int() as f64,
            TrackEventKind::Midi { channel, message } => {
                let c = channel.as_int() as usize;
                match message {
                    MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                        let n = key.as_int();
                        end_note(&mut notes, &mut active, c, n, t);
                        sustained.retain(|x| *x != (c, n));
                        active.push((c, n, t, vel.as_int()));
                    }
                    MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                        let n = key.as_int();
                        if ch[c].sus && active.iter().any(|a| a.0 == c && a.1 == n) {
                            if !sustained.contains(&(c, n)) { sustained.push((c, n)); }
                        } else {
                            end_note(&mut notes, &mut active, c, n, t);
                        }
                    }
                    MidiMessage::ProgramChange { program } => ch[c].prog.set(t, program.as_int() as f64),
                    MidiMessage::PitchBend { bend } => {
                        let br = ch[c].brange;
                        ch[c].bend.set(t, bend.as_int() as f64 / 8192.0 * br)
                    }
                    MidiMessage::Controller { controller, value } => {
                        let (cc, v) = (controller.as_int(), value.as_int());
                        let C = &mut ch[c];
                        match cc {
                            7 => C.vol.set(t, v as f64),
                            11 => C.expr.set(t, v as f64),
                            10 => C.pan.set(t, v as f64),
                            1 => C.modw.set(t, v as f64),
                            91 => C.rev.set(t, v as f64),
                            93 => C.cho.set(t, v as f64),
                            101 => C.rpn[0] = v,
                            100 => C.rpn[1] = v,
                            6 if C.rpn == [0, 0] => C.brange = v as f64,
                            64 => {
                                let on = v >= 64;
                                if C.sus && !on {
                                    let rel: Vec<u8> = sustained.iter().filter(|x| x.0 == c).map(|x| x.1).collect();
                                    sustained.retain(|x| x.0 != c);
                                    for n in rel { end_note(&mut notes, &mut active, c, n, t); }
                                }
                                ch[c].sus = on;
                            }
                            120 | 123 => {
                                let ns: Vec<u8> = active.iter().filter(|a| a.0 == c).map(|a| a.1).collect();
                                for n in ns { end_note(&mut notes, &mut active, c, n, t); }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    while let Some(&(c, n, _, _)) = active.first() { end_note(&mut notes, &mut active, c, n, t); }
    Ok(Song { notes, ch, total: t })
}
