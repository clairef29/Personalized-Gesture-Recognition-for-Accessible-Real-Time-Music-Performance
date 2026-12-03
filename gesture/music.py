"""Music side of the instrument: chord names -> MIDI notes, voicing modifier, built-in synth.

Chord / note names used in `live.py --map`:
  C, F#, Bb        major triad            Cm, C#m        minor triad
  C7               dominant seventh       Cm7            minor seventh
  Cmaj7            major seventh          Cdim, Caug     diminished / augmented
  Csus2, Csus4     suspended              C5             power chord (root + fifth)
  .C4, .Eb3, .G5   a SINGLE note: a dot, the note, its octave (.C4 is middle C). The dot
                   avoids clashes such as C5 (power chord) and C7 (seventh chord).
  Bm@3, C@5        a chord with its root in another octave (default 4: root from middle C
                   up to B4), e.g. Bm@3 starts on the B just below middle C.
"""
import re
import threading

import numpy as np

NOTE_INDEX = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
QUALITIES = {
    "": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10], "maj7": [0, 4, 7, 11],
    "dim": [0, 3, 6], "aug": [0, 4, 8], "sus2": [0, 2, 7], "sus4": [0, 5, 7], "5": [0, 7],
}
# second-hand finger count -> intervals above the root (see PLAN.md, "Music interface")
VOICINGS = {0: ("note", [0]), 1: ("power", [0, 7]), 2: ("major", [0, 4, 7]), 3: ("minor", [0, 3, 7]),
            4: ("dom7", [0, 4, 7, 10]), 5: ("min7", [0, 3, 7, 10])}


def _root(name):
    m = re.match(r"^([A-Ga-g])([#b]?)", name)
    if not m:
        raise ValueError(f"not a chord or note name: {name!r}")
    pc = NOTE_INDEX[m.group(1).upper()] + {"#": 1, "b": -1, "": 0}[m.group(2)]
    return pc, name[m.end():]


def parse_chord(name, octave=4):
    """'Am' -> [69, 72, 76]; '.E4' -> [64]. Chords are voiced with the root in `octave`."""
    name = name.strip()
    if name.startswith("."):
        pc, rest = _root(name[1:])
        if not re.fullmatch(r"-?\d", rest):
            raise ValueError(f"single notes need an octave, e.g. .C4 (got {name!r})")
        return [12 * (int(rest) + 1) + pc]
    if "@" in name:
        name, oct_s = name.split("@", 1)
        if not re.fullmatch(r"-?\d", oct_s):
            raise ValueError(f"octave after @ must be a digit, e.g. Bm@3 (got {name!r})")
        octave = int(oct_s)
    pc, quality = _root(name)
    if quality not in QUALITIES:
        raise ValueError(f"unknown chord quality {quality!r} in {name!r}; known: {sorted(QUALITIES)}")
    root = 12 * (octave + 1) + pc
    return [root + i for i in QUALITIES[quality]]


def display_name(name):
    """Short label for the screen: 'Bm@3' -> 'Bm low', 'C@5' -> 'C high', '.B3' -> 'B3'."""
    if name.startswith("."):
        return name[1:]
    if "@" in name:
        base, o = name.split("@", 1)
        d = int(o) - 4
        return base if d == 0 else f"{base} {'low' if d < 0 else 'high'}{abs(d) if abs(d) > 1 else ''}"
    return name


def parse_map(spec):
    """'fist=C,peace=Am' -> {'fist': ('C', [60, 64, 67]), 'peace': ('Am', [...])}"""
    out = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        if "=" not in item:
            raise ValueError(f"--map entries look like gesture=Chord, got {item!r}")
        g, c = item.split("=", 1)
        out[g.strip()] = (c.strip(), parse_chord(c))
    return out


def revoice(notes, fingers):
    """Apply the modifier hand: keep the chord's root, replace its quality. None = no modifier."""
    if fingers is None or not notes:
        return notes
    _, iv = VOICINGS[int(np.clip(fingers, 0, 5))]
    return [notes[0] + i for i in iv]


def midi_to_name(n):
    return ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"][n % 12] + str(n // 12 - 1)


class AudioOut:
    """Small polyphonic synth played straight to the default sound output (no MIDI setup).

    Same interface as realtime.MidiOut: play(notes), stop(), close(). Each note is a few
    decaying harmonics (electric-piano-like) with a short attack, so onsets are audible
    within one audio block (~5 ms at 48 kHz / 256 samples) of play() being called.
    """

    HARMONICS = np.array([1.0, 0.5, 0.25, 0.12])

    def __init__(self, samplerate=48000, blocksize=256, volume=0.25, device=None):
        import sounddevice as sd
        self.sr, self.volume = samplerate, volume
        self.voices = {}  # voice id -> dict(note, phase, age, release)
        self.next_id = 0
        self.lock = threading.Lock()
        kw = dict(samplerate=samplerate, blocksize=blocksize, channels=1, dtype="float32", latency="low",
                  callback=self._callback)
        self.stream = None
        if device is None:
            # Windows defaults to MME (~96 ms output latency measured on a Realtek laptop);
            # WASAPI on the same speaker reports ~22 ms, so prefer it when it opens.
            for h in sd.query_hostapis():
                if "WASAPI" in h["name"] and h["default_output_device"] >= 0:
                    try:
                        self.stream = sd.OutputStream(device=h["default_output_device"], **kw)
                        device = h["default_output_device"]
                    except Exception:
                        self.stream = None
        if self.stream is None:
            self.stream = sd.OutputStream(device=device, **kw)
        self.stream.start()
        self.sounding = []
        print(f"audio out: {sd.query_devices(device, 'output')['name']}, "
              f"{1000 * self.stream.latency:.1f} ms output latency reported")

    def _callback(self, out, frames, _time, _status):
        t = np.arange(frames) / self.sr
        buf = np.zeros(frames, np.float32)
        with self.lock:
            dead = []
            for vid, v in self.voices.items():
                f = 440.0 * 2 ** ((v["note"] - 69) / 12)
                age = v["age"] + t
                attack = np.clip(age / 0.005, 0, 1)
                sustain = 0.55 + 0.45 * np.exp(-age / 0.35)
                env = attack * sustain
                if v["release"] is not None:
                    env = env * np.clip(1 - (age - v["release"]) / 0.12, 0, 1)
                    if age[-1] - v["release"] > 0.12:
                        dead.append(vid)
                ph = v["phase"] + 2 * np.pi * f * t
                tone = sum(a * np.sin(h * ph) * np.exp(-age * h * 0.8) for h, a in
                           zip(range(1, len(self.HARMONICS) + 1), self.HARMONICS))
                buf += (env * tone).astype(np.float32)
                v["phase"] = (v["phase"] + 2 * np.pi * f * frames / self.sr) % (2 * np.pi)
                v["age"] += frames / self.sr
            for vid in dead:
                del self.voices[vid]
        out[:, 0] = np.tanh(self.volume * buf)

    def play(self, notes):
        """Strike a new chord: every note is re-struck, including notes shared with the previous
        chord (as on a piano); the previous voices fade out over 120 ms, so there is no click."""
        with self.lock:
            for v in self.voices.values():
                if v["release"] is None:
                    v["release"] = v["age"]
            for n in notes:
                self.voices[self.next_id] = {"note": n, "phase": 0.0, "age": 0.0, "release": None}
                self.next_id += 1
        self.sounding = list(notes)

    def stop(self):
        with self.lock:
            for v in self.voices.values():
                if v["release"] is None:
                    v["release"] = v["age"]
        self.sounding = []

    def close(self):
        self.stop()
        import time
        time.sleep(0.15)
        self.stream.stop()
        self.stream.close()
