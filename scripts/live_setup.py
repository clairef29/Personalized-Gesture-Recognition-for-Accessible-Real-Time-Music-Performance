"""Setup window for the live instrument: gesture names, chords, enrollment and transition hold.

Opened by scripts/live.py when it is run without --gestures or --enroll (or with --gui).
The last settings are remembered in results/live_config.json.
"""
import glob
import json
import os
import re
import tkinter as tk
from tkinter import ttk

import numpy as np

from gesture.music import parse_chord

CONFIG = "results/live_config.json"
ENROLL_DIR = "results/enroll"
ROOTS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
ENHARMONIC = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
TYPES = {"major": "", "minor": "m", "7": "7", "minor 7": "m7", "major 7": "maj7", "diminished": "dim",
         "augmented": "aug", "sus2": "sus2", "sus4": "sus4", "power chord": "5", "single note": "."}
SUFFIX_TO_TYPE = {v: k for k, v in TYPES.items()}
MODELS = {"16 frames (more accurate, fewer stray chords)": "checkpoints/proto_all.pt",
          "8 frames (reacts ~180 ms faster, more stray chords)": "checkpoints/proto_all_w8.pt"}
DEFAULT = {"gestures": [["pizza", "C"], ["five", "Am"], ["peace", "G7"]], "k": 3, "hold_s": 0.4,
           "ckpt": "checkpoints/proto_all.pt", "modifier": False, "main_side": "right",
           "mode": "new", "enroll": ""}
FPS = 30.0


OCTAVES = {"2 (very low)": 2, "3 (low)": 3, "4 (middle)": 4, "5 (high)": 5, "6 (very high)": 6}
OCT_LABEL = {v: k for k, v in OCTAVES.items()}


def chord_name(root, kind, octave=4):
    """('G', 'minor', 4) -> 'Gm'; ('B', 'minor', 3) -> 'Bm@3'; ('E', 'single note', 4) -> '.E4'.
    The octave is the one the root (lowest note) starts in; 4 starts at middle C."""
    if TYPES[kind] == ".":
        return f".{root}{octave}"
    return root + TYPES[kind] + ("" if octave == 4 else f"@{octave}")


def split_chord(name):
    """'Gm' -> ('G', 'minor', 4); 'Bm@3' -> ('B', 'minor', 3); '.E3' -> ('E', 'single note', 3)."""
    m = re.fullmatch(r"(\.?)([A-G][#b]?)([^@]*?)(?:@(\d))?", name.strip())
    if not m:
        return "C", "major", 4
    root = ENHARMONIC.get(m.group(2), m.group(2))
    if m.group(1):
        o = m.group(3)
        return root, "single note", int(o) if o.isdigit() and int(o) in OCT_LABEL else 4
    o = int(m.group(4)) if m.group(4) else 4
    return root, SUFFIX_TO_TYPE.get(m.group(3), "major"), o if o in OCT_LABEL else 4


def load_config():
    try:
        with open(CONFIG) as f:
            return {**DEFAULT, **json.load(f)}
    except (OSError, ValueError):
        return dict(DEFAULT)


def enrollment_info(path):
    """Gesture names and repetitions per gesture of a saved enrollment."""
    d = np.load(path)
    names = [str(n) for n in d["label_names"][2:]]
    reps = [len(np.unique(d["rep"][d["labels"] == g + 2])) for g in range(len(names))]
    return names, min(reps) if reps else 0


def style(root):
    """Native look (as before); only text styles for titles, hints and errors."""
    st = ttk.Style(root)
    st.configure("Title.TLabel", font=("Helvetica", 18, "bold"))
    st.configure("Sub.TLabel", foreground="#666")
    st.configure("Hint.TLabel", foreground="#666")
    st.configure("Error.TLabel", foreground="#c0392b")
    for name in ("Card.TLabel", "Head.TLabel", "Accent.TButton"):
        st.configure(name)


def card(parent, row, title):
    f = ttk.LabelFrame(parent, text=title, padding=8)
    f.grid(row=row, column=0, sticky="ew", pady=4)
    return f


def enrollment_label(path):
    """'results/enroll/live_20261203_111537.npz' -> 'Dec 03, 11:15 - pizza, five, peace'."""
    import time
    stem = os.path.basename(path)[5:-4]
    try:
        when = time.strftime("%b %d, %H:%M", time.strptime(stem, "%Y%m%d_%H%M%S"))
    except ValueError:
        when = stem
    try:
        return f"{when} - {', '.join(enrollment_info(path)[0])}"
    except Exception:
        return when


def run_setup():
    """Show the window; return a dict of settings, or None if the user quit."""
    cfg = load_config()
    saved = sorted(glob.glob(os.path.join(ENROLL_DIR, "*.npz")), reverse=True)
    labels = {enrollment_label(p): p for p in saved}
    result = {}

    root = tk.Tk()
    root.title("Gesture instrument")
    root.resizable(False, False)
    style(root)
    frm = ttk.Frame(root, padding=16)
    frm.grid()
    
    head = ttk.Frame(frm)
    head.grid(row=0, column=0, sticky="w", pady=(0, 8))
    ttk.Label(head, text="Gesture instrument", style="Title.TLabel").grid(row=0, column=0, sticky="w")
    ttk.Label(head, text="Choose your gestures and the chord each one plays.", style="Sub.TLabel").grid(
        row=1, column=0, sticky="w")

    # --- enrollment choice
    mode = tk.StringVar(value=cfg["mode"] if saved else "new")
    box = card(frm, 1, "Enrollment")
    ttk.Radiobutton(box, text="New enrollment", variable=mode, value="new").grid(row=1, column=0, sticky="w")
    ttk.Label(box, text="Repetitions per gesture", style="Card.TLabel").grid(row=1, column=1, sticky="e", padx=(20, 6))
    k_var = tk.IntVar(value=cfg["k"])
    k_spin = ttk.Spinbox(box, from_=1, to=10, textvariable=k_var, width=3)
    k_spin.grid(row=1, column=2, sticky="w")
    ttk.Radiobutton(box, text="Reuse a saved one", variable=mode, value="reuse",
                    state="normal" if saved else "disabled").grid(row=2, column=0, sticky="w", pady=(8, 0))
    inv = {p: l for l, p in labels.items()}
    first = cfg["enroll"] if cfg["enroll"] in saved else (saved[0] if saved else "")
    enroll_lbl = tk.StringVar(value=inv.get(first, ""))
    enroll_var = tk.StringVar(value=first)
    enroll_lbl.trace_add("write", lambda *_: enroll_var.set(labels.get(enroll_lbl.get(), "")))
    enroll_box = ttk.Combobox(box, textvariable=enroll_lbl, values=list(labels), width=36, state="readonly")
    enroll_box.grid(row=2, column=1, columnspan=2, sticky="w", padx=(20, 0), pady=(8, 0))
    ttk.Label(box, text="Tip: 5 repetitions, and turn your hand a little differently each time.",
              style="Hint.TLabel").grid(row=3, column=0, columnspan=3, sticky="w", pady=(10, 0))

    # --- gesture table
    table = card(frm, 2, "Gestures and chords")
    for j, t in enumerate(("Gesture", "Note", "Chord type", "Octave")):
        ttk.Label(table, text=t, style="Hint.TLabel").grid(row=1, column=j, sticky="w")
    rows = []  # [name_var, chord_var, (entry, note menu, type menu, octave menu, remove button)]

    def redraw():
        for i, (_, _, ws) in enumerate(rows):
            for j, w in enumerate(ws):
                w.grid(row=i + 2, column=j, sticky="w", padx=(0, 8), pady=3)
        add_btn.grid(row=len(rows) + 2, column=0, sticky="w", pady=(8, 0))
        oct_hint.grid(row=len(rows) + 3, column=0, columnspan=5, sticky="w", pady=(6, 0))

    def add_row(name="", chord="C"):
        r0, t0, o0 = split_chord(chord)
        nv, rv, tv = tk.StringVar(value=name), tk.StringVar(value=r0), tk.StringVar(value=t0)
        ov = tk.StringVar(value=OCT_LABEL[o0])
        cv = tk.StringVar(value=chord_name(r0, t0, o0))
        for v in (rv, tv, ov):
            v.trace_add("write", lambda *_: cv.set(chord_name(rv.get(), tv.get(), OCTAVES[ov.get()])))
        row = [nv, cv]

        def remove():
            for w in row[2]:
                w.destroy()
            rows.remove(row)
            redraw()
        row.append((ttk.Entry(table, textvariable=nv, width=16),
                    ttk.Combobox(table, textvariable=rv, values=ROOTS, width=4, state="readonly"),
                    ttk.Combobox(table, textvariable=tv, values=list(TYPES), width=11, state="readonly"),
                    ttk.Combobox(table, textvariable=ov, values=list(OCTAVES), width=12, state="readonly"),
                    ttk.Button(table, text="Remove", width=8, command=remove)))
        rows.append(row)
        redraw()

    add_btn = ttk.Button(table, text="+  Add gesture", command=lambda: add_row())
    oct_hint = ttk.Label(table, text="Octave: where the lowest note starts. 4 starts at middle C, "
                                     "so B in octave 3 is the B just below it.", style="Hint.TLabel")

    def load_rows(pairs):
        for _, _, ws in list(rows):
            for w in ws:
                w.destroy()
        rows.clear()
        for n, c in pairs:
            add_row(n, c)

    def on_mode(*_):
        """Reusing an enrollment fixes the gesture names (and K) to the saved ones."""
        reuse = mode.get() == "reuse" and enroll_var.get()
        if reuse:
            names, k = enrollment_info(enroll_var.get())
            chords = {n: c for n, c in cfg["gestures"]}
            chords.update({nv.get(): cv.get() for nv, cv, _ in rows})
            load_rows([(n, chords.get(n, ["C", "Am", "F", "G", "Em"][i % 5])) for i, n in enumerate(names)])
            k_var.set(k)
        for _, _, ws in rows:
            ws[0].configure(state="disabled" if reuse else "normal")
            ws[-1].configure(state="disabled" if reuse else "normal")
        add_btn.configure(state="disabled" if reuse else "normal")
        k_spin.configure(state="disabled" if reuse else "normal")
        enroll_box.configure(state="readonly" if mode.get() == "reuse" else "disabled")

    load_rows(cfg["gestures"])
    mode.trace_add("write", on_mode)
    enroll_var.trace_add("write", on_mode)

    # --- transition hold
    hold = card(frm, 3, "Playing")
    ttk.Label(hold, text="Hold chord between gestures", style="Card.TLabel").grid(row=1, column=0, sticky="w")
    hold_var = tk.DoubleVar(value=cfg["hold_s"])
    hold_lbl = ttk.Label(hold, width=6, style="Card.TLabel")
    hold_lbl.grid(row=1, column=2, sticky="w")

    def show_hold(*_):
        hold_lbl.configure(text=f"{hold_var.get():.1f} s")
    ttk.Scale(hold, from_=0.1, to=2.0, variable=hold_var, length=200, command=show_hold).grid(
        row=1, column=1, padx=12)
    show_hold()
    ttk.Label(hold, text="Longer = smoother transitions, but the last chord rings on after you stop.",
              style="Hint.TLabel").grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
    ttk.Label(hold, text="Model window", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=(10, 0))
    models = {l: p for l, p in MODELS.items() if os.path.exists(p)}
    model_var = tk.StringVar(value=next((l for l, p in models.items() if p == cfg["ckpt"]), next(iter(models), "")))
    ttk.Combobox(hold, textvariable=model_var, values=list(models), width=46, state="readonly").grid(
        row=3, column=1, columnspan=2, sticky="w", padx=12, pady=(10, 0))

    # --- optional second hand: finger count picks the chord type
    two = card(frm, 4, "Second hand (optional)")
    mod_var = tk.BooleanVar(value=cfg["modifier"])
    side_var = tk.StringVar(value=cfg["main_side"])
    ttk.Checkbutton(two, text="Use my other hand to change the chord type", variable=mod_var).grid(
        row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(two, text="Gesture hand on the screen's", style="Card.TLabel").grid(row=1, column=0, sticky="w",
                                                                                  pady=(6, 0))
    side_btns = [ttk.Radiobutton(two, text=t, variable=side_var, value=v)
                 for t, v in (("right", "right"), ("left", "left"))]
    for j, b in enumerate(side_btns):
        b.grid(row=1, column=1 + j, sticky="w", padx=(8, 0), pady=(6, 0))
    ttk.Label(two, text="Fingers up on the other hand: fist = single note, 1 = power chord, 2 = major, "
                        "3 = minor, 4 = 7th, 5 = minor 7th. Hand out of view = the chord chosen above.",
              style="Hint.TLabel", wraplength=520).grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def on_mod(*_):
        for b in side_btns:
            b.configure(state="normal" if mod_var.get() else "disabled")
    mod_var.trace_add("write", on_mod)
    on_mod()

    status = ttk.Label(frm, text="", style="Error.TLabel", wraplength=520)
    status.grid(row=5, column=0, sticky="w", pady=(6, 0))

    def start():
        pairs = [(nv.get().strip(), cv.get().strip()) for nv, cv, _ in rows]
        names = [n for n, _ in pairs]
        if not pairs:
            return status.configure(text="Add at least one gesture.")
        if any(not n or "," in n or "=" in n for n in names):
            return status.configure(text="Every gesture needs a name (no commas or '=').")
        if len(set(names)) != len(names):
            return status.configure(text="Gesture names must be different.")
        for n, c in pairs:
            try:
                parse_chord(c)
            except (ValueError, KeyError, IndexError):
                return status.configure(text=f"'{c}' (for {n}) is not a chord I know.")
        try:
            k = int(k_var.get())
        except (ValueError, tk.TclError):
            return status.configure(text="Repetitions must be a number from 1 to 10.")
        reuse = mode.get() == "reuse"
        result.update(gestures=names, map=",".join(f"{n}={c}" for n, c in pairs), k=k,
                      n_off=max(1, round(hold_var.get() * FPS)), enroll=enroll_var.get() if reuse else None,
                      ckpt=models.get(model_var.get(), DEFAULT["ckpt"]), modifier=bool(mod_var.get()),
                      main_side=side_var.get())
        os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
        with open(CONFIG, "w") as f:
            json.dump({"gestures": [list(p) for p in pairs], "k": k, "hold_s": round(hold_var.get(), 2),
                       "mode": mode.get(), "enroll": enroll_var.get(), "ckpt": result["ckpt"],
                       "modifier": result["modifier"], "main_side": result["main_side"]}, f, indent=1)
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=6, column=0, sticky="e", pady=(12, 0))
    ttk.Button(btns, text="Quit", command=root.destroy).grid(row=0, column=0, padx=8)
    ttk.Button(btns, text="Start", command=start).grid(row=0, column=1)
    root.bind("<Return>", lambda _: start())
    on_mode()
    root.lift()
    root.attributes("-topmost", True)
    root.after(300, lambda: root.attributes("-topmost", False))
    root.mainloop()
    return result or None
