# Project plan

Milestone draft: `reports/milestone/main.tex` (copy into Overleaf to compile; the style file
and `references.bib` live there).

## Status (2026-12-03): final report due Friday 2026-12-04, 23:59

Final report draft: `reports/final/main.tex` (tables `results_table.tex`, `results_stream.tex`,
figures in `reports/final/figures/`). Milestone files are frozen.

| Done | Result |
|------|--------|
| 9 participants, normal condition (68.8 min, 60,286 windows) | no more recordings planned |
| LOPO, 9 participants (`scripts/lopo.py --tex-dir reports/final`) | ours 0.67 / 0.74 / 0.76 / 0.74 macro-F1 at K = 1/3/5/10; k-NN 0.62, MLP 0.63 at K=5; ours wins on all 9 participants at every K |
| Threshold per K (nested LOPO): alpha = none / 2 / 1.5 / 1.25 for K = 1/3/5/10 | fixes the K=1 collapse (0.29 -> 0.67); `fewshot.default_alpha` |
| Streaming, K=5 | 4.5 false triggers/min (k-NN 23.7, MLP 18.2, no threshold 10.7), hit rate 0.91 |
| Hysteresis sweep (`scripts/sweeps.py hysteresis`) | each extra frame of n_on: ~+33 ms, -0.5 to -1.2 false triggers/min; keep n_on = 3 |
| Synthetic tremor (`scripts/sweeps.py tremor`) | ours -0.01 F1 at the largest amplitude, k-NN -0.05 |
| Instrument (`scripts/live.py`, `gesture/music.py`) | built-in audio, `--map`, live enrollment, `--modifier` second hand; encoder `checkpoints/proto_all.pt` |
| HaGRID: annotations in `~/hagrid` (outside the repo), per-user aspect correction, pretraining | linear probe 0.68 at K=5 (beats per-user baselines); pretraining ours on HaGRID: +0.01 at most, false triggers unchanged (`reports/final/hagrid/`) |
| Error analysis (`scripts/errors.py` -> `results/lopo/errors.json`) | 90% of gesture windows right, 8.8% rejected, 1.3% other gesture; false triggers 2.0/min prompted rest, 4.5 transitions, 9.4 free movement; gestures close to rest cause them (Spearman -0.57) |
| Ablations (`scripts/lopo.py --arch gru` / `--loss supcon`, `scripts/eval_normalized.py`, `scripts/ablation_table.py`) | GRU = TCN on F1 (0.76), 5.4 vs 4.5 false/min (not consistent, p=0.46); SupCon worse: 0.73 F1, 9.8 false/min (p=0.02), evaluated on normalized embeddings |
| 3 training seeds (`results/run_seeds.sh`, `scripts/seeds.py`, `scripts/seed_tables.py`) | done: report tables now seed-averaged. Ours F1 0.76 ±0.006 over seeds, false triggers 6.4 ±1.4/min (seeds: 4.5, 7.4, 7.2); ranking of methods identical in every seed. GRU 6.0 (n.s.), SupCon 10.2 (p=0.01), "no gesture" in every episode 5.9 (n.s., not adopted; live model unchanged) |
| Poster (`reports/poster/poster.tex`, tikzposter A0 landscape; figures via `scripts/figures.py --poster`) | done, compiles |
| `live.py` replayed on recordings without camera | per-frame path works, 1.3 ms/frame; camera still untested |

Remaining:
1. Try the instrument with the camera (Claire), contributions section, optional 240 fps latency video.
2. Overleaf: copy `reports/final/` (main.tex, tables, figures/, references.bib) and `reports/poster/`;
   check the page limit (body ~5.5 pages + references with the NeurIPS style).

Dropped (future work): Jester, user study, simulated-constraint recordings.

## Status (2026-11-09)

| Done | Notes |
|------|-------|
| Environment + smoke test | conda env `CS230` on Claire's Mac (see "Running on a Mac") |
| Rule-based live pipeline, latency | MacBook Air, 640×480: 29.8 fps (camera-limited), hand detection 5.8 ms/frame (p95 6.3 ms) |
| Pilot recording (Claire, `data/raw/TEST`) | 3 gestures × 5 reps, 84 s, 0.1 % frames without hand |
| Pilot baselines (k-NN, MLP, K = 3) | gestures recognized well (93–94 % of gesture windows), but macro-F1 only ~0.52 because 41 % of rest and 63 % of transition windows are predicted as a gesture |

What the pilot taught us:
- **Recognizing enrolled gestures is easy; staying silent is the hard part.** Rejection
  (threshold + hysteresis) and false triggers/min are where our method must win.
- **Label lag is real:** shifting labels by 300 ms raises k-NN macro-F1 from 0.52 to 0.60.
- **Latency:** processing is cheap, but hysteresis with n_on = 3 adds 100 ms at 30 fps,
  which alone breaks the 50 ms target.

## Milestone (tonight): fill the table without HaGRID or AWS

The table needs real held-out participants. k-NN and the per-user MLP need no training,
and our encoder can be trained on our own participants on a laptop.

| # | Task | Who | Done when |
|---|------|-----|-----------|
| 1 | Label shift (300 ms) + one handedness per recording; leave-one-participant-out (LOPO) script that writes the LaTeX table into `reports/milestone/` | Claude / Claire | script runs on `TEST` |
| 2 | Record 4–6 participants, **normal condition only**, 6 gestures × 15 reps (~10 min each) | Claire + Constance | `data/raw/P01..P0n` |
| 3 | LOPO: train prototypical encoder on the others, evaluate k-NN, MLP, ours (± threshold) at K = 1, 3, 5, 10; false triggers/min | Claude / Claire | table filled |
| 4 | End-to-end latency: film hand + `live.py --mode rules --no-midi` screen at 240 fps, count frames (gesture → display) | Claire | one number |
| 5 | Update text with real numbers, compile on Overleaf, check 3-page limit, remove `\tbd` | both | submitted |

The "Pretrained + linear head" row needs a public-data encoder; drop it from the milestone
table if HaGRID is not ready.

## After the milestone (final report)

Ordered by value for the final report:

1. **More participants** (target 8–10), with the **full protocol** including the three
   simulated constraints. Ideally 1–2 people with real motor constraints.
2. **Rejection and triggering**, the core problem the pilot exposed:
   - tune α, n_on / n_off and W on validation participants;
   - report false triggers/min on free-movement segments next to window F1;
   - decide how transitions count (the hand pre-shapes during GET READY);
   - trade-off curve latency vs. false triggers (n_on = 1, 2, 3).
3. **HaGRID pretraining as an ablation** (promised in the proposal; matters because
   with few participants the encoder may overfit):
   - download annotations only, `scripts/prepare_hagrid.py`;
   - **fix the aspect-ratio bug**: HaGRID landmarks are normalized by image width and
     height, but `load_static_npz` uses aspect = 1, so hands are squashed. Annotations do
     not contain image sizes; get them from image metadata or estimate them;
   - check left/right conventions against our recordings;
   - pretrain (proto + CE), compare with / without pretraining. Fills the
     "Pretrained + linear head" baseline row.
4. **Ablations:** SupCon vs. proto, TCN vs. GRU.
5. **Robustness:** simulated constraints (real recordings) and synthetic tremor.
6. **Jester** (optional, if time): keypoint extraction on AWS (CPU-bound), pilot with
   `--limit 2000` first; Jester is 12 fps and ~100 px tall, so detection may fail often.
7. **Latency:** true end-to-end with sound (slow-motion video of hand + speaker).
8. **Qualitative:** confusion matrices, t-SNE of embeddings.
9. **User study:** participants play a chord progression, measure success rate.
10. **Music interface** (needed for the user study and the demo), in this order:
    - **direct audio output** from Python (`sounddevice`), so sound works on Mac and Windows
      with no synth setup; keep MIDI for nicer sounds;
    - **user-defined mapping by gesture name**, with chord or note names converted to MIDI:
      `live.py --map fist=C,peace=Am,thumb=G7` or single notes `fist=C4,peace=E4`
      (today `--progression` maps by recording order and only knows C-major chords);
    - **live enrollment** in `live.py`: "show me each gesture 3 times", then play
      (today enrollment reads a `record.py` recording);
    - **second hand as a voicing modifier** (optional, rule-based finger count, no learning,
      no new recordings). The main hand picks the chord root with its personalized gestures;
      the modifier hand picks the voicing:

      | Modifier hand | Plays (root C) |
      |---------------|----------------|
      | absent | the chord mapped to the gesture (one-hand users keep full use) |
      | fist | single note: C |
      | 1 finger | power chord (5): C-G |
      | 2 fingers | major: C-E-G |
      | 3 fingers | minor: C-Eb-G |
      | 4 fingers | dominant 7: C-E-G-Bb |
      | 5 fingers | minor 7: C-Eb-G-Bb |

      Needs MediaPipe with 2 hands (~6 ms/frame now, so there is room) and a reliable way
      to tell the hands apart: use image position fixed at start-up, not MediaPipe's
      left/right label (it flips). When the modifier changes while a chord sounds, re-voice
      the chord. Two-hand *gestures* (both hands forming one gesture) are out of scope.
11. **Live demo** for the poster session (stable, with sound).

## Recording protocol (per participant, ~25 min)

1. The participant chooses **6 gestures** of their own (any static pose or small movement),
   names them (no accents or spaces), and we note a one-line description of each.
2. `normal` condition, 15 reps per gesture (~10 min; enough for K = 10 + 5 query reps):
   `python scripts/record.py --participant P01 --gestures a,b,c,d,e,f --reps 15`
3. Simulated motor constraints, 8 reps each (~5 min each; evaluated at K = 5):
   `--condition two_fingers`, `--condition wrist_only`, `--condition reduced_amplitude`.
   The participant re-performs adapted versions of the same 6 gestures, with the same names.
4. Each recording ends with 60 s of free movement (no gestures) for false triggers/min.

Rules:
- Only keypoints are saved, never video. Ask each participant for verbal consent and use
  anonymous ids (`P01`, `P02`, ...); keep the id ↔ person table outside the repo.
- Use the **same id** for every session of the same person.
- Recordings stopped with Q are saved but marked incomplete and skipped by the loaders.
- `data/raw/TEST` is for pilots only; never use it in experiments.
- Copy `data/raw/` to the shared drive / S3 after each session; it is git-ignored.

Split (fixed before looking at results): leave-one-participant-out for the milestone; with
8+ participants, a fixed train / val / test split can be added for tuning.

## Running on a Mac

- Environment: `conda activate CS230` (Python 3.11, `pip install -r requirements.txt`).
- Camera: grant camera permission to the terminal app (Terminal or VS Code), then quit and
  reopen it. Disable Continuity Camera on nearby iPhones, otherwise camera index 0 may be an
  iPhone that returns black frames (`--camera 1` as a fallback). `open_camera` waits for
  non-black frames.
- Sound: macOS has no built-in General MIDI synth, so `live.py` without `--no-midi` fails.
  Enable the IAC Driver (Audio MIDI Setup) and play it through GarageBand, or add a
  direct-audio mode.
- GPU: `train.py` only uses CUDA and `evaluate.py` is CPU-only. CPU convolutions are slow on
  Apple silicon (~10–35× slower than the equivalent matmul); MPS is ~12× faster. Add MPS
  support and cache embeddings in `evaluate.py` before large evaluations.
- opencv 5 and pygame each bundle SDL2; macOS warns about possible crashes when both are
  loaded (MIDI mode). If `live.py` crashes, pin `opencv-python<5`.

## AWS (after the milestone)

The encoder has ~0.42 M parameters on 16×21×2 inputs: a GPU helps but is not essential.
The expensive step is **MediaPipe on Jester videos, which is CPU-bound**. So:
- training: one `g4dn.xlarge` (T4) or similar is plenty; `train.py` picks CUDA automatically;
- Jester extraction: a many-vCPU CPU instance (e.g. c6i/c7i, spot) with `--workers $(nproc)`;
- stop instances when idle; keep data on S3 / EBS.

```
git clone <repo> && cd <repo>
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/prepare_hagrid.py --ann ~/hagrid/annotations --out data/hagrid.npz --max-per-class 20000
python scripts/train.py --static data/hagrid.npz --loss proto --epochs 30 --out checkpoints/proto_pre.pt
python scripts/train.py --static data/hagrid.npz --loss ce    --epochs 30 --out checkpoints/ce_pre.pt
python scripts/train.py --own data/raw --train P01,P02,P03,P04,P05 --val P06 \
    --init checkpoints/proto_pre.pt --loss proto --epochs 20 --out checkpoints/proto_ft.pt
python scripts/evaluate.py --own data/raw --test P07,P08 --proto checkpoints/proto_ft.pt \
    --ce checkpoints/ce_pre.pt --ks 1,3,5,10 --episodes 20 --robustness --stream
```

## Design decisions (current defaults)

- 2D keypoints (x, y) so our data matches HaGRID, whose landmarks are 2D. One hand.
- Normalization: x scaled by the frame aspect ratio, wrist origin, scale = wrist→middle-MCP
  distance, left hands mirrored.
- Windows: W = 16 frames (~0.5 s at 30 fps), stride 2. A window is labeled with a
  gesture if ≥ 80 % of its frames are that gesture, "no gesture" if ≥ 80 % are
  rest/transition, otherwise it is ambiguous and excluded from F1.
- Labels come from prompt timing; participants react ~300 ms late (to be corrected by
  shifting labels).
- Encoder: 4-layer dilated TCN (hidden 128) on positions + velocities → 64-d embedding.
- Classes per user: their gestures + "no gesture". Every method is enrolled with K reps
  per gesture and K rest chunks. Ours also rejects inputs farther than
  α · (95th pct support distance) from the nearest prototype (α = 1.5, to tune on val).
- Support and query come from **different repetitions**, never from the same one.
- Trigger: n_on = 3 consecutive frames to start a chord, n_off = 3 to stop (100 ms at 30 fps).
- MIDI: `pygame.midi`. Windows has a built-in GS Wavetable synth (no setup, adds tens of
  ms; loopMIDI + a soft synth is faster). macOS: see "Running on a Mac".
- Latency reported by `live.py` = camera frame received → MIDI sent. For true end-to-end,
  film hand + speaker with a phone in slow motion (240 fps) once and count frames.

## Risks

- **Too few participants** → record tonight; 4–6 is enough for the milestone.
- **False triggers during rest and transitions** (seen in the pilot) → rejection threshold,
  hysteresis, tuning on validation participants.
- **Latency target vs. hysteresis** → n_on = 3 alone is 100 ms; measure the trade-off.
- **Overfitting with few participants** → HaGRID pretraining, augmentation.
- **HaGRID poses are static and aspect-distorted** → fix before use; dynamic gestures depend
  on our own data until Jester is processed.
- **Threshold too strict under tremor** (seen on synthetic data) → tune α on val, train with
  `--strong-tremor`.
