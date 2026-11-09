# Project plan

Goal for the milestone: a filled results table (macro-F1 vs K for 3 baselines + our
prototypical encoder) on real held-out participants, plus a latency number and a
false-trigger rate. Everything else (Jester, SupCon vs proto, GRU vs TCN, user study,
demo) comes after.

## Critical path

Data collection is the bottleneck: no table without participants. Start recording
**now**, in parallel with the public data and AWS setup.

| # | Task | Where | Who (suggested) | Done when |
|---|------|-------|-----------------|-----------|
| 0 | `pip install -r requirements.txt`, `python scripts/smoke_test.py` | laptop | both | prints SMOKE TEST PASSED |
| 1 | Rule-based live pipeline, latency: `python scripts/live.py --mode rules --seconds 60` | laptop | Constance | ms numbers for milestone §3 |
| 2 | Pilot recording on yourselves (check labels, fps, % no-hand) | laptop | both | 2 recordings that look right |
| 3 | Record participants (protocol below) | laptop | Constance (+ Claire) | ≥ 6 participants |
| 4 | Download HaGRID **annotations only**, `scripts/prepare_hagrid.py` | laptop or AWS | Claire | `data/hagrid.npz` |
| 5 | AWS instance, pretrain proto + CE encoders on HaGRID | AWS | Claire | `proto_pre.pt`, `ce_pre.pt` |
| 6 | Fine-tune proto on train participants, evaluate on test | AWS | Claire | LaTeX rows from `evaluate.py` |
| 7 | Write milestone (fill `\tbd`s) | — | both | PDF |
| — | *After milestone:* Jester keypoints (`extract_keypoints.py`), SupCon vs proto, TCN vs GRU, W / hysteresis / α tuning on val participants, leave-one-participant-out CV, user study, live demo | | | |

## Recording protocol (per participant, ~25 min)

1. The participant chooses **6 gestures** of their own (any static pose or small movement),
   names them, and we note a one-line description of each.
2. `normal` condition, 15 reps per gesture (~8 min; enough for K = 10 + 5 query reps):
   `python scripts/record.py --participant P01 --gestures a,b,c,d,e,f --reps 15`
3. Simulated motor constraints, 8 reps each (~5 min each; evaluated at K = 5):
   `--condition two_fingers`, `--condition wrist_only`, `--condition reduced_amplitude`.
   The participant re-performs adapted versions of the same 6 gestures, with the same names.
4. Each recording ends with 60 s of free movement (no gestures) for false triggers/min.

Only keypoints are saved, never video. Still, ask each participant for verbal consent and
use anonymous ids (P01, P02, ...). Copy `data/raw/` to the shared drive / S3 after
each session; it is git-ignored.

Split (fixed before looking at results): e.g. with 8 participants, 5 train / 1 val / 2 test.
After the milestone, switch to leave-one-participant-out to get error bars.

## AWS

The encoder has ~0.4 M parameters on 16×21×2 inputs: a GPU helps but is not essential.
The expensive step is **MediaPipe on Jester videos, which is CPU-bound**. So:
- training: one `g4dn.xlarge` (T4) or similar is plenty; `train.py` picks CUDA automatically;
- Jester extraction: a many-vCPU CPU instance (e.g. c6i/c7i, spot) with `--workers $(nproc)`;
  pilot with `--limit 2000` first and check the % of frames without a hand: Jester is
  12 fps and ~100 px tall, so detection may fail often.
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
- Normalization: wrist origin, scale = wrist→middle-MCP distance, left hands mirrored.
- Windows: W = 16 frames (~0.5 s at 30 fps), stride 2. A window is labeled with a
  gesture if ≥ 80 % of its frames are that gesture, "no gesture" if ≥ 80 % are
  rest/transition, otherwise it is ambiguous and excluded from F1.
- Encoder: 4-layer dilated TCN (hidden 128) on positions + velocities → 64-d embedding.
- Classes per user: their gestures + "no gesture". Every method is enrolled with K reps
  per gesture and K rest chunks. Ours also rejects inputs farther than
  α · (95th pct support distance) from the nearest prototype (α = 1.5, to tune on val).
- Support and query come from **different repetitions**, never from the same one.
- Trigger: n_on = 3 consecutive frames to start a chord, n_off = 3 to stop.
- MIDI: `pygame.midi` to Windows' built-in GS Wavetable synth (no setup, but adds tens of ms).
  For the final latency numbers, use loopMIDI + a low-latency soft synth.
- Latency reported by `live.py` = camera frame received → MIDI sent. For true end-to-end,
  film hand + speaker with a phone in slow motion (240 fps) once and count frames.

## Risks

- **Too few participants** → start recording today; 6 is enough for the milestone.
- **HaGRID poses are static** → pretraining uses pseudo-windows (repeated pose + drift);
  dynamic gestures depend on our own data until Jester is processed.
- **Label lag** (people react ~300 ms after the prompt) → 1 s "get ready" phase and the
  80 % purity rule; inspect a few recordings and shift labels if needed.
- **Threshold too strict under tremor** (seen on synthetic data) → tune α on val, train with
  `--strong-tremor`.
