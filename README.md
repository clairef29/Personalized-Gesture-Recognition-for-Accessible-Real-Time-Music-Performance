# Personalized-Gesture-Recognition-for-Accessible-Real-Time-Music-Performance
A webcam-based musical instrument you play with gestures you define yourself. Enroll a few examples, map them to notes or chords, and play live via MIDI, with no retraining. Few-shot, open-set, low-latency (&lt;50 ms) gesture recognition.

CS230 project, Claire Fitussi and Constance Rouffet. See [PLAN.md](PLAN.md) for the plan and protocol.

## Setup
```
python -m venv .venv
.venv\Scripts\activate            # Linux/AWS: . .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke_test.py      # synthetic end-to-end check, no webcam needed
```
The MediaPipe hand model is downloaded to `models/` on first use.

## Layout
| Path | What |
|------|------|
| `gesture/preprocess.py` | normalization (wrist origin, palm scale, mirroring), sliding windows + labels |
| `gesture/augment.py` | rotation/scale, time warp, synthetic tremor, jitter, keypoint dropout |
| `gesture/models.py` | TCN and GRU encoders |
| `gesture/fewshot.py` | episodes, prototypical + SupCon losses, our classifier and the 3 baselines |
| `gesture/evaluation.py` | episodic macro-F1 on held-out participants, streaming false triggers/min |
| `gesture/realtime.py` | MediaPipe HandLandmarker, hysteresis trigger, MIDI output, latency log |
| `scripts/record.py` | guided recording tool (keypoints only) |
| `scripts/live.py` | live instrument (rule-based or learned), latency |
| `scripts/train.py` | episodic (pre)training / fine-tuning |
| `scripts/evaluate.py` | results table, robustness, false triggers |
| `scripts/prepare_hagrid.py`, `scripts/extract_keypoints.py` | public data → keypoints |

## Quick start
```
python scripts/live.py --mode rules                       # finger count -> chords, prints latency
python scripts/record.py --participant P01 --gestures fist,peace,pinch,wave,thumb,point --reps 15
python scripts/live.py --mode model --ckpt checkpoints/proto_ft.pt --enroll data/raw/P01/normal_<timestamp>.npz --k 5
```
