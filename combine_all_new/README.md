# combine_all_new: VR-BCI Rhythm-Game Calibration System (v2)

Players control a 4-lane rhythm game (osu!mania 4K style) through EEG motor imagery. A reinforcement-learning agent, a **NeuralUCB contextual bandit**, calibrates the deep-learning classifier automatically while the game is being played.

This is the refactored, current version of the system. For the project overview, see the [root README](../README.md).

## Key Features

- **NeuralUCB contextual bandit.** Chooses a data-selection strategy for each trial from EEG quality features: prediction entropy, top-1/top-2 margin and alpha-band power.
- **Buffered rolling evolution.** During a song the classifier is not updated at high frequency. A DL update fires only after enough quality score has been accumulated.
- **Dual-buffer experience replay.** Mixes stable historical data with recent high-quality data to avoid overfitting to a single session.
- **Live model switching.** When the RL loop produces an updated model, the prediction thread switches to it safely through a lock.

## Directory Structure

```
combine_all_new/
├── main.py              # Entry point
├── core/                # Game-flow control
├── eeg/                 # EEG acquisition, prediction, training
├── rl/                  # Reinforcement learning (bandit + scheduler + replay memory)
├── osu/                 # osu!mania game interface
└── account/             # Per-user account data (models, recordings, bandit state)
```

## Requirements

- Python 3.10+
- PyTorch, NumPy, SciPy, scikit-learn
- Braindecode, pylsl, Pygame

## Run

```bash
python main.py
```

## RL Loop Workflow

```mermaid
sequenceDiagram
    participant G as Game (song playing)
    participant R as RL loop thread
    participant B as NeuralUCB bandit
    participant S as UpdateScheduler
    participant M as Replay memory
    participant P as Predictor thread

    loop every 3 s while the song plays
        G->>R: latest EEG snapshot + prediction probabilities
        R->>B: context (entropy, margin, alpha power)
        B-->>R: action (INCLUDE / HIGH_WEIGHT / LOW_WEIGHT)
        R->>M: store trial in dynamic buffer
        R->>S: add quality score
        alt accumulated score >= 7.0
            R->>M: sample 30% stable + 70% dynamic
            R->>R: fine-tune DL_n -> DL_n+1
            R->>P: reload model (lock-protected)
            R->>B: reward = -ΔLoss, update
        end
    end
    G->>R: song ends -> one unconditional DL + RL update
```

1. While a song plays, the background RL loop keeps collecting EEG data.
2. For each trial the bandit chooses INCLUDE / HIGH_WEIGHT / LOW_WEIGHT. (v2 dropped the DISCARD action that v1 had.)
3. The UpdateScheduler accumulates quality scores and triggers a DL model update when the total reaches 7.0.
4. Each update fine-tunes on a mixture of the stable buffer (30 %) and the dynamic buffer (70 %).
5. The new model is switched into the inference thread immediately.
6. When the song ends, the DL model and the RL bandit are each updated once, unconditionally.

For the full design (two-phase loop, replay buffers, thread safety, hyperparameters), see [AIREADME.md](AIREADME.md).

## Changelog

- Fixed a bug in `eeg/data_loader.py`. In `calib` mode, `st < 0` produced extracted segments of different lengths, so `np.stack` raised a `ValueError`. Debug logging was added as well.
