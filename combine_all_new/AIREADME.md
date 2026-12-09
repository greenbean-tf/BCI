# combine_all_new: AIREADME (Architecture & Design Decisions)

> The internal design reference for v2 and the single source of truth for its architecture and design decisions. It is also given as context to AI coding assistants.

## Project Overview

A VR-BCI rhythm-game calibration system. EEG signals control an osu!mania 4K rhythm game, and an RL agent (a contextual bandit) calibrates the DL classifier automatically.

## Architecture

```
combine_all_new/
├── main.py                    # Entry point
├── config.py                  # Global immutable constants (EEG / TCP / game / RL / paths)
├── global_state.py            # Global mutable state (buffers / paths / live status)
├── log_class.py               # Tee stdout to a log file
├── rl_pretrain.py             # Offline RL pretraining script
│
├── core/                      # Game-flow control
│   ├── app_controller.py      # MainController
│   ├── level_runner.py        # Play loop for a single song
│   ├── intermission.py        # Results screen + train / calibrate
│   ├── rl_loop.py             # RL closed-loop background thread (buffered rolling evolution)
│   ├── test_model_runner.py   # Model testing
│   └── account_manager.py     # Account management
│
├── eeg/                       # EEG subsystem
│   ├── config.py              # ⚠ shim → re-exports root config.py
│   ├── global_state.py        # ⚠ shim → re-exports root global_state.py
│   ├── eeg_reader.py          # LSL acquisition + CSV logging
│   ├── eeg_predictor.py       # Background inference thread (protected by threading.Lock)
│   ├── eeg_trainer.py         # Training pipeline
│   ├── braindecode_trainer.py # Braindecode trainer
│   ├── eeg_model.py           # EEGNet model definition
│   ├── data_loader.py         # Data loading + RL v1/v2 datasets
│   ├── model_interface.py     # Model-management facade
│   ├── preprocess.py          # Preprocessing (demean, bandpass)
│   ├── lsl_utils.py           # LSL inlet creation
│   └── tcp_utils.py           # TCP server / client
│
├── rl/                        # RL subsystem
│   ├── bandit.py              # NeuralUCB + UpdateScheduler + ExperienceReplayMemory
│   ├── rl_interface.py        # RL interface (bandit + normalizer + scheduler)
│   └── rl_pretrain/           # Offline pretraining data + logs
│       └── data/              # Pretraining .pt files (source of the stable buffer)
│
└── osu/                       # osu!mania game interface
    ├── osu_interface.py
    ├── osu_parser.py
    └── game_view.py
```

### Module Dependencies

`core/app_controller.py` is the composition root: it builds every subsystem and hands the instances to the flow modules.

```mermaid
flowchart TD
    main["main.py"] --> app["core/app_controller.py<br/>(composition root)"]

    app --> acct["core/account_manager.py"]
    app --> lvl["core/level_runner.py"]
    app --> inter["core/intermission.py"]
    app --> test["core/test_model_runner.py"]
    app --> rlloop["core/rl_loop.py"]

    app --> osu["osu/osu_interface.py"]
    lvl --> parser["osu/osu_parser.py"]

    app --> rli["rl/rl_interface.py"]
    rli --> bandit["rl/bandit.py"]
    rlloop --> bandit
    inter --> bandit
    rlloop --> pps["eeg/preprocess.py"]

    app --> mi["eeg/model_interface.py"]
    app --> lsl["eeg/lsl_utils.py"]
    app --> tcp["eeg/tcp_utils.py"]
    mi --> reader["eeg/eeg_reader.py"]
    mi --> pred["eeg/eeg_predictor.py"]
    mi --> trainer["eeg/eeg_trainer.py"]
    mi --> loader["eeg/data_loader.py"]
    trainer --> bd["eeg/braindecode_trainer.py"]
    trainer --> model["eeg/eeg_model.py"]
    pred --> model
    pred --> pps
```

## RL Loop Architecture: Buffered Rolling Evolution

### Design Principles

- **No high-frequency updates.** The DL model stays at DL_n while a song plays.
- **Score-based progression.** UpdateScheduler (scoreThreshold = 7.0) triggers DL_n → DL_{n+1} only after enough score accumulates.
- **Experience-replay protection.** A mix of the stable buffer (30 %) and the dynamic buffer (70 %) prevents overfitting.
- **Live model sync.** After an update, the predictor's model is swapped safely under a threading.Lock.
- **Real-time data source.** Live data comes from global_state.eeg_buffer + prob_buffer; historical .pt files are not read.

### Two-Phase Architecture (`rl_loop.py`)

```mermaid
flowchart TD
    subgraph P1["Phase 1: real-time collection (every 3 s)"]
        A["EEG snapshot from eeg_buffer<br/>+ latest probs from prob_buffer"] --> B["Preprocess (demean + bandpass)"]
        B --> C["Extract context"]
        C --> D["Bandit decision"]
        D --> E["UpdateScheduler accumulates score<br/>(DL frozen, records kept as pending)"]
    end
    E --> F{"shouldUpdate?"}
    F -->|no| A
    F -->|yes| G
    subgraph P2["Phase 2: conditional update"]
        G["ExperienceReplayMemory.sample<br/>(30% stable + 70% dynamic)"] --> H["model_interface.train_rl_loop_update()<br/>DL_n -> DL_n+1"]
        H --> I["eeg_predictor.reload_model() (lock)"]
        I --> J["Bandit reward update"]
    end
    J --> A
```

**Phase 1: real-time data collection (every 3 seconds)**

- Takes an EEG snapshot from global_state.eeg_buffer and the latest prediction probabilities from prob_buffer.
- Preprocessing (demean + bandpass) → context extraction → bandit decision → UpdateScheduler accumulation.
- The DL model is not touched. Records are kept as pending.

**Phase 2: conditional update (when shouldUpdate)**

- ExperienceReplayMemory.sample (30 % stable + 70 % dynamic)
- model_interface.train_rl_loop_update() → DL_{n+1}
- eeg_predictor.reload_model() 🔒 lock
- Bandit reward update

### At the End of a Song

- In the intermission, DL + RL are each updated once, unconditionally (the UpdateScheduler is bypassed).
- save_hq_buffer() persists the dynamic buffer → account/{user}/hq_buffer.pt

## ExperienceReplayMemory: Dual Buffer

| Buffer | Source | Behavior | Sampling ratio |
|---|---|---|---|
| Stable_Buffer | rl/rl_pretrain/data/*.pt | Loaded once at startup, read-only | 30 % |
| Dynamic_Buffer | INCLUDE / HIGH_WEIGHT data collected during play | Grows continuously, deque(maxlen=2000) | 70 % |

### Persistence

- save_buffer(): keeps the top 100 samples of the dynamic buffer by qualityScore → hq_buffer.pt
- load_buffer(): at startup, tries to load hq_buffer.pt to pre-fill the dynamic buffer

## Thread Safety

| Shared resource | Protection |
|---|---|
| eeg_predictor.model | threading.Lock (modelLock) |
| global_state.NOW_FT_CHECKPOINT | write the path first → acquire lock → reload |

## Bandit Action Quality Scores

| Action | Score | Effect |
|---|---|---|
| HIGH_WEIGHT | 2.0 | stride halved |
| INCLUDE | 1.0 | standard stride |
| LOW_WEIGHT | 0.7 | stride doubled |

Action space (n_actions = 3):

- A0 · INCLUDE: add to the training buffer (default behavior)
- A1 · HIGH_WEIGHT: add to the buffer with high weight
- A2 · LOW_WEIGHT: add to the buffer with low weight

## Context Definition (3-D)

The context is a compact description of the state, distilled from the EEG data. It does not include deltaLoss, which is used only to compute the reward.

| Index | Name | Source |
|---|---|---|
| 0 | MEAN_ENTROPY | Entropy of the DL-predicted class distribution |
| 1 | MEAN_MARGIN | Difference between the top-1 and top-2 class probabilities |
| 2 | ALPHA_POWER_NORM | Alpha-band (8–13 Hz) power over channels C3 / Cz / C4 |

## ContextNormalizer (EMA + Sigmoid)

- Tracks the mean and variance with an EMA (α = 0.05). This replaces running min-max, under which a single outlier could leave the range permanently stretched.
- z-score → sigmoid, squashed into [0, 1]
- The first sample returns the neutral value 0.5

## Key Hyperparameters

- `scoreThreshold = 7.0`: UpdateScheduler trigger threshold
- `maxDynamicSize = 2000`: dynamic buffer capacity
- `stableRatio = 0.3`: stable-buffer sampling ratio
- `topK = 100`: number of samples kept by save_buffer
- `rl_ft_pipeline.epochs = 3`: fine-tuning epochs per RL-loop update
- `context_dim = 3`: context dimension (entropy, margin, alpha power)
- `n_actions = 3`: number of BanditActions (INCLUDE / HIGH_WEIGHT / LOW_WEIGHT)
