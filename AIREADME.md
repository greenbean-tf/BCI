# AIREADME: Architecture Reference (v1, `combine_all/`)

> A short design document that is the single source of truth for the v1 architecture. It is also given as context to AI coding assistants.

---

## Project Overview

A VR-BCI calibration system. An osu!mania game interface collects EEG data, a deep-learning model predicts 4-class motor imagery (MI) in real time, and an RL bandit algorithm automatically optimizes the online calibration process.

## Core Modules

### 1. `main.py`: Main Controller (`MainController`)

- Manages the account system and the game flow (song selection → play → results → training/calibration).
- Starts worker threads: `data_logger_worker` (EEG logging) and `rl_loop_worker` (RL closed loop).
- Connects the DL and RL subsystems through `model_interface` and `RL_interface`.

### 2. `RL/bandit.py`: NeuralUCB Contextual Bandit

**Upgraded 2026-04-09: LinUCB → NeuralUCB**

#### Architecture

- `BanditAction`: 4 actions (INCLUDE, DISCARD, HIGH_WEIGHT, LOW_WEIGHT)
  - **ONLINE_UPDATE has been removed**
- `RewardMLP`: a lightweight MLP (context_dim → 64 → 32 → 1), one per action
- `NeuralContextualBandit`:
  - Selection: MLP prediction + gradient-norm exploration bonus (NeuralUCB)
  - Update: MSE loss + experience replay buffer (most recent 500 samples)
  - Device: CPU/GPU chosen by the `BANDIT_DEVICE` variable
- `UpdateScheduler`: weighted quality-score scheduling (strategy B)
  - HIGH_WEIGHT = 2.0, INCLUDE = 1.0, LOW_WEIGHT = 0.3, DISCARD = 0.0
  - An update triggers when the accumulated score is ≥ 15.0
- `ContextNormalizer`: running min-max normalization
- `ContextualBandit`: legacy alias → `NeuralContextualBandit`

#### Context Vector (4-D)

```
[MEAN_ENTROPY, MEAN_MARGIN, DELTA_LOSS, ALPHA_POWER_NORM]
```

Note: the 3rd dimension changed from DELTA_ACC to DELTA_LOSS.

#### Reward

```
r_t = -ΔLoss_t - λ * T_t - μ * γ_t * LQP_base_t
```

- ΔLoss = current_val_loss − last_val_loss (a continuous, differentiable signal)
- Clipped to [−2.0, 2.0]

#### Checkpoint Format

- `neural_ucb_v1`: MLP state_dict + optimizer state_dict + replay buffers
- An old LinUCB checkpoint is detected on load, then discarded and rebuilt.

### 3. `RL/RL_interface.py`: RL Interface

- Holds the `NeuralContextualBandit`, the `ContextNormalizer` and the `UpdateScheduler`.
- `extract_per_hit_context()`: builds the context vector from EEG + probabilities
  - Entropy, margin, deltaValLoss, alpha power
- Attributes: `deltaValLoss` and `rlLoopDeltaValLoss` (smoothed reward signals)

### 4. `EEG_DL/EEG/model_interface.py`: DL Model Interface

- Manages the EEGReader, the EEGPredictor and the training pipelines.
- `train_or_calib()`: trains or calibrates and returns session_records
  - Computes `deltaValLoss` and `rlLoopDeltaValLoss`
  - `lastValLoss` tracks the previous val_loss
- Model versioning: `Trained_Model_vXXX` / `Calibed_Model_vXXX` / `RL_Loop_Model_vXXX`

### 5. `EEG_DL/EEG/EEG_Train.py`: Training Pipeline

- `EEGTrainingPipeline`: wraps the BraindecodeTrainer
- `_run_braindecode_training()` returns a `(val_acc, val_loss)` tuple
- `run_training()` passes the tuple back to model_interface

### 6. `EEG_DL/EEG/data_process_np.py`: Data Processing

- `prepare_datasets_RL_v1()`: makes one bandit decision per hit on the RL path
  - Integrates `UpdateScheduler.record(action)`
  - The ONLINE_UPDATE branch no longer exists

### 7. `osu/`: Game Interface

- `game_view.py`: Pygame rendering
- `osu_parser.py`: .osu beatmap parsing
- `osu_interface.py`: key mapping (Left = 0, Right = 1, Down = 2, Up = 3)

## Data Flow

```mermaid
flowchart TD
    HW["EEG hardware"] --> LSL["LSL"] --> R["EEGReader"] --> BUF["CSV / buffer"]
    GAME["osu! game"] --> MK["Marker labels"]
    BUF --> DP["data_process_np"]
    MK --> DP
    DP --> PT[".pt files"]
    PT --> B{"Bandit (NeuralUCB)"}
    B -->|INCLUDE| IN["Add to training set"]
    B -->|DISCARD| DC["Drop"]
    B -->|HIGH_WEIGHT| HW2["Smaller stride"]
    B -->|LOW_WEIGHT| LW["Larger stride"]
    IN --> US{"UpdateScheduler<br/>quality score >= 15.0?"}
    HW2 --> US
    LW --> US
    US -->|yes| TP["EEGTrainingPipeline"]
    TP --> RW["val_loss -> compute_reward"]
    RW --> BU["Bandit update (experience replay)"]
    BU --> B
```

## Configuration

- `config.py`: global constants (SAMPLE_RATE = 500, N_Class = 4, channel settings, etc.)
- `global_value.py`: dynamic runtime paths
- `BANDIT_DEVICE` (in bandit.py): device for the bandit MLP

## Class ↔ Key Mapping

Left = 0, Right = 1, Down = 2, Up = 3
