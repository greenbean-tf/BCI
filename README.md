# Closed-Loop BCI Rhythm Game with RL-Driven Online Calibration

A motor-imagery (MI) **brain–computer interface** in which the player controls a 4-lane rhythm game (osu!mania 4K style) with EEG signals. A deep-learning classifier decodes four MI classes in real time, and a **NeuralUCB contextual bandit** decides, trial by trial, how much each newly recorded EEG trial should be trusted when the classifier is fine-tuned online. The game is the calibration procedure, so each round of play also yields new labeled training data.

![System architecture](docs/images/system_architecture.png)

*Overall system concept. The headset streams EEG to the game front-end. Calibration and play sessions produce a labeled dataset, and the Python learning back-end preprocesses and auto-labels the data and then trains the decoder used during play.*

---

## Highlights

- **Game-based calibration.** The rhythm game supplies the labels: each falling note marks the lane (class) the player should imagine and when. This replaces the tedious cue-based calibration of a conventional BCI with gameplay.
- **Real-time EEG decoding.** EEG arrives over Lab Streaming Layer (LSL). A background thread classifies the most recent 1 s window (500 samples at 500 Hz) every 10 ms with a custom multi-kernel **EEGNet** variant.
- **RL-based data selection.** A NeuralUCB contextual bandit looks at signal-quality features of each trial (prediction entropy, top-1/top-2 margin, alpha-band power over C3/Cz/C4). It then chooses to **include**, **up-weight**, **down-weight**, or (in v1) **discard** the trial. The reward is the resulting drop in validation cross-entropy loss (ΔLoss), which gives a smoother signal than a change in accuracy.
- **Buffered rolling evolution (v2).** The model is not updated after every trial. An `UpdateScheduler` adds up quality scores and fine-tunes only when a threshold is reached. A dual-buffer experience replay (30 % stable pretraining data + 70 % recent high-quality data) prevents overfitting to one session.
- **Hot model swapping.** Once a background fine-tune finishes, the inference thread switches to the new model while the song is still playing, with the swap protected by a `threading.Lock`.

---

## Closed-Loop Overview

```mermaid
flowchart LR
    subgraph Acquisition
        EEG["EEG headset"] --> LSL["LSL stream"]
        LSL --> Reader["EEGReader<br/>(ring buffer + CSV log)"]
    end

    subgraph Inference["Real-time inference"]
        Reader --> Pre["Demean + 1-40 Hz bandpass"]
        Pre --> Model["EEGNet (4-class MI)"]
        Model --> Pred["Prediction + softmax probs"]
    end

    subgraph Game["Rhythm game (Pygame)"]
        Pred --> Hit["Hit judgment<br/>(+/-150 ms window)"]
        Notes["Beatmap notes<br/>(ground-truth markers)"] --> Hit
    end

    subgraph Learning["Online calibration"]
        Notes --> Data["Labeled trials"]
        Reader --> Data
        Data --> Ctx["Context:<br/>entropy, margin, alpha power"]
        Ctx --> Bandit["NeuralUCB bandit<br/>INCLUDE / HIGH_WEIGHT / LOW_WEIGHT"]
        Bandit --> Sched["UpdateScheduler<br/>(score >= threshold?)"]
        Sched --> FT["Fine-tune EEGNet<br/>(replay: 30% stable + 70% dynamic)"]
        FT -->|"ΔLoss reward"| Bandit
    end

    FT -->|"hot swap (lock)"| Model
```

---

## Repository Structure

| Path | Description |
|------|-------------|
| [`combine_all_new/`](combine_all_new/) | **Current system (v2).** A refactored, modular code base with the online RL loop (buffered rolling evolution, dual-buffer replay, hot model swapping). See its [README](combine_all_new/README.md). |
| [`combine_all/`](combine_all/) | **First integrated system (v1).** It joins the EEG deep-learning pipeline, the RL bandit and the osu! interface in one program. The technical walkthrough below covers this version. |
| [`standalone_train_tsai/`](standalone_train_tsai/) | A standalone offline training script for studying the classifier on one subject's recordings. |
| [`Historical_design_process/`](Historical_design_process/) | Design notes kept during development (DL, RL, UI/game). |
| [`EXECUTION_FLOW.md`](EXECUTION_FLOW.md) | Environment setup and run instructions. |
| [`AIREADME.md`](AIREADME.md) | A short architecture reference for v1. |
| [`rl_analysis.md`](rl_analysis.md) | Detailed analysis of the RL subsystem. |
| [`record.md`](record.md) | Development log. |
| [`plot_acc_vs_time.py`](plot_acc_vs_time.py) | Plots accuracy over time from recorded sessions. |

---

## Example Result

![EEGNet accuracy during RL pretraining](docs/images/rl_pretrain_eegnet_accuracy.png)

*Training and validation accuracy of the EEGNet classifier across the update rounds of offline RL pretraining (4-class MI, sliding-window stride = 100). Validation accuracy holds at about 66 %, far above the 25 % chance level.*

---

## Getting Started

Requirements: Python 3.10+ (the v1 environment pins Python 3.12), PyTorch, NumPy, SciPy, scikit-learn, Braindecode, pylsl and Pygame. Environment files are in `combine_all/env_setup/` and `combine_all_new/env_setup/`.

```bash
# Install dependencies (see EXECUTION_FLOW.md for venv / uv instructions)
pip install -r combine_all/env_setup/requirements.txt

# Run the current system
cd combine_all_new
python main.py
```

The program can use either a simulated or a physical EEG stream over LSL. Full details are in [EXECUTION_FLOW.md](EXECUTION_FLOW.md).

---

# Technical Walkthrough (v1: `combine_all/`)

## 1. Main Program Flow (`main.py`)

### Startup

```
MainController()
  ├─ Initialize LSL (simulated or physical EEG)
  ├─ Initialize TCP server / client (inter-process communication)
  ├─ Initialize osu_interface (game interface)
  ├─ Initialize model_interface (DL model management)
  └─ Initialize RL_interface (bandit decision engine)
```

### Login → Main Loop

```
before_start()
  ├─ run_account_login()          ← account selection screen
  ├─ init_account()               ← create account folder, load RL bandit / version.json
  ├─ set global paths (model / data / log)
  └─ start()                      ← enter main-menu loop
```

### Game State Machine

```mermaid
stateDiagram-v2
    [*] --> Login
    Login --> MainMenu
    MainMenu --> SongSelect: song_select
    MainMenu --> ModelSelect: model_select
    MainMenu --> TestModel: test_model
    MainMenu --> Settings: settings
    SongSelect --> Playing: run_level()
    Playing --> Intermission: song ends
    Intermission --> ModelSelect: T = full training
    Intermission --> ModelSelect: C = RL calibration
    Intermission --> MainMenu: S = skip
    ModelSelect --> MainMenu
    TestModel --> MainMenu: ESC
    Settings --> MainMenu
```

### Main Menu (`start()`)

```
while True:
  action = osu_interface.run_main_menu()

  ┌─ "song_select"   → run_song_select() → run_level()
  ├─ "model_select"  → run_model_select()
  ├─ "test_model"    → run_test_model()      ← continuously predict EEG and display results (ESC to exit)
  └─ "settings"      → run_settings_menu()
```

### Gameplay (`run_level()`)

```
run_level(map_file)
  ├─ Determine zero_level (simulated human input) or normal_level
  │
  ├─ Start game music
  ├─ Thread: start_read_eeg()        ← background EEG buffering
  ├─ Thread: start_pred_eeg()        ← EEG prediction loop
  ├─ Thread: data_logger_worker()    ← CSV logging (when SAVE_CSV=True)
  ├─ Thread: rl_loop_worker()        ← RL closed loop (when USE_RL_LOOP=True)
  │
  ├─ Game loop (while playing):
  │     ├─ compute game_time_ms (aligned to LSL time)
  │     ├─ calculate_marker()              ← ground truth of the current note
  │     ├─ read the BCI prediction from pred_buffer
  │     ├─ check_hit()                     ← hit judgment
  │     ├─ listen to keyboard (manual control / pause)
  │     ├─ compute accuracy
  │     └─ render the play screen
  │
  └─ Song ends → stop all threads → return (state, map_notes)
```

### Results Screen (`run_intermission()`)

```
run_intermission(map_notes)
  ├─ Show results (correct hits / per-class accuracy / model used)
  │
  ├─ Press T → full training (mode=0, no RL)
  │         → run_model_select()
  │
  ├─ Press C → calibration (mode=1, with RL bandit)
  │         → bandit decides per hit → train → compute_reward(deltaLoss) → bandit.update()
  │         → run_model_select()
  │
  └─ Press S → skip, return to main menu
```

### RL Closed-Loop Thread (`rl_loop_worker()`)

```
while rl_loop_running:
  ├─ bandit.load()
  ├─ train_or_calib(mode=1, RL_LOOP_USE=True)
  │     └─ per-hit bandit decisions inside data_process
  ├─ sync delta_val_loss
  ├─ for each record:
  │     compute_reward(deltaLoss) → bandit.update()
  ├─ bandit.save()
  └─ sleep(3)
```

---

## 2. Data Processing (`data_process_np.py`)

### Data Loading

```
setup_the_data_path(mode)
  ├─ update_csv_file_paths(mode)   ← mode=0: all CSVs / mode=1: most recent song only
  ├─ for each CSV:
  │     _load_data_from_csv_to_pt(csv_path)
  │       ├─ _csv_to_np()          ← CSV → numpy (time, channel)
  │       ├─ _cut_trail()          ← cut trials by marker (trial, channel, time)
  │       └─ _save_as_pt()         ← save as .pt
  └─ update_pt_file_paths(mode)
```

### Dataset Construction

```
load_data_and_prepare_dataset(RL_open, RL_interface)
  ├─ load data_x, data_y, probs from .pt files
  │
  ├─ if RL_open == False:
  │     prepare_datasets_v2()      ← standard training path
  │       ├─ stratified train / valid split
  │       └─ sliding_window + demean + bandpass → TensorDataset
  │
  └─ if RL_open == True:
        prepare_datasets_RL_v1()   ← RL path
          ├─ stratified train / valid split
          ├─ validation set bypasses RL (plain valid_stride sliding window)
          └─ for each training hit:
                ├─ extract_per_hit_context()    ← entropy, margin, alpha power
                ├─ normalizer.update_and_normalize()
                ├─ bandit.select_action()       ← NeuralUCB decision
                ├─ updateScheduler.record()     ← record quality score
                │
                ├─ DISCARD     → skip
                ├─ INCLUDE     → train_stride sliding window
                ├─ HIGH_WEIGHT → stride // 2 (more overlap, more samples)
                └─ LOW_WEIGHT  → stride * 2 (fewer samples)
```

How a bandit action turns into a training weight:

```mermaid
flowchart LR
    T["EEG trial<br/>(channels x 1500 samples)"] --> C["Context vector"]
    C --> B{"NeuralUCB action"}
    B -->|DISCARD| D["Dropped"]
    B -->|LOW_WEIGHT| L["stride x 2<br/>fewer windows"]
    B -->|INCLUDE| I["stride<br/>normal windows"]
    B -->|HIGH_WEIGHT| H["stride / 2<br/>more windows"]
    L --> W["500-sample windows<br/>-> training set"]
    I --> W
    H --> W
```

### Sliding Window (`_sliding_window`)

```
For each trial (channel, 1500 samples):
  ├─ slide with step = stride, producing multiple 500-sample segments
  ├─ for each segment:
  │     ├─ each_channel_demean()   ← remove per-channel mean
  │     └─ bandpass()              ← bandpass filter (1-40 Hz)
  └─ return window_list
```

---

## 3. Deep-Learning Model (`model_interface.py` + `EEG_Train.py` + `EEG_Predict.py`)

### Architecture

```
EEGNet_our_ver (custom EEGNet)
  ├─ 1. Multi-kernel temporal conv (kernels: 32, 64, 128, 200, 256, 512)
  ├─ 2. Multi-kernel spatial conv (kernels: n_chans, n_chans//2+1, 3)
  ├─ 3. AvgPool + Dropout
  ├─ 4. Separable conv + AvgPool + Dropout
  └─ 5. Linear classifier → 4 classes
```

### Training (`EEGTrainingPipeline`)

```
run_training(dataset, dataset_val, save_path)
  ├─ initialize BraindecodeTrainer
  │     ├─ model = EEGNet_our_ver(**kwargs)
  │     ├─ criterion = CrossEntropyLoss
  │     └─ optimizer = Adam (lr=1e-5)
  │
  ├─ if ft (fine-tune):
  │     ├─ load_checkpoint() to load the existing model
  │     └─ freeze all layers except the classifier
  │
  ├─ for epoch in range(num_epochs):
  │     ├─ train loop → loss.backward() → optimizer.step()
  │     ├─ _evaluate(val_loader) → val_loss, val_acc
  │     ├─ save checkpoint
  │     ├─ early stopping: stop if val_loss does not improve for `patience` epochs
  │     └─ send training progress over TCP
  │
  └─ return (val_acc, val_loss)   ← taken from the epoch with best val_loss
```

### Real-Time Prediction (`EEGPredictor`)

```
predict_loop() [background thread]:
  while not stopped:
    ├─ take the latest 500 samples from global_value.eeg_buffer
    ├─ preprocessing: demean → bandpass
    ├─ model.eval() → forward(x_batch)
    ├─ prediction = argmax(outputs)
    ├─ probability = softmax(outputs)
    ├─ store into global_value.pred_buffer / prob_buffer
    └─ sleep(PREDICTION_INTERVAL = 0.01 s)
```

### `model_interface` Management

```
model_interface
  ├─ train_pipeline   ← full training (epochs=1, freeze=False)
  ├─ ft_pipeline      ← calibration (epochs=10, freeze=True, ft=True)
  ├─ rl_ft_pipeline   ← for the RL closed loop (epochs=3, freeze=True, ft=True)
  │
  ├─ train_or_calib(mode, RL_open, RL_interface)
  │     ├─ data processing: data_process → dataset
  │     ├─ training: pipeline.run_training() → (val_acc, val_loss)
  │     ├─ compute delta_acc, deltaValLoss
  │     ├─ save model + update version.json
  │     └─ return session_records
  │
  └─ version naming: Trained_Model_vXXX / Calibed_Model_vXXX / RL_Loop_Model_vXXX
```

---

## 4. Game Interface (`osu/`)

### Files

```
osu/
  ├─ osu_parser.py      ← .osu beatmap parser
  ├─ osu_interface.py   ← game logic (hit judgment, marker computation, song management)
  ├─ game_view.py       ← Pygame rendering (all UI screens)
  ├─ settings.json      ← user settings
  ├─ songs/             ← .osz song packages (auto-extracted)
  └─ sound_effect/      ← sound effects (hit.mp3)
```

### `osu_parser.py`

```
parse_osu_map(filepath)
  ├─ parse the .osu file format
  ├─ extract metadata: Title, AudioFilename, difficulty, etc.
  └─ extract notes[]:
        ├─ lane: math.floor(x * key_count / 512)   ← lane 0-3
        ├─ time: appearance time (ms)
        ├─ type: 'tap' or 'hold'
        ├─ end: hold end time
        └─ hit: False (initial value)
```

### `osu_interface.py`: Core Logic

```
calculate_marker(map_notes, current_note_index, game_time_ms)
  ├─ scan the note list for the note currently approaching the judgment line
  ├─ conditions:
  │     ├─ note visible: note.time <= game_time + st_to_ed_time
  │     └─ judgment window: |note.time - game_time| < 150 ms
  └─ return (marker=lane, current_note_index)

check_hit(map_notes, note_index, key, game_time_ms, score, hits)
  ├─ judgment: |note.time - game_time| < 150 ms
  ├─ visual effect: trigger_effect(key)
  ├─ if lane == key and not hit:
  │     ├─ hit = True
  │     ├─ score += 100, hits += 1
  │     └─ play hit sound
  └─ return (map_notes, score, hits)
```

### `game_view.py`: UI Screens

```
GameView (Pygame)
  ├─ draw_main_menu()         ← main menu (start / settings / select model / test model / quit)
  ├─ draw_account_select()    ← account selection
  ├─ draw_song_select()       ← song selection (sorted by difficulty, audio preview)
  ├─ draw_play_screen()       ← play screen (4 lanes, falling notes, score)
  ├─ draw_pause_menu()        ← pause menu (resume / quit / skip)
  ├─ draw_intermission()      ← results screen (hit rate / per-class accuracy)
  ├─ draw_model_select()      ← model selection
  ├─ draw_test_model()        ← model test screen (live predictions)
  ├─ draw_settings()          ← settings (volume / speed / offset / resolution)
  ├─ draw_offset_wizard()     ← offset calibration wizard
  └─ draw_loading()           ← loading screen
```

### Class ↔ Key Mapping

| Class | 0 | 1 | 2 | 3 |
|-------|---|---|---|---|
| Key   | Left | Right | Down | Up |

### Settings (`settings.json`)

| Setting | Description | Default |
|---------|-------------|---------|
| volume | Music volume | 0.5 |
| sfx_volume | Hit sound volume | 0.5 |
| speed | Note falling speed | 0.8 |
| offset | Timing offset (ms) | 0 |
| fullscreen | Fullscreen mode | false |
| resolution | Window resolution | 800 |

---

## 5. RL Bandit Architecture (upgraded 2026-04-09)

### Key Changes

1. **Smoothed reward.** The reward moved from ΔAccuracy to ΔLoss (the decrease in cross-entropy loss), a continuous and more informative learning signal.
2. **NeuralUCB.** LinUCB was replaced by NeuralUCB: an MLP reward model, a gradient-norm exploration bonus and experience replay.
3. **Decoupled action space.** The `ONLINE_UPDATE` action was removed. Model updates are now scheduled separately by an `UpdateScheduler` (weighted quality-score policy).

### Relevant Files

- `combine_all/RL/bandit.py`: NeuralUCB bandit + UpdateScheduler
- `combine_all/RL/RL_interface.py`: RL interface
- `combine_all/EEG_DL/EEG/model_interface.py`: DL model interface
- `combine_all/EEG_DL/EEG/EEG_Train.py`: training pipeline
- `combine_all/EEG_DL/EEG/data_process_np.py`: data processing + bandit decisions

### Device Setting

The `BANDIT_DEVICE` variable in `bandit.py` selects CPU or GPU for the bandit MLP.

---

## 6. RL Pretraining (`RL_pretrain.py`)

`RL_pretrain.py` pretrains the bandit policy offline on previously recorded sessions (`RL/RL_pretrain/data/*.pt`). The bandit therefore starts each new user's online calibration with a reasonable policy rather than from scratch. In v2, the same pretraining data also forms the *stable buffer* of the experience replay; see [`combine_all_new/README.md`](combine_all_new/README.md).
