# Robust Foraging Challenge — Vision-Guided RL Navigation Agent

An autonomous navigation agent that combines **real-time object detection (YOLOv8)** with **deep reinforcement learning (PPO)** to locate and navigate toward targets in a 3D Unity environment under diverse visual conditions.

<div align="center">

![Agent Demo](./foraging.gif)

*⬆️ The PPO agent navigating toward the target using real-time YOLO detections as observations*

</div>

---

## Overview

This project tackles the **Robust Foraging Challenge** — training an agent to autonomously find and reach a target in a simulated environment. The pipeline is split into two stages:

1. **Perception (YOLOv8):** A fine-tuned object detector identifies the target's position and size from the agent's first-person camera feed.
2. **Control (PPO):** A reinforcement learning policy uses YOLO's detections as compact state features to decide movement actions in real time.

```
┌─────────────┐      ┌───────────────┐     ┌──────────────┐     ┌─────────────┐
│ Unity Camera│────▶│  YOLOv8 (ONNX)│────▶│  4D State    │────▶│  PPO Agent  │
│   Frame     │      │  Detection    │     │  Extraction  │     │  (Action)   │
└─────────────┘      └───────────────┘     └──────────────┘     └─────────────┘
       ▲                                                              │
       │                    Unity ML-Agents Environment               │
       └──────────────────────────────────────────────────────────────┘
```

---

## Architecture

### Stage 1: Perception — YOLOv8s Fine-Tuning

| Detail | Value |
|---|---|
| Base Model | YOLOv8s (pretrained on COCO) |
| Training Data | 3,800+ images with augmentations |
| Augmentations | Rain, fog, snow, sandstorm, blur, noise, grayscale overlays |
| Image Size | 160×96 |
| Epochs | 22 (early stopping, patience=5) |
| Best mAP50 | **0.843** |
| Best mAP50-95 | **0.579** |
| Export Format | **ONNX** (for fast CPU inference during RL training) |
| GPU Used | Tesla P100 (Kaggle) |

The model was trained with **10 frozen backbone layers** for transfer learning efficiency on a small custom dataset. Data augmentation with weather overlays ensures robustness under varied visual conditions.

### Stage 2: Control — PPO Reinforcement Learning

| Detail | Value |
|---|---|
| Algorithm | PPO (Proximal Policy Optimization) |
| Library | Stable Baselines3 |
| Environment | Custom `gymnasium.Env` wrapping Unity ML-Agents |
| Total Timesteps | **800,000+** |
| Policy | MlpPolicy |
| Observation Space | 4D continuous: `[is_detected, norm_x, box_area, velocity_x]` |
| Action Space | 3D continuous: `[unused, forward_speed, steering]` |
| Checkpointing | Every 5,000 steps with automatic crash recovery |

#### Observation Space Design

The YOLO detections are distilled into a compact 4-dimensional state vector:

| Dimension | Meaning | Range |
|---|---|---|
| `is_detected` | Whether YOLO detects the target | `{0, 1}` |
| `norm_x / search_hint` | Normalized x-position of target (or search direction hint if not detected) | `[0, 1]` |
| `box_area` | Normalized bounding box area (proxy for proximity) | `[0, 1]` |
| `velocity_x` | Change in x-position between frames (angular velocity) | `[-1, 1]` |

#### Reward Function

The reward is carefully shaped to guide learning:

```
If episode ends:
    Success (target reached)  →  +30.0
    Failure (timeout)         →  -4.0

Per step:
    Base penalty              →  -2.5  (encourages efficiency)
    Not detected penalty      →  -0.5  (encourages keeping target in view)
    Progress bonus            →  Δ(box_area) × 6.0  (rewards approaching)
    Centering bonus           →  (0.5 - |x - 0.5|)⁴ × 15.0  (rewards alignment)
```

---

## Project Structure

```
mouse_rl_train/
├── README.md                          # This file
├── yoloforaging.ipynb                 # YOLOv8 training notebook (Kaggle)
├── rl_train_memory_box.ipynb          # PPO training with YOLO perception
├── best_on_equal_background.onnx      # Trained YOLO model (ONNX export)
├── foraging.mp4                       # Demo video of the trained agent
├── ppo_checkpoints/                   # PPO model checkpoints (every 5K steps)
├── ppo_yolo_tensorboard/              # TensorBoard training logs
└── logfiles/                          # Training log files
```

---

## How It Works

1. **Unity launches** the 3D foraging environment with a randomly placed target
2. The agent's **camera feed** (grayscale) is sent to the YOLO model each step
3. YOLO detects the target → bounding box is extracted → **4D state vector** is computed
4. The **PPO policy** receives the state and outputs continuous movement actions
5. The agent moves, and the cycle repeats until the target is reached or the episode times out
6. If the Unity environment crashes, the training loop **automatically relaunches** and resumes from the latest checkpoint

---

## Tech Stack

- **Python 3.12** — Core language
- **Ultralytics YOLOv8** — Object detection
- **ONNX Runtime** — Fast model inference
- **Stable Baselines3** — PPO implementation
- **Gymnasium** — RL environment interface
- **Unity ML-Agents** — 3D simulation bridge
- **OpenCV** — Image preprocessing
- **PyTorch** — Deep learning backend
- **TensorBoard** — Training visualization

---

## Results

The trained agent consistently navigates to the target in **35–43 steps** per episode, with YOLO maintaining detection across weather-augmented conditions. Key training dynamics:

- **Early episodes:** Agent wanders, low box area, negative rewards (~-2.5/step)
- **Mid training:** Agent learns to approach (increasing box area per episode)
- **Converged:** Agent efficiently locates, centers, and approaches the target, triggering the Unity success signal (+30 reward)

---

## Usage

### 1. Train YOLO (on Kaggle)
Open `yoloforaging.ipynb` on Kaggle with GPU enabled and run all cells.

### 2. Train the RL Agent (locally)
```bash
# Ensure Unity build is available at the path specified in the notebook
# Then run:
jupyter notebook rl_train_memory_box.ipynb
```

### 3. Monitor Training
```bash
tensorboard --logdir=./ppo_yolo_tensorboard/
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **ONNX export for YOLO** | Eliminates PyTorch overhead during RL training; enables CPU inference without GPU contention |
| **4D observation space** (not raw pixels) | Massively reduces state dimensionality, making PPO training feasible in ~800K steps instead of millions |
| **Bounding box area as proximity proxy** | A target that appears larger is closer — avoids needing depth sensors |
| **Velocity (Δx) in state** | Gives the policy temporal information for smoother steering without stacking frames |
| **Automatic crash recovery** | Unity environments are unstable during long training; the loop auto-relaunches and resumes from checkpoints |
| **Weather augmentation for YOLO** | Ensures detection robustness under the challenge's varying visual conditions |

---
