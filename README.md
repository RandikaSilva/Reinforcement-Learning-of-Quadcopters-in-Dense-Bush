# Reinforcement Learning of Quadcopters in Dense Bush

Training a Crazyflie-class quadcopter to navigate cluttered, GPS-denied native
forest (NZ "dense bush") using deep reinforcement learning. The drone learns to
fly from start to goal through densely packed trees, avoid collisions, return
home when stuck, and even perch on tree trunks — using only onboard LiDAR and
state, with no map of the environment.

## Overview

The project is built on **NVIDIA Isaac Lab / Isaac Sim** for massively parallel
GPU simulation (256–512 drones training in parallel)

Most navigation tasks use a **two-level hierarchical control architecture**:

| Level                         | Role                  | How it works                                                                  |
| ----------------------------- | --------------------- | ----------------------------------------------------------------------------- |
| **High-level** (trained)      | Decides _where_ to go | LiDAR (1347 rays = 3 vertical × 449 horizontal) + drone state → goal modifier |
| **Low-level** (deterministic) | Decides _how_ to fly  | Goal → proportional velocity commands (vx, vy, vz, yaw_rate)                  |

Flight is governed by a **phase state machine**, e.g.
`TAKEOFF → STABILIZE → NAVIGATE → HOVER → LAND`.

## Task Progression

The repository is organized as a curriculum of increasingly difficult tasks,
each in its own folder:

- **`waypoint/`** — Single-waypoint navigation (SAC & PPO). The foundation task:
  takeoff, fly to one target, hover, land.
- **`multi_waypoint/`** — Navigate 3–5 random zigzag waypoints to learn cornering
  (SAC & PPO).
- **`freespace/`** — Free-space-detection navigation through a sparse forest
  (40 trees), used as a comparison baseline against rule-based methods.
- **`obstacle/`** & **`obstacle_avoidance/`** — Hierarchical obstacle avoidance in
  dense forest, iterated across many versions (v1 → v10). v10 reaches a ~99%
  success baseline on a dense 35-obstacle forest.
- **`obstacle_avoidance_return/`** — Adds a **return-to-start** behavior: the drone
  flies across an arena blocked by a wall of trees and learns to give up and fly
  home when it can't make progress, rather than crash or time out.
- **`tree_trunk_perching/`** — **Perching**: the drone autonomously selects a tree
  trunk and lands on it, holding a tight perch zone for a sustained duration.
- **`unseen_envs/`** — Held-out evaluation environments (grid forest, random
  scatter, S-corridor, giant pillars, labyrinth walls, fern-gully under-canopy)
  to test **generalization** of trained policies to layouts never seen in training.

## Each script is self-contained

Every file bundles the environment definition, configuration, and the
`train` / `play` / `eval` modes. They are designed to be run from an Isaac Lab
install:

```bash
# From the IsaacLab directory, with the Isaac Lab env activated:

# Train
python path/to/script.py --mode train --num_envs 256 --total_timesteps 10000000 --headless

# Play a trained policy (visualize)
python path/to/script.py --mode play --checkpoint /path/to/checkpoint.zip

# Evaluate success rate over N episodes
python path/to/script.py --mode eval --checkpoint /path/to/checkpoint.zip --num_episodes 50
```

Common flags: `--num_envs`, `--total_timesteps`, `--seed`, `--checkpoint`,
`--num_episodes`, `--headless`.

## Tech Stack

- **Simulation:** NVIDIA Isaac Lab / Isaac Sim (`DirectRLEnv`)
- **RL algorithms:** SAC (Stable-Baselines3), PPO (RSL-RL)
- **Drone:** Crazyflie with kinematic velocity control
- **Sensing:** Simulated 3-channel horizontal LiDAR (GPS-denied)
- **Frameworks:** PyTorch, Gymnasium, NumPy

## Motivation

The target application is conservation UAV work in New Zealand native bush
(e.g. DOC operations), where flight happens **under canopy** in GPS-denied
clutter dominated by thin vertical trunks and tree ferns (ponga / mamaku). The
unseen environments are designed to reflect these ecologically realistic
under-canopy conditions.
