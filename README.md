# main1.py — PPO Training for Kuka Grasping

Trains an Actor-Critic agent using **Proximal Policy Optimization (PPO)** on the Kuka Diverse Object grasping task. The agent observes RGB camera images from the environment and outputs a 5-dimensional continuous action vector.

---

## Dependencies

```bash
pip install torch torchvision tensorboardX matplotlib gym pybullet Pillow
```

---

## How to Run

```bash
python mainn.py
```

Training resumes automatically if a checkpoint file `ppo_pick_place_full_vis.pt` exists in the same directory. Otherwise it starts fresh.

To monitor training in TensorBoard:

```bash
tensorboard --logdir=runs
```

---

## Source Files

| File | Role |
|---|---|
| `mainn.py` | Main training loop |
| `custom_env.py` | `CustomKukaEnv` — wraps `KukaDiverseObjectEnv` with a shaped reward |
| `model.py` | `ActorCritic` — CNN shared backbone, separate actor and critic heads |
| `train_kuka_gpu.py` | `collect_trajectories()` — rolls out the policy for `tmax` steps |
| `utils.py` | `get_screen()` captures env frame; `calc_returns()` computes GAE |

---

## Environment

- **Simulator**: PyBullet via `pybullet_envs`
- **Robot**: KUKA 7-DOF arm with parallel-jaw gripper
- **Observation**: RGB image (resized to 40 × 40, 3 channels)
- **Action space**: 5D continuous `[dx, dy, dz, rotation, gripper]`
- **Max steps per episode**: 10

### Reward shaping (`custom_env.py`)

| Event | Reward |
|---|---|
| Object lifted above 0.2 m | +1.0 |
| Gripper contact with object | +0.15 |
| Per-step penalty | -0.01 |

---

## Network Architecture (`model.py`)

```
Input (3 × 40 × 40)
  → Conv2d(3→16, k=5, s=2) + BN + ReLU
  → Conv2d(16→32, k=5, s=2) + BN + ReLU
  → Conv2d(32→32, k=5, s=2) + BN + ReLU
  → Flatten
  → Shared FC [128, 64]
       ├─ Actor  FC [64] → Tanh → 5 actions
       └─ Critic FC [64] → 1 value
```

Weight initialisation: Xavier uniform.

---

## Training Hyperparameters

| Parameter | Value |
|---|---|
| Optimiser | Adam, lr = 2e-4 |
| Seasons (total) | 1,000,000 |
| Steps per season (`tmax`) | 400 |
| Batch size | 40 |
| PPO epochs per season | 5 |
| Initial epsilon (clip) | 0.2 |
| Initial beta (entropy) | 0.01 |
| Epsilon decay | × 0.999 per season |
| Beta decay | × 0.998 per season |
| GAE discount γ | 0.99 |
| GAE λ (τ) | 0.95 |
| Gradient clip norm | 10.0 |

---

## Checkpoints

| File | Written when |
|---|---|
| `ppo_pick_place_full_vis.pt` | Every season (latest) |
| `Best_season_model.pt` | New best season reward achieved |

Checkpoint keys: `policy_state_dict`, `optimizer_state_dict`, `mean_rewards`, `save_scores`, `seasons`, `betas`, `epsilons`.

---

## Plots Generated After Training

- Beta and Epsilon decay curves
- Reward per season and rolling mean reward
- Policy entropy over time
- Value function loss over time
- Action distribution histogram (actions 1–3)

---

## Results

- Grasping accuracy: up to **79%**
- Training hardware: NVIDIA GeForce GTX 1650 Ti (4 GB)
- Approximate training time: ~45 hours

![PPO Algorithm](PPO.png)

![Training Results](result.png)

![Trajectory Collection](trajectory_collection.png)
