# Pong AI Documentation — Double Deep Q-Network (DQN)

This project trains a reinforcement learning agent from scratch in **pure JavaScript (Node.js)**—with **zero external ML dependencies**—to play Pong in the browser using the exact same physics engine as the live game.

---

## 1. Architecture Overview

A common pitfall when training game agents in a separate language/runtime (e.g., Python) is **physics drift** between the training simulator and the browser game. To eliminate this completely, the physics engine and neural network inference code are isomorphic ES modules shared by both Node.js and the browser:

```mermaid
flowchart LR
    P["public/physics.js (Shared Physics)"] --> ENV["ai/env.js (Headless RL Env)"]
    P --> GAME["public/game.js (Browser Loop)"]
    AG["public/ai-agent.js (MLP + Observation)"] --> DQN["ai/dqn.js (Double DQN + Adam)"]
    AG --> GAME
    ENV --> TRAIN["ai/train.js (Curriculum Trainer)"]
    DQN --> TRAIN
    TRAIN --> MODEL["public/ai-model.json (Saved Weights)"]
    TRAIN --> METRICS["ai/training-metrics.json (Logs)"]
    MODEL --> GAME
    MODEL --> EVAL["ai/evaluate.js (Benchmark)"]
    P --> EVAL
    AG --> EVAL
```

### File Map

| File | Role |
| --- | --- |
| `public/physics.js` | Deterministic Pong rules, constants (`900×540`, paddle/ball speeds, bounce angles), heuristic AI, and `stepPhysics()` simulation step. |
| `public/ai-agent.js` | Observation builder (`buildObservation`), `QNetwork` MLP forward pass & JSON serialization, and `selectGreedyAction()`. |
| `public/ai-model.json` | Trained neural network weights and evaluation metadata loaded by the browser via `fetch('/ai-model.json')`. |
| `public/game.js` | Browser canvas renderer, audio/particles, keyboard/mouse input, 30 Hz DQN inference, and live Q-value telemetry UI. |
| `ai/dqn.js` | Seeded PRNG (`createSeededRng`), circular `ReplayBuffer`, and `DQNAgent` (Double DQN target, Huber loss, gradient clipping, Adam, Polyak soft updates). |
| `ai/env.js` | `PongEnv` headless single-point RL environment wrapping `stepPhysics()` with `frameSkip = 2`. |
| `ai/train.js` | Curriculum training loop, periodic evaluation, best-checkpoint selection, and artifact writer. |
| `ai/evaluate.js` | Standalone benchmark running full 7-point matches against `easy`, `normal`, and `hard` heuristic opponents. |
| `ai/training-metrics.json` | Recorded training reward/loss history and evaluation checkpoints. |

---

## 2. Reinforcement Learning Formulation (MDP)

### Observation Space (7 Normalized Features)

At each decision step, `buildObservation(state, side)` extracts a 7-dimensional vector normalized roughly to `[-1, 1]` / `[0, 1]`:

| Index | Feature | Formula (Right Paddle) | Meaning |
| --- | --- | --- | --- |
| `0` | `ballX` | `ball.x / 900` | Horizontal ball position (`0` = opponent wall, `1` = agent wall). |
| `1` | `ballY` | `ball.y / 540` | Vertical ball position (`0` = top, `1` = bottom). |
| `2` | `ballVx` | `ball.vx / 780` | Normalized horizontal velocity (`+` approaching agent, `-` moving away). |
| `3` | `ballVy` | `ball.vy / 780` | Normalized vertical velocity. |
| `4` | `myCenterY` | `(myPaddle.y + 48) / 540` | Agent paddle center height. |
| `5` | `oppCenterY` | `(oppPaddle.y + 48) / 540` | Opponent paddle center height. |
| `6` | `relativeY` | `ballY - myCenterY` | Signed vertical offset between ball and agent paddle. |

**Side Symmetry:** When `side === 'left'`, `ballX` becomes `1 - ball.x / 900` and `ballVx` is negated. This horizontal mirroring lets the **exact same trained network** control either paddle (including AI vs. AI mirror matches).

### Action Space & Decision Cadence

The agent chooses one of **3 discrete actions** every **2 physics frames** (`frameSkip = 2` at `dt = 1/60s`, i.e., **30 Hz**):

| Action Index | Label | Direction (`dir`) | Effect |
| --- | --- | --- | --- |
| `0` | `Subir` | `-1` | Move paddle up at `460 px/s` |
| `1` | `Quieto` | `0` | Hold position |
| `2` | `Bajar` | `+1` | Move paddle down at `460 px/s` |

In the browser (`public/game.js`), inference also runs on a `1 / 30` second timer so the agent behaves identically regardless of whether your monitor runs at 60 Hz, 120 Hz, or 144 Hz.

### Episode Design & Reward Function

In `ai/env.js`, each training episode is **one rally/point** (`winScore = 1`, `maxSteps = 1800`, and `servePauseTimer` skipped during training):

- Ending the episode on a scored point prevents `s -> s'` transitions where the ball teleports back to the center of the court.
- Skipping the `0.45s` serve pause keeps frozen-ball frames out of the replay buffer. (During evaluation and live browser play, the standard `0.45s` serve pause and `WIN_SCORE = 7` are used.)

**Rewards:**

| Event | Reward | Purpose |
| --- | --- | --- |
| Agent hits the ball | `+1.0` | Immediate credit assignment for intercepting shots. |
| Agent scores a point | `+5.0` | Primary objective: beat the opponent. |
| Opponent scores a point | `-5.0` | Penalizes missing the ball. |
| Ball approaching (`ball.vx > 0`) | `-0.015 * |ball.y - myCenterY| / 540` | Small per-step shaping to speed up early tracking. |
| Ball receding (`ball.vx <= 0`) | `-0.004 * |270 - myCenterY| / 540` | Encourages recovering toward center court after returning. |

---

## 3. Neural Network & Double DQN Algorithm

### Network Architecture (`QNetwork`)

- **Topology:** `7 → 64 → 64 → 3` (fully connected MLP, 4,739 trainable parameters)
- **Activations:** ReLU on hidden layers, linear Q-value outputs on the final layer
- **Initialization:** Box-Muller Gaussian with He scaling (`sqrt(2 / inDim)`) on hidden layers and `sqrt(1 / inDim)` on the output layer

### Training Details (`DQNAgent`)

- **Double DQN Target:** To prevent Q-value overestimation, the **online** network selects the greedy next action and the **target** network evaluates it:
  $$y = r + \gamma \, Q_{\text{target}}\!\left(s', \arg\max_{a'} Q_{\text{online}}(s', a')\right) (1 - \text{done})$$
- **Loss:** Huber (Smooth L1) loss with $\delta = 1.0$.
- **Optimizer:** Adam (`lr = 0.0008`, $\beta_1 = 0.9$, $\beta_2 = 0.999$) with global gradient norm clipping (`maxGradNorm = 5.0`).
- **Target Network Sync:** Polyak soft updates every step with $\tau = 0.01$.
- **Replay Buffer:** Circular buffer of `50,000` transitions; mini-batch size `64`, training every `2` steps once `512` transitions are collected.
- **Exploration:** Linear $\epsilon$-greedy decay from `1.0` down to `0.04` over the first `72%` of episodes.

### Curriculum & Best-Checkpoint Selection

Training progresses through three opponent phases (`chooseCurriculumOpponent` in `ai/train.js`):

1. **0% – 25% episodes:** `easy` (35%) and `normal` (65%) heuristic opponents so the agent learns basic ball interception and scoring.
2. **25% – 60% episodes:** `normal` (25%) and `hard` (75%) heuristic opponents to master high-speed returns and tighter angles.
3. **60% – 100% episodes:** `hard` (55%) and **self-play** against a periodically frozen snapshot of the agent (45%).

Every `100` episodes, the current policy is evaluated in full 7-point matches against `easy`, `normal`, and `hard`. Only the **highest-scoring validated checkpoint** is written to `public/ai-model.json`. This protects against late-training policy drift when self-play introduces non-stationarity into the replay buffer.

---

## 4. Training Results & Benchmarks

With the default run (`node ai/train.js`, 900 episodes, `seed = 42`, `313,680` total steps, `167.22s`):

- The best validated checkpoint occurred at **Episode 500** (`100%` vs Easy, `100%` vs Normal, `93%` vs Hard on the 15-match checkpoint suite).
- Final 30-match benchmark (`npm run eval`, seed `2026`):

| Opponent | Match Win Rate | Avg Score (AI – Rival) | Avg AI Hits / Match |
| --- | --- | --- | --- |
| `easy` (`maxSpeed: 290, deadzone: 24`) | **100.0% (30/30)** | `7.0 - 0.5` | `39.0` |
| `normal` (`maxSpeed: 390, deadzone: 14`) | **100.0% (30/30)** | `7.0 - 0.6` | `63.8` |
| `hard` (`maxSpeed: 500, deadzone: 6`) | **86.7% (26/30)** | `5.7 - 1.5` | `179.4` |

> **Note:** Against `hard`, rallies average nearly 180 hits per match because both paddles reliably defend; matches that hit the `30,000`-frame safety cap (`500s` simulated time) are scored by current lead (`rightScore > leftScore`).

---

## 5. Commands & Customization

### Run the Game
```powershell
npm start
```
Open `http://localhost:3000`:
- **1 Jugador (vs IA) → IA Entrenada (DQN):** Play against the trained neural network.
- **IA Entrenada vs IA:** Watch the trained DQN agent (right, amber) play against any classical heuristic rival or an AI mirror (left, cyan).
- **Live Telemetry Panel:** Shows the network topology, benchmark win rate, chosen action (`Subir` / `Quieto` / `Bajar`), and real-time Q-values (`Q(Subir)`, `Q(Quieto)`, `Q(Bajar)`).

### Retrain the Model
```powershell
npm run train
```
Optional CLI flags:
```powershell
node ai/train.js --episodes 600 --seed 123 --eval-every 50
```
- `--episodes <n>`: Total training rally episodes (default `900`).
- `--seed <n>`: Deterministic PRNG seed (default `42`).
- `--eval-every <n>`: Interval in episodes between checkpoint benchmarks (default `100`).

### Evaluate a Saved Model
```powershell
npm run eval
```
Or pass a custom model path:
```powershell
node ai/evaluate.js path/to/model.json
```
