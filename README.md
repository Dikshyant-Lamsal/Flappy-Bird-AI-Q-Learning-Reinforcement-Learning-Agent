# Flappy Bird AI: Q-Learning Reinforcement Learning Agent

A reinforcement learning mini project (Semester 6, Machine Learning) where an AI agent teaches itself to play Flappy Bird using **tabular Q-learning**. The agent starts with no knowledge, learns purely from rewards over thousands of games, and then plays on its own in a Pygame window.

> **Analogy:** Think of the agent as a toddler learning to ride a bike. It tries things at random, gets a "good job" (reward) or a "ouch" (penalty), and slowly builds a cheat-sheet (the Q-table) of what to do in each situation.

---

## How It Works

```
Game state -> Agent picks action (flap / do nothing) -> Game gives reward -> Agent updates Q-table -> repeat
```

| Concept | Implementation |
| --- | --- |
| Algorithm | Q-learning (Temporal Difference learning) |
| Actions | `0` = do nothing, `1` = flap |
| Exploration | Epsilon-greedy, epsilon decays from 1.0 to 0.05 (decay 0.9995 per episode) |
| Learning rate (alpha) | 0.15 |
| Discount factor (gamma) | 0.95 |
| Training length | 10,000 episodes |
| Memory | Q-table saved as `models/q_table.pkl` |

**Update rule:** `Q(s,a) = Q(s,a) + alpha * (reward + gamma * max Q(s',a') - Q(s,a))`

### State (5 discretised features)
1. Bird height (16 buckets)
2. Vertical distance from the bird to the pipe gap
3. Horizontal distance to the next pipe
4. Bird vertical velocity
5. Frames since the last pipe was passed

### Reward Design
| Event | Reward |
| --- | --- |
| Staying alive each frame | +0.05 |
| Being close to the gap centre (within 50 px) | up to +2.0 (closer is better) |
| Being far from the gap | -0.02 |
| Large vertical speed | small penalty |
| Passing a pipe | +25 (+5 bonus if near gap centre) |
| New high score | +10 |
| Crashing (pipe, floor or ceiling) | -20 |

---

## Project Structure

```
ml_sem6_mini_project/
├── game/
│   ├── bird.py        # Bird physics
│   ├── pipe.py        # Pipe generation and collision
│   └── env.py         # Game environment (state, reward, step)
├── rl/
│   └── agent.py       # Q-learning agent
├── assets/            # Background, bird image, sound
├── models/
│   └── q_table.pkl    # Trained Q-table
├── train.py           # Train the agent
├── play.py            # Watch the trained agent play
└── requirements.txt
```

---

## Getting Started

**Requirements:** Python 3.9+

```bash
# 1. Clone the repository
git clone <repo-url>
cd ml_sem6_mini_project

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Train the agent
```bash
python train.py
```
Progress prints every 100 episodes (score, total reward, epsilon). The trained Q-table is saved to `models/q_table.pkl`.

### Watch the AI play
```bash
python play.py
```
Press `ESC` to quit. Run all commands from the project root folder so the `assets/` and `models/` paths resolve.

---

## Tech Stack
Python, NumPy, Pygame

---

## Contributors

| Name | Contribution |
| --- | --- |
| **Dikshyant Lamsal** | Model making: Q-learning agent, state design, reward shaping and training |
| _Teammate name_ | _Game environment / UI (edit this row)_ |
| _Teammate name_ | _Your role (edit this row)_ |

---

## Possible Improvements
- Replace the Q-table with a Deep Q-Network (DQN) for larger state spaces
- Add multiple pipes in the state for better long-term planning
- Plot learning curves (score vs. episode)
