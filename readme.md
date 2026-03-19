# UAV Autonomous Navigation using Deep Reinforcement Learning

An autonomous UAV navigation system using Deep Q-Networks (DQN) to navigate through 3D obstacle-dense environments while maximizing user coverage and reaching goal destinations.


## 🎯 Key Features

- **🚁 3D UAV Navigation**: Autonomous flight control in complex environments with obstacles
- **🧠 Deep Reinforcement Learning**: DQN, Double DQN, and Dueling DQN implementations
- **📊 Multi-Objective Optimization**: Balances goal achievement, user coverage, and collision avoidance
- **🎮 Custom Gymnasium Environment**: Fully configurable RL environment for UAV simulation
- **📈 Comprehensive Evaluation**: Performance analysis across diverse test scenarios
- **🔬 Ablation Studies**: Systematic hyperparameter optimization and analysis

## 📊 Performance Highlights

| Metric | Before Fix | After Fix | Improvement |
|--------|-----------|----------|-------------|
| **Goal Success Rate** | 0% | **100%** | ✅ +100% |
| **Coverage Ratio** | 35% | **60%** | ✅ +71% |
| **Collision Rate** | 100% | **0%** | ✅ -100% |
| **Average Reward** | 179.5 | **1567.8** | ✅ +774% |

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
TensorFlow 2.x
Gymnasium
NumPy
Matplotlib
Pandas
```

### Installation

```bash
# Clone the repository
git clone https://github.com/Bhavishya011/Autonomous-UAV-Navigation-using-Deep-Reinforcement-Learning.git

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Train from scratch
python train_fixed.py

# Continue training from checkpoint
python continue_train.py
```

### Evaluation

```bash
# Evaluate trained model
python evaluate_fixed.py

# Visualize results
python visualize_fixed.py
```

### Phase 5: Comprehensive Testing

```bash
# Run complete Phase 5 evaluation
python run_phase5.py

# Or run individual components:
python test_environments.py          # Create test scenarios
python comprehensive_evaluation.py   # Multi-scenario evaluation
python ablation_study.py            # Hyperparameter analysis
python dynamic_environment_test.py  # Dynamic user testing
python phase5_visualization.py      # Generate all plots
```

## 📁 Project Structure

```
uav-rl-navigation/
│
├── train_fixed.py              # Main training script
├── continue_train.py           # Resume training from checkpoint
├── evaluate_fixed.py           # Model evaluation
├── visualize_fixed.py          # Visualization tools
│
├── uavenv_fixed.py            # Custom Gymnasium environment
├── dqn_agent_fixed.py         # DQN agent implementation
├── dqn_variants.py            # Double DQN & Dueling DQN
├── replay_buffer.py           # Experience replay buffer
├── data_generator.py          # Scene generation utilities
└── README.md                 # This file
```

## 🎮 Environment Details

### State Space (8 dimensions)
- Current position (x, y, z)
- Distance to goal (dx, dy, dz)
- Euclidean distance to goal
- Distance to nearest obstacle

### Action Space (7 discrete actions)
- Hover (no movement)
- Move ±X direction
- Move ±Y direction  
- Move ±Z direction

### Reward Structure
```python
reward = {
    'goal_reached': +500.0,          # Reaching destination
    'progress': +10.0 * distance,    # Moving toward goal
    'coverage': +2.0 * users,        # Covering new users
    'step_penalty': -0.5,            # Efficiency incentive
    'collision': -50.0               # Collision avoidance
}
```

## 📈 Training Results

### Learning Curves

**Training Configuration:**
- Episodes: 500
- Training time: ~26 minutes (on Tesla T4)
- Epsilon decay: 1.0 → 0.05 over 400 episodes
- Replay buffer: 100,000 transitions
- Batch size: 64

### Performance Over Time

| Episode Range | Avg Reward | Avg Coverage | Success Rate |
|--------------|-----------|--------------|--------------|
| 1-100 | 45.2 | 18% | 5% |
| 100-200 | 312.5 | 32% | 35% |
| 200-300 | 856.3 | 45% | 68% |
| 300-400 | 1342.7 | 52% | 92% |
| 400-500 | 1562.7 | 60% | 100% ✅ |

## 🔬 Phase 5: Comprehensive Evaluation

### Test Scenarios

1. **Easy**: Sparse obstacles, moderate users
2. **Dense Obstacles**: 20 obstacles, challenging navigation
3. **Many Users**: 40 users, high coverage challenge
4. **Clustered Users**: 3 user clusters, strategic planning
5. **Narrow Passage**: Precision navigation required

### Agent Comparison

| Agent | Success Rate | Coverage | Path Efficiency |
|-------|-------------|----------|----------------|
| Baseline DQN | 100% | 60% | 0.68 |
| Double DQN | 100% | 62% | 0.71 |
| Dueling DQN | 100% | 58% | 0.66 |

### Ablation Study Results

**Coverage Reward Weight:**
- Optimal: 2.0 (balance between coverage and goal)
- Too high (10.0): Agent ignores goal
- Too low (0.5): Poor coverage performance

**Goal Reward Magnitude:**
- Optimal: 500.0
- Higher values (1000.0): Faster convergence but unstable
- Lower values (100.0): Slower learning

**Movement Distance:**
- Optimal: 2.0 units
- Larger (5.0): Fast but imprecise
- Smaller (1.0): Precise but slow

## 🐛 Key Problem Solved

### The Local Optimum Bug

**Problem:** Agent learned to cover 7 users then deliberately collide with obstacles to end episodes quickly, achieving consistent 179.5 reward but 0% goal success.

**Root Causes:**
1. Collision terminated episodes → agent exploited this
2. Coverage reward (10 per user) dominated goal reward
3. Epsilon decayed too quickly (stopped exploring)
4. Agent never experienced the 500 goal reward

**Solution:**
```python
# Before: Collision terminated episode
truncated = (step_count >= max_steps) or collided  ❌

# After: Only max steps terminate
truncated = (step_count >= max_steps)  ✅

# Rebalanced rewards
coverage_reward: 10.0 → 2.0
progress_reward_scale: 5.0 → 10.0
collision_penalty: -100.0 → -50.0
```

**Results:** 0% → 100% success rate! 🎉

## 📊 Visualizations

### Path Visualization
Shows UAV trajectory with:
- Start (green star) and goal (purple X)
- Obstacles (red circles)
- Users (orange dots)
- Flight path (blue line)
- Sensing range indicators

### Training Curves
- Episode rewards (smoothed)
- Coverage ratio progression
- Episode length over time
- Training loss

### Comparison Charts
- Agent performance radar charts
- Scenario difficulty rankings
- Ablation study plots
- Energy usage comparison

## 🔧 Configuration

Edit `CONFIG` in `train_fixed.py`:

```python
CONFIG = {
    "env": {
        "grid_size": [100, 100, 40],      # Environment size
        "max_steps": 300,                  # Episode length
        "sensing_range": 12.0,             # User detection range
        "move_distance": 2.0,              # Step size
    },
    "train": {
        "episodes": 500,                   # Training episodes
        "gamma": 0.99,                     # Discount factor
        "lr": 1e-4,                        # Learning rate
        "epsilon_start": 1.0,              # Initial exploration
        "epsilon_end": 0.05,               # Final exploration
        "epsilon_decay_episodes": 400,     # Decay period
        "batch_size": 64,                  # Training batch
        "buffer_capacity": 100_000,        # Replay buffer
    }
}
```



## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- OpenAI Gymnasium for the RL framework
- TensorFlow team for the deep learning framework
- Research papers on DQN variants that inspired this implementation


## 🎓 Research Paper Implementation

This project implements concepts from:
- **DQN**: Mnih et al. "Playing Atari with Deep Reinforcement Learning" (2013)
- **Double DQN**: van Hasselt et al. "Deep Reinforcement Learning with Double Q-learning" (2015)
- **Dueling DQN**: Wang et al. "Dueling Network Architectures for Deep Reinforcement Learning" (2016)

⭐ **Star this repository if you found it helpful!** ⭐
