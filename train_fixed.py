# train_fixed.py
import os
import time
import json
import numpy as np
import tensorflow as tf
from uavenv_fixed import UAVEnv
from dqn_agent_fixed import DQNAgent
from replay_buffer import ReplayBuffer

# Configuration - with critical quick fixes applied
CONFIG = {
    "env": {
        "grid_size": [100, 100, 40],
        "max_steps": 300,
        "goal_reward": 500.0,
        "step_penalty": -0.5,
        "collision_penalty": -50.0,  # Reduced from -100.0
        "progress_reward_scale": 10.0,  # Increased from 5.0
        "coverage_reward": 2.0,  # Reduced from 10.0
        "sensing_range": 12.0,
        "move_distance": 2.0,
        "seed": 42
    },
    "train": {
        "episodes": 500,
        "buffer_capacity": 100_000,
        "batch_size": 64,
        "gamma": 0.99,
        "lr": 1e-4,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_episodes": 400,  # Increased from 300
        "warmup_steps": 1000,
        "target_update_freq": 500,
        "train_freq": 4,
        "checkpoint_freq": 25,
        "checkpoint_dir": "checkpoints_fixed",
        "scene_path": "scene_fixed.json"
    }
}

def get_epsilon(episode, start, end, decay_episodes):
    """Linear epsilon decay"""
    if episode >= decay_episodes:
        return end
    return start - (start - end) * (episode / decay_episodes)

def generate_scene():
    """Generate a fixed scene for consistent training"""
    np.random.seed(42)
    
    grid_size = CONFIG["env"]["grid_size"]
    n_users = 20
    n_obstacles = 10
    
    users = []
    for _ in range(n_users):
        x = float(np.random.uniform(20, grid_size[0]-20))
        y = float(np.random.uniform(20, grid_size[1]-20))
        users.append([x, y])
    
    obstacles = []
    for _ in range(n_obstacles):
        x = float(np.random.uniform(25, grid_size[0]-25))
        y = float(np.random.uniform(25, grid_size[1]-25))
        r = float(np.random.uniform(5, 8))
        obstacles.append([x, y, r])
    
    scene = {
        "users": users,
        "obstacles": obstacles,
        "start": [10.0, 10.0, 20.0],
        "goal": [grid_size[0]-10, grid_size[1]-10, 20.0]
    }
    
    return scene

def load_or_create_scene(path):
    """Load scene from file or create new one"""
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    else:
        scene = generate_scene()
        with open(path, 'w') as f:
            json.dump(scene, f, indent=2)
        print(f"✅ Created new scene: {path}")
        return scene

def train():
    """Main training loop"""
    # Setup
    os.makedirs(CONFIG["train"]["checkpoint_dir"], exist_ok=True)
    
    # Load/create scene
    scene = load_or_create_scene(CONFIG["train"]["scene_path"])
    
    # Create environment
    cfg = CONFIG["env"].copy()
    cfg["scene"] = scene
    env = UAVEnv(cfg)
    
    # Create agent
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n
    agent = DQNAgent(
        state_shape=state_shape,
        n_actions=n_actions,
        gamma=CONFIG["train"]["gamma"],
        lr=CONFIG["train"]["lr"]
    )
    
    # Replay buffer
    buffer = ReplayBuffer(CONFIG["train"]["buffer_capacity"])
    
    # Metrics
    episode_rewards = []
    episode_steps = []
    episode_coverage = []
    losses = []
    
    print("\n" + "="*60)
    print("🚁 UAV Navigation Training - Fixed Version")
    print("="*60)
    print(f"Environment: {CONFIG['env']['grid_size']}")
    print(f"Users: {len(scene['users'])}, Obstacles: {len(scene['obstacles'])}")
    print(f"Episodes: {CONFIG['train']['episodes']}")
    print(f"Sensing range: {CONFIG['env']['sensing_range']}")
    print("="*60 + "\n")
    
    start_time = time.time()
    global_step = 0
    
    for episode in range(1, CONFIG["train"]["episodes"] + 1):
        state, _ = env.reset()
        ep_reward = 0.0
        ep_loss = []
        
        # Get epsilon for this episode
        epsilon = get_epsilon(
            episode,
            CONFIG["train"]["epsilon_start"],
            CONFIG["train"]["epsilon_end"],
            CONFIG["train"]["epsilon_decay_episodes"]
        )
        
        for step in range(CONFIG["env"]["max_steps"]):
            # Select action
            action = agent.select_action(state, epsilon)
            
            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            buffer.push(state, action, reward, next_state, float(done))
            
            ep_reward += reward
            global_step += 1
            
            # Train
            if (global_step % CONFIG["train"]["train_freq"] == 0 and
                len(buffer) >= CONFIG["train"]["warmup_steps"] and
                len(buffer) >= CONFIG["train"]["batch_size"]):
                
                batch = buffer.sample(CONFIG["train"]["batch_size"])
                loss = agent.train_on_batch(*batch)
                if not np.isnan(loss):
                    ep_loss.append(loss)
            
            # Update target network
            if global_step % CONFIG["train"]["target_update_freq"] == 0:
                agent.update_target()
            
            if done:
                break
            
            state = next_state
        
        # Record metrics
        episode_rewards.append(ep_reward)
        episode_steps.append(info['step_count'])
        episode_coverage.append(info['coverage_ratio'])
        avg_loss = np.mean(ep_loss) if ep_loss else 0.0
        losses.append(avg_loss)
        
        # Print progress
        if episode % 10 == 0 or episode == 1:
            elapsed = time.time() - start_time
            avg_time_per_ep = elapsed / episode
            eta_minutes = (CONFIG["train"]["episodes"] - episode) * avg_time_per_ep / 60
            
            recent_rewards = episode_rewards[-10:]
            recent_coverage = episode_coverage[-10:]
            
            print(f"Ep {episode:4d}/{CONFIG['train']['episodes']} | "
                  f"R={ep_reward:7.1f} (avg={np.mean(recent_rewards):7.1f}) | "
                  f"Steps={info['step_count']:3d} | "
                  f"Cov={info['coverage_ratio']:.2f} (avg={np.mean(recent_coverage):.2f}) | "
                  f"Coll={info['collisions']} | "
                  f"Loss={avg_loss:.3f} | "
                  f"ε={epsilon:.3f} | "
                  f"ETA={eta_minutes:.1f}m")
            
            # Debug Q-values
            q_stats = agent.get_q_value_stats()
            if q_stats and episode % 50 == 0:
                print(f"  Q-stats: mean={q_stats['mean']:.2f}, "
                      f"std={q_stats['std']:.2f}, "
                      f"min={q_stats['min']:.2f}, "
                      f"max={q_stats['max']:.2f}")
        
        # Save checkpoint
        if episode % CONFIG["train"]["checkpoint_freq"] == 0:
            ckpt_path = os.path.join(
                CONFIG["train"]["checkpoint_dir"],
                f"ep_{episode}"
            )
            agent.save(ckpt_path)
            
            # Save metadata
            meta = {
                "episode": episode,
                "global_step": global_step,
                "epsilon": epsilon,
                "avg_reward": float(np.mean(episode_rewards[-25:])),
                "avg_coverage": float(np.mean(episode_coverage[-25:]))
            }
            with open(ckpt_path + "_meta.json", 'w') as f:
                json.dump(meta, f, indent=2)
            
            print(f"✅ Checkpoint saved: {ckpt_path}.weights.h5")
    
    # Final save
    final_path = os.path.join(CONFIG["train"]["checkpoint_dir"], "final")
    agent.save(final_path)
    print(f"\n✅ Training complete! Final model saved: {final_path}.weights.h5")
    
    # Save training logs
    logs = {
        "rewards": episode_rewards,
        "steps": episode_steps,
        "coverage": episode_coverage,
        "losses": losses
    }
    log_path = os.path.join(CONFIG["train"]["checkpoint_dir"], "training_logs.json")
    with open(log_path, 'w') as f:
        json.dump(logs, f)
    print(f"✅ Training logs saved: {log_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("📊 Training Summary")
    print("="*60)
    print(f"Total episodes: {CONFIG['train']['episodes']}")
    print(f"Average reward (last 50): {np.mean(episode_rewards[-50:]):.2f}")
    print(f"Average coverage (last 50): {np.mean(episode_coverage[-50:]):.2f}")
    print(f"Average steps (last 50): {np.mean(episode_steps[-50:]):.1f}")
    print(f"Training time: {(time.time() - start_time) / 60:.1f} minutes")
    print("="*60)

if __name__ == "__main__":
    # Configure TensorFlow
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf.get_logger().setLevel("ERROR")
    
    # Run training
    train()