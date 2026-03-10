# continue_train.py
import os
import time
import json
import numpy as np
import tensorflow as tf
from uavenv_fixed import UAVEnv
from dqn_agent_fixed import DQNAgent
from replay_buffer import ReplayBuffer
from train_fixed import CONFIG, get_epsilon

def find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint and return its path and metadata"""
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    # Find checkpoint files (without meta)
    checkpoint_files = [
        f for f in os.listdir(checkpoint_dir) 
        if f.endswith('.weights.h5') and not f.endswith('_meta.json')
    ]
    
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    
    # Extract episode numbers
    def extract_episode(filename):
        try:
            # Remove '.weights.h5' and get the episode number
            base_name = filename.replace('.weights.h5', '')
            if base_name.startswith('ep_'):
                return int(base_name.split('_')[1])
            return 0
        except:
            return 0
    
    latest = max(checkpoint_files, key=extract_episode)
    episode = extract_episode(latest)
    checkpoint_path = os.path.join(checkpoint_dir, latest.replace('.weights.h5', ''))
    
    # Load metadata if available
    meta_path = checkpoint_path + "_meta.json"
    metadata = {}
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
    
    return checkpoint_path, episode, metadata

def load_training_logs(checkpoint_dir):
    """Load existing training logs if they exist"""
    log_path = os.path.join(checkpoint_dir, "training_logs.json")
    if not os.path.exists(log_path):
        return {
            "rewards": [],
            "steps": [],
            "coverage": [],
            "losses": []
        }
    
    with open(log_path, 'r') as f:
        return json.load(f)

def train_from_checkpoint():
    """Continue training from the latest checkpoint"""
    checkpoint_dir = CONFIG["train"]["checkpoint_dir"]
    
    # 1. Find the latest checkpoint
    try:
        checkpoint_path, last_episode, metadata = find_latest_checkpoint(checkpoint_dir)
        print(f"\n🔍 Found checkpoint: {checkpoint_path}")
        print(f"   Resuming from episode {last_episode}")
        print(f"   Previous metrics: avg_reward={metadata.get('avg_reward', 'N/A')}, "
              f"avg_coverage={metadata.get('avg_coverage', 'N/A')}")
    except Exception as e:
        print(f"❌ Error finding checkpoint: {e}")
        print("Falling back to starting new training...")
        last_episode = 0
        metadata = {}
        checkpoint_path = None
    
    # 2. Setup environment
    os.makedirs(checkpoint_dir, exist_ok=True)
    scene = load_or_create_scene(CONFIG["train"]["scene_path"])
    cfg = CONFIG["env"].copy()
    cfg["scene"] = scene
    env = UAVEnv(cfg)
    
    # 3. Setup agent
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n
    agent = DQNAgent(
        state_shape=state_shape,
        n_actions=n_actions,
        gamma=CONFIG["train"]["gamma"],
        lr=CONFIG["train"]["lr"]
    )
    
    # 4. Load agent weights if checkpoint exists
    if checkpoint_path:
        try:
            agent.load(checkpoint_path)
            print(f"✅ Loaded model weights from: {checkpoint_path}")
        except Exception as e:
            print(f"⚠️ Error loading model: {e}")
            print("Starting with fresh model instead...")
    
    # 5. Initialize or load training logs
    logs = load_training_logs(checkpoint_dir)
    episode_rewards = logs["rewards"]
    episode_steps = logs["steps"]
    episode_coverage = logs["coverage"]
    losses = logs["losses"]
    
    # 6. Initialize replay buffer
    buffer = ReplayBuffer(CONFIG["train"]["buffer_capacity"])
    
    # 7. If we're resuming, load the buffer if it was saved
    # (Note: In a real implementation, you'd want to save the replay buffer)
    # For simplicity, we'll re-initialize it
    
    print("\n" + "="*60)
    print("🔄 UAV Navigation Training - Continuation")
    print("="*60)
    print(f"Environment: {CONFIG['env']['grid_size']}")
    print(f"Users: {len(scene['users'])}, Obstacles: {len(scene['obstacles'])}")
    print(f"Resuming from episode: {last_episode}")
    print(f"Total episodes to run: {CONFIG['train']['episodes']}")
    print(f"Sensing range: {CONFIG['env']['sensing_range']}")
    print("="*60 + "\n")
    
    start_time = time.time()
    global_step = 0
    total_episodes = CONFIG["train"]["episodes"]
    
    # 8. Determine where to continue from
    start_episode = last_episode + 1
    if start_episode > total_episodes:
        print(f"⚠️ Training already completed (max episode: {total_episodes})")
        print(f"   Last episode: {last_episode}")
        return
    
    # 9. Main training loop (starting from next episode)
    for episode in range(start_episode, total_episodes + 1):
        state, _ = env.reset()
        ep_reward = 0.0
        ep_loss = []
        
        # Get epsilon for this episode (continuing decay)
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
        if episode % 10 == 0 or episode == start_episode:
            elapsed = time.time() - start_time
            avg_time_per_ep = elapsed / (episode - start_episode + 1)
            eta_minutes = (total_episodes - episode) * avg_time_per_ep / 60
            recent_rewards = episode_rewards[-10:]
            recent_coverage = episode_coverage[-10:]
            print(f"Ep {episode:4d}/{total_episodes} | "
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
                checkpoint_dir,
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
    final_path = os.path.join(checkpoint_dir, "final")
    agent.save(final_path)
    print(f"\n✅ Training complete! Final model saved: {final_path}.weights.h5")
    
    # Save updated training logs
    logs = {
        "rewards": episode_rewards,
        "steps": episode_steps,
        "coverage": episode_coverage,
        "losses": losses
    }
    log_path = os.path.join(checkpoint_dir, "training_logs.json")
    with open(log_path, 'w') as f:
        json.dump(logs, f)
    print(f"✅ Updated training logs saved: {log_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("📊 Training Summary")
    print("="*60)
    print(f"Total episodes: {total_episodes}")
    print(f"Training from: {start_episode} to {total_episodes}")
    print(f"Average reward (last 50): {np.mean(episode_rewards[-50:]):.2f}")
    print(f"Average coverage (last 50): {np.mean(episode_coverage[-50:]):.2f}")
    print(f"Average steps (last 50): {np.mean(episode_steps[-50:]):.1f}")
    print(f"Training time: {(time.time() - start_time) / 60:.1f} minutes")
    print("="*60)

def load_or_create_scene(path):
    """Load scene from file or create new one"""
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    else:
        print(f"⚠️ Scene file not found: {path}")
        print("Creating new scene with seed 42")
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
        with open(path, 'w') as f:
            json.dump(scene, f, indent=2)
        print(f"✅ Created new scene: {path}")
        return scene

if __name__ == "__main__":
    # Configure TensorFlow
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf.get_logger().setLevel("ERROR")
    
    print("🚀 Starting training continuation...")
    train_from_checkpoint()