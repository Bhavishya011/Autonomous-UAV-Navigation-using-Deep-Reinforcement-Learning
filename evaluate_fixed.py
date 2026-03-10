import os
import json
import numpy as np
import tensorflow as tf
from uavenv_fixed import UAVEnv
from dqn_agent_fixed import DQNAgent

# Import config from training
from train_fixed import CONFIG

def find_latest_checkpoint(checkpoint_dir):
    """Find the latest checkpoint"""
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.weights.h5')]
    if not files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    
    # Extract episode numbers
    def get_episode(filename):
        try:
            if filename.startswith('ep_'):
                return int(filename.split('_')[1].split('.')[0])
            return 0
        except:
            return 0
    
    latest = max(files, key=get_episode)
    return os.path.join(checkpoint_dir, latest.replace('.weights.h5', ''))

def evaluate(checkpoint_path, n_episodes=20):
    """Evaluate trained agent"""
    print("\n" + "="*60)
    print("🔍 Evaluating UAV Agent")
    print("="*60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Episodes: {n_episodes}")
    print("="*60 + "\n")
    
    # Load scene
    if os.path.exists(CONFIG["train"]["scene_path"]):
        with open(CONFIG["train"]["scene_path"], 'r') as f:
            scene = json.load(f)
    else:
        print("⚠️ Scene file not found, using random scene")
        scene = None
    
    # Create environment
    cfg = CONFIG["env"].copy()
    if scene:
        cfg["scene"] = scene
    env = UAVEnv(cfg)
    
    # Create and load agent
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n
    agent = DQNAgent(
        state_shape=state_shape,
        n_actions=n_actions,
        gamma=CONFIG["train"]["gamma"],
        lr=CONFIG["train"]["lr"]
    )
    agent.load(checkpoint_path)
    print(f"✅ Loaded checkpoint: {checkpoint_path}.weights.h5\n")
    
    # Evaluation metrics
    rewards = []
    steps_list = []
    coverages = []
    collisions = []
    success = []
    
    for ep in range(n_episodes):
        state, _ = env.reset()
        ep_reward = 0.0
        
        for step in range(CONFIG["env"]["max_steps"]):
            # Greedy action selection
            action = agent.select_action(state, epsilon=0.0)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            ep_reward += reward
            state = next_state
            
            if terminated or truncated:
                break
        
        # Record metrics
        rewards.append(ep_reward)
        steps_list.append(info['step_count'])
        coverages.append(info['coverage_ratio'])
        collisions.append(info['collisions'])
        
        # Check success (reached goal)
        dist_to_goal = info.get('dist_to_goal', float('inf'))
        is_success = dist_to_goal < 5.0
        success.append(is_success)
        
        print(f"[Eval] Ep {ep+1:2d}/{n_episodes} | "
              f"R={ep_reward:7.1f} | "
              f"Steps={info['step_count']:3d} | "
              f"Cov={info['coverage_ratio']:.2f} | "
              f"Users={info['covered_users']}/{info['total_users']} | "
              f"Coll={info['collisions']} | "
              f"Goal={'✓' if is_success else '✗'}")
    
    # Print summary
    print("\n" + "="*60)
    print("📊 Evaluation Summary")
    print("="*60)
    print(f"Episodes: {n_episodes}")
    print(f"Reward:        {np.mean(rewards):7.2f} ± {np.std(rewards):6.2f}")
    print(f"Steps:         {np.mean(steps_list):7.1f} ± {np.std(steps_list):6.1f}")
    print(f"Coverage:      {np.mean(coverages):7.2%} ± {np.std(coverages):6.2%}")
    print(f"Collisions:    {np.mean(collisions):7.2f}")
    print(f"Success Rate:  {np.mean(success):7.2%} ({sum(success)}/{n_episodes})")
    print("="*60 + "\n")
    
    return {
        "rewards": rewards,
        "steps": steps_list,
        "coverages": coverages,
        "collisions": collisions,
        "success_rate": float(np.mean(success))
    }

if __name__ == "__main__":
    # Configure TensorFlow
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf.get_logger().setLevel("ERROR")
    
    try:
        # Find latest checkpoint
        checkpoint_dir = CONFIG["train"]["checkpoint_dir"]
        checkpoint_path = find_latest_checkpoint(checkpoint_dir)
        
        # Evaluate
        results = evaluate(checkpoint_path, n_episodes=20)
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("\n💡 Please run training first: python train_fixed.py")