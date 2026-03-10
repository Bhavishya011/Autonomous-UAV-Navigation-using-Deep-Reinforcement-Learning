import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import tensorflow as tf
from uavenv_fixed import UAVEnv
from dqn_agent_fixed import DQNAgent
from train_fixed import CONFIG

def visualize_path(checkpoint_path, save_path="uav_path_visualization.png"):
    """Visualize the UAV's path"""
    print("\n" + "="*60)
    print("🎨 Visualizing UAV Path")
    print("="*60)
    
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
    print(f"✅ Loaded checkpoint: {checkpoint_path}.weights.h5")
    
    # Run episode and record path
    state, _ = env.reset()
    path = [env.pos[:2].copy()]  # Store XY coordinates
    actions_taken = []
    
    for step in range(CONFIG["env"]["max_steps"]):
        action = agent.select_action(state, epsilon=0.0)
        actions_taken.append(action)
        
        next_state, reward, terminated, truncated, info = env.step(action)
        path.append(env.pos[:2].copy())
        
        state = next_state
        
        if terminated or truncated:
            break
    
    path = np.array(path)
    
    print(f"\n📊 Episode Statistics:")
    print(f"Steps taken: {len(path)-1}")
    print(f"Coverage: {info['coverage_ratio']:.2%} ({info['covered_users']}/{info['total_users']} users)")
    print(f"Collisions: {info['collisions']}")
    print(f"Final distance to goal: {info['dist_to_goal']:.2f}")
    
    # Action distribution
    action_names = ['Hover', '+X', '-X', '+Y', '-Y', '+Z', '-Z']
    action_counts = [actions_taken.count(i) for i in range(7)]
    print(f"\n🎮 Action Distribution:")
    for i, (name, count) in enumerate(zip(action_names, action_counts)):
        if count > 0:
            print(f"  {name}: {count} ({count/len(actions_taken)*100:.1f}%)")
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot obstacles
    for ox, oy, r in env.scene['obstacles']:
        circle = Circle((ox, oy), r, color='red', alpha=0.3, label='Obstacle' if ox == env.scene['obstacles'][0][0] else '')
        ax.add_patch(circle)
    
    # Plot users
    if env.scene['users']:
        user_x, user_y = zip(*env.scene['users'])
        ax.scatter(user_x, user_y, c='orange', s=50, marker='o', 
                  edgecolors='darkorange', linewidths=2, label='Users', zorder=3)
    
    # Plot path
    ax.plot(path[:, 0], path[:, 1], 'b-', linewidth=2, alpha=0.6, label='UAV Path', zorder=4)
    
    # Plot start and goal
    start = env.scene['start']
    goal = env.scene['goal']
    ax.scatter(start[0], start[1], c='green', s=300, marker='*', 
              edgecolors='darkgreen', linewidths=2, label='Start', zorder=5)
    ax.scatter(goal[0], goal[1], c='purple', s=300, marker='X', 
              edgecolors='indigo', linewidths=2, label='Goal', zorder=5)
    
    # Mark final position
    ax.scatter(path[-1, 0], path[-1, 1], c='blue', s=200, marker='o', 
              edgecolors='darkblue', linewidths=2, label='End', zorder=5)
    
    # Add sensing range circles at key points
    n_circles = min(10, len(path))
    indices = np.linspace(0, len(path)-1, n_circles, dtype=int)
    for idx in indices:
        circle = Circle(path[idx], CONFIG["env"]["sensing_range"], 
                       color='blue', alpha=0.05, linestyle='--', fill=False, zorder=2)
        ax.add_patch(circle)
    
    # Formatting
    ax.set_xlim(-5, env.grid_size[0] + 5)
    ax.set_ylim(-5, env.grid_size[1] + 5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X Coordinate', fontsize=12)
    ax.set_ylabel('Y Coordinate', fontsize=12)
    ax.set_title(f'UAV Navigation Path\n'
                f'Coverage: {info["coverage_ratio"]:.1%} | Steps: {len(path)-1} | '
                f'Distance to Goal: {info["dist_to_goal"]:.1f}',
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    
    # Save figure
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Visualization saved: {save_path}")
    plt.show()
    
    print("="*60 + "\n")

def plot_training_curves(log_path="checkpoints_fixed/training_logs.json", 
                        save_path="training_curves.png"):
    """Plot training curves"""
    if not os.path.exists(log_path):
        print(f"❌ Training logs not found: {log_path}")
        return
    
    with open(log_path, 'r') as f:
        logs = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
    
    # Smooth with moving average
    window = 20
    
    def smooth(data, window):
        if len(data) < window:
            return data
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    # Plot rewards
    ax = axes[0, 0]
    ax.plot(logs['rewards'], alpha=0.3, color='blue', label='Raw')
    smoothed = smooth(logs['rewards'], window)
    ax.plot(range(window-1, len(logs['rewards'])), smoothed, 
           color='blue', linewidth=2, label=f'Smoothed ({window} ep)')
    ax.set_title('Episode Reward')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot coverage
    ax = axes[0, 1]
    ax.plot(logs['coverage'], alpha=0.3, color='green', label='Raw')
    smoothed = smooth(logs['coverage'], window)
    ax.plot(range(window-1, len(logs['coverage'])), smoothed, 
           color='green', linewidth=2, label=f'Smoothed ({window} ep)')
    ax.set_title('Coverage Ratio')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Coverage')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot steps
    ax = axes[1, 0]
    ax.plot(logs['steps'], alpha=0.3, color='orange', label='Raw')
    smoothed = smooth(logs['steps'], window)
    ax.plot(range(window-1, len(logs['steps'])), smoothed, 
           color='orange', linewidth=2, label=f'Smoothed ({window} ep)')
    ax.set_title('Episode Length')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Steps')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot loss
    ax = axes[1, 1]
    losses = [l for l in logs['losses'] if l > 0]  # Filter out zeros
    ax.plot(losses, alpha=0.3, color='red', label='Raw')
    smoothed = smooth(losses, window)
    ax.plot(range(window-1, len(losses)), smoothed, 
           color='red', linewidth=2, label=f'Smoothed ({window} ep)')
    ax.set_title('Training Loss')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Training curves saved: {save_path}")
    plt.show()

if __name__ == "__main__":
    # Configure TensorFlow
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf.get_logger().setLevel("ERROR")
    
    # Check if checkpoints exist
    checkpoint_dir = CONFIG["train"]["checkpoint_dir"]
    if not os.path.exists(checkpoint_dir):
        print(f"❌ Checkpoint directory not found: {checkpoint_dir}")
        print("💡 Please run training first: python train_fixed.py")
    else:
        # Find latest checkpoint
        from evaluate_fixed import find_latest_checkpoint
        try:
            checkpoint_path = find_latest_checkpoint(checkpoint_dir)
            
            # Visualize path
            visualize_path(checkpoint_path)
            
            # Plot training curves
            plot_training_curves()
            
        except FileNotFoundError as e:
            print(f"❌ Error: {e}")