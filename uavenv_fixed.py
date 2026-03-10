import gymnasium as gym
from gymnasium import spaces
import numpy as np

class UAVEnv(gym.Env):
    """Fixed UAV Environment with better reward shaping and debugging"""
    
    def __init__(self, config=None):
        super().__init__()
        cfg = config or {}
        
        # Environment parameters
        self.grid_size = np.array(cfg.get("grid_size", [100, 100, 40]), dtype=np.float32)
        self.max_steps = int(cfg.get("max_steps", 300))
        self.dt = float(cfg.get("dt", 1.0))
        
        # Reward weights (simplified and balanced)
        self.goal_reward = float(cfg.get("goal_reward", 500.0))
        self.step_penalty = float(cfg.get("step_penalty", -0.5))
        self.collision_penalty = float(cfg.get("collision_penalty", -50.0))  # Reduced from -100.0
        self.progress_reward_scale = float(cfg.get("progress_reward_scale", 10.0))  # Increased from 5.0
        self.coverage_reward = float(cfg.get("coverage_reward", 2.0))  # Reduced from 10.0
        
        # Environment settings
        self.sensing_range = float(cfg.get("sensing_range", 12.0))
        self.move_distance = float(cfg.get("move_distance", 2.0))  # Larger steps for faster exploration
        
        # Observation space: [x, y, z, dx_goal, dy_goal, dz_goal, dist_goal, nearest_obstacle_dist]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, -self.grid_size[0], -self.grid_size[1], -self.grid_size[2], 0, 0], dtype=np.float32),
            high=np.array([*self.grid_size, *self.grid_size, np.linalg.norm(self.grid_size), 100.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Action space: 7 actions (hover, ±x, ±y, ±z)
        self.action_space = spaces.Discrete(7)
        
        # Initialize random number generator
        seed = cfg.get("seed", None)
        self._np_rng = np.random.default_rng(None if seed is None else int(seed))
        
        # Scene
        self.scene = self._normalize_scene(cfg.get("scene", None))
        
        # State variables
        self.pos = None
        self.goal_pos = None
        self.step_count = 0
        self.collisions = 0
        self.covered_users = set()
        self.prev_dist_to_goal = None
        
        self.reset(seed=seed)
    
    def _normalize_scene(self, raw):
        """Normalize scene data"""
        if raw is None or not isinstance(raw, dict):
            return self._random_scene()
        
        # Users
        users = [(float(u[0]), float(u[1])) for u in raw.get("users", [])]
        
        # Obstacles (x, y, radius)
        obstacles = []
        for o in raw.get("obstacles", []):
            ox, oy, r = float(o[0]), float(o[1]), float(o[2])
            obstacles.append((ox, oy, r))
        
        # Start and goal positions
        start = np.array(raw.get("start", [10, 10, 20]), dtype=np.float32)
        goal = np.array(raw.get("goal", [self.grid_size[0]-10, self.grid_size[1]-10, 20]), dtype=np.float32)
        
        return {
            "users": users,
            "obstacles": obstacles,
            "start": start,
            "goal": goal
        }
    
    def _random_scene(self):
        """Generate a simple random scene"""
        n_users = 15
        n_obstacles = 8
        
        users = []
        for _ in range(n_users):
            x = float(self._np_rng.uniform(15, self.grid_size[0]-15))
            y = float(self._np_rng.uniform(15, self.grid_size[1]-15))
            users.append((x, y))
        
        obstacles = []
        for _ in range(n_obstacles):
            x = float(self._np_rng.uniform(20, self.grid_size[0]-20))
            y = float(self._np_rng.uniform(20, self.grid_size[1]-20))
            r = float(self._np_rng.uniform(5, 10))
            obstacles.append((x, y, r))
        
        start = np.array([10.0, 10.0, 20.0], dtype=np.float32)
        goal = np.array([self.grid_size[0]-10, self.grid_size[1]-10, 20.0], dtype=np.float32)
        
        return {"users": users, "obstacles": obstacles, "start": start, "goal": goal}
    
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        
        if self.scene is None or "start" not in self.scene:
            self.scene = self._random_scene()
        
        self.pos = self.scene["start"].copy()
        self.goal_pos = self.scene["goal"].copy()
        self.step_count = 0
        self.collisions = 0
        self.covered_users = set()
        self.prev_dist_to_goal = float(np.linalg.norm(self.goal_pos - self.pos))
        
        return self._get_obs(), self._get_info()
    
    def step(self, action):
        self.step_count += 1
        action = int(action)
        
        # Execute action with larger step size
        old_pos = self.pos.copy()
        move = np.zeros(3, dtype=np.float32)
        
        if action == 1:  # +x
            move[0] = self.move_distance
        elif action == 2:  # -x
            move[0] = -self.move_distance
        elif action == 3:  # +y
            move[1] = self.move_distance
        elif action == 4:  # -y
            move[1] = -self.move_distance
        elif action == 5:  # +z
            move[2] = self.move_distance
        elif action == 6:  # -z
            move[2] = -self.move_distance
        # action 0 is hover (no movement)
        
        # Update position with boundary constraints
        self.pos = np.clip(self.pos + move, [0, 0, 0], self.grid_size - 1)
        
        # Check for collision
        collided = self._check_collision()
        if collided:
            self.pos = old_pos  # Revert movement
            self.collisions += 1
        
        # Calculate reward components
        reward = self.step_penalty  # Small penalty per step to encourage efficiency
        
        # Progress reward (encourage moving towards goal)
        dist_to_goal = float(np.linalg.norm(self.goal_pos - self.pos))
        progress = self.prev_dist_to_goal - dist_to_goal
        reward += self.progress_reward_scale * progress
        self.prev_dist_to_goal = dist_to_goal
        
        # Add periodic distance penalty to encourage goal completion
        if self.step_count % 50 == 0:  # Periodic distance penalty
            reward -= dist_to_goal * 0.1
        
        # Coverage reward
        newly_covered = self._update_coverage()
        if newly_covered > 0:
            reward += self.coverage_reward * newly_covered
        
        # Collision penalty
        if collided:
            reward += self.collision_penalty
        
        # Goal reached
        reached_goal = dist_to_goal < 5.0
        if reached_goal:
            reward += self.goal_reward
        
        # Termination conditions
        terminated = reached_goal
        truncated = (self.step_count >= self.max_steps)  # Fixed: No longer terminates on collision
        
        return self._get_obs(), float(reward), terminated, truncated, self._get_info()
    
    def _check_collision(self):
        """Check if current position collides with any obstacle"""
        for ox, oy, r in self.scene["obstacles"]:
            dist = np.hypot(self.pos[0] - ox, self.pos[1] - oy)
            if dist < r:
                return True
        return False
    
    def _update_coverage(self):
        """Update covered users and return number of newly covered users"""
        newly_covered = 0
        for i, (ux, uy) in enumerate(self.scene["users"]):
            if i not in self.covered_users:
                dist = np.hypot(self.pos[0] - ux, self.pos[1] - uy)
                if dist <= self.sensing_range:
                    self.covered_users.add(i)
                    newly_covered += 1
        return newly_covered
    
    def _get_nearest_obstacle_dist(self):
        """Get distance to nearest obstacle"""
        if not self.scene["obstacles"]:
            return 100.0
        
        min_dist = float('inf')
        for ox, oy, r in self.scene["obstacles"]:
            dist = np.hypot(self.pos[0] - ox, self.pos[1] - oy) - r
            min_dist = min(min_dist, dist)
        
        return max(0.0, min(100.0, min_dist))
    
    def _get_obs(self):
        """Get current observation"""
        dx = self.goal_pos[0] - self.pos[0]
        dy = self.goal_pos[1] - self.pos[1]
        dz = self.goal_pos[2] - self.pos[2]
        dist_goal = float(np.linalg.norm(self.goal_pos - self.pos))
        nearest_obs_dist = self._get_nearest_obstacle_dist()
        
        obs = np.array([
            self.pos[0], self.pos[1], self.pos[2],
            dx, dy, dz,
            dist_goal,
            nearest_obs_dist
        ], dtype=np.float32)
        
        return obs
    
    def _get_info(self):
        """Get episode info"""
        total_users = len(self.scene["users"])
        coverage_ratio = len(self.covered_users) / max(1, total_users)
        
        return {
            "step_count": self.step_count,
            "position": self.pos.copy(),
            "collisions": self.collisions,
            "coverage_ratio": float(coverage_ratio),
            "covered_users": len(self.covered_users),
            "total_users": total_users,
            "dist_to_goal": float(np.linalg.norm(self.goal_pos - self.pos))
        }
    
    def render(self):
        pass