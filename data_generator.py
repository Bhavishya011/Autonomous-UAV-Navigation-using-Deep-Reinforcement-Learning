import numpy as np
import json
import os

def generate_obstacles(n_obs, area_size, seed=None):
    """Generate circular obstacles with random positions and radii."""
    rng = np.random.default_rng(seed)
    min_r, max_r = 5.0, 15.0  # Larger, more challenging obstacles
    obstacles = []
    for _ in range(n_obs):
        x, y = rng.uniform(0, area_size[0]), rng.uniform(0, area_size[1])
        r = float(rng.uniform(min_r, max_r))
        obstacles.append((x, y, r))
    return obstacles

def generate_users(n_users, area_size, obstacles, seed=None):
    """Generate ground users with random positions, ensuring they are not inside obstacles."""
    rng = np.random.default_rng(seed)
    users = []
    max_attempts = 1000  # Prevent infinite loop
    
    for _ in range(n_users):
        attempts = 0
        while attempts < max_attempts:
            user_pos = rng.uniform(0, area_size[0], size=2)
            # Check if user is inside any obstacle
            inside_obstacle = False
            for ox, oy, r in obstacles:
                distance = np.hypot(user_pos[0] - ox, user_pos[1] - oy)
                if distance < r:  # User is inside this obstacle
                    inside_obstacle = True
                    break
            
            if not inside_obstacle:
                users.append(user_pos.tolist())
                break
                
            attempts += 1
            
        # If max attempts reached, place user anyway (better than infinite loop)
        if attempts == max_attempts:
            print(f"Warning: Could not find safe spot for user {_+1}. Placing anyway.")
            users.append(user_pos.tolist())
            
    return users

def generate_haps(n_haps, area_size, altitude=20.0, seed=None):
    """Generate HAPs (High Altitude Platforms) at a fixed altitude."""
    rng = np.random.default_rng(seed)
    haps = []
    for _ in range(n_haps):
        x, y = rng.uniform(0, area_size[0]), rng.uniform(0, area_size[1])
        haps.append((x, y, altitude))  # Fixed altitude for simplicity
    return haps

def generate_leo_satellites(n_sats, area_size, altitude=500.0, seed=None):
    """Generate LEO satellites at a very high altitude."""
    rng = np.random.default_rng(seed)
    sats = []
    for _ in range(n_sats):
        x, y = rng.uniform(0, area_size[0]), rng.uniform(0, area_size[1])
        sats.append((x, y, altitude))  # Fixed altitude for simplicity
    return sats

def validate_scene(scene):
    """Validate that no users are placed inside obstacles."""
    if not scene or "users" not in scene or "obstacles" not in scene:
        return True  # Skip validation if scene is missing
    
    for user in scene["users"]:
        for obs in scene["obstacles"]:
            # Calculate Euclidean distance from user to obstacle center
            distance = np.hypot(user[0] - obs[0], user[1] - obs[1])
            if distance < obs[2]:  # User is inside this obstacle
                print(f"❌ User at ({user[0]:.2f}, {user[1]:.2f}) is inside obstacle at ({obs[0]:.2f}, {obs[1]:.2f}) with radius {obs[2]:.2f}")
                return False
    return True

def generate_scene(cfg):
    """Generate a comprehensive scene with users safely outside obstacles."""
    area = cfg["area_size"]
    n_users, n_obs, n_haps, n_sats, seed = (
        cfg["n_users"], cfg["n_obstacles"], cfg["n_haps"], cfg["n_sats"], cfg["seed"]
    )
    
    # First, generate obstacles
    obstacles = generate_obstacles(n_obs, area, seed)
    # Then, generate users, ensuring they are safe from obstacles
    users = generate_users(n_users, area, obstacles, seed)
    
    haps = generate_haps(n_haps, area, altitude=cfg.get("hap_altitude", 20.0), seed=seed)
    leo_sats = generate_leo_satellites(n_sats, area, altitude=cfg.get("leo_altitude", 500.0), seed=seed)
    
    scene = {
        "area": area,
        "users": users,
        "obstacles": obstacles,
        "haps": haps,
        "leo_sats": leo_sats,
        "scene_seed": seed
    }
    
    # Validate the scene
    if not validate_scene(scene):
        print("⚠️ Generated scene contains users inside obstacles. Regenerating...")
        return generate_scene(cfg)
    
    return scene

def save_scene(scene, filename):
    """Save the generated scene to a JSON file."""
    with open(filename, "w") as f:
        json.dump(scene, f, indent=2)
    print(f"✅ Scene saved: {filename}")

def load_scene(filename):
    """Load a scene from a JSON file."""
    with open(filename, "r") as f:
        data = json.load(f)
    return data