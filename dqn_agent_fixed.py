import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class DQNAgent:
    """Fixed DQN Agent with improved architecture and training stability"""
    
    def __init__(self, state_shape, n_actions, gamma=0.99, lr=1e-4):
        self.state_shape = state_shape if isinstance(state_shape, tuple) else tuple(state_shape)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        
        # Build networks
        self.q_net = self._build_network()
        self.target_net = self._build_network()
        self.target_net.set_weights(self.q_net.get_weights())
        
        # Optimizer
        self.optimizer = keras.optimizers.Adam(learning_rate=lr)
        self.train_step_count = 0
        
        # For debugging
        self.last_q_values = None
    
    def _build_network(self):
        """Build Q-network with proper architecture"""
        inputs = keras.Input(shape=self.state_shape)
        
        # Normalize inputs
        x = layers.LayerNormalization()(inputs)
        
        # Hidden layers
        x = layers.Dense(256, activation='relu', kernel_initializer='he_normal')(x)
        x = layers.LayerNormalization()(x)
        x = layers.Dense(256, activation='relu', kernel_initializer='he_normal')(x)
        x = layers.LayerNormalization()(x)
        x = layers.Dense(128, activation='relu', kernel_initializer='he_normal')(x)
        
        # Output layer
        q_values = layers.Dense(self.n_actions, activation=None, 
                                kernel_initializer='glorot_uniform')(x)
        
        model = keras.Model(inputs=inputs, outputs=q_values)
        return model
    
    def select_action(self, state, epsilon=0.0):
        """Select action using epsilon-greedy policy"""
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions)
        
        # Convert state to tensor
        state_tensor = tf.convert_to_tensor(state[np.newaxis, :], dtype=tf.float32)
        
        # Get Q-values
        q_values = self.q_net(state_tensor, training=False)
        self.last_q_values = q_values[0].numpy()  # Store for debugging
        
        # Check for NaN
        if tf.reduce_any(tf.math.is_nan(q_values)):
            print("⚠️ WARNING: NaN Q-values detected! Using random action.")
            print(f"State: {state}")
            return np.random.randint(self.n_actions)
        
        action = int(tf.argmax(q_values[0]).numpy())
        return action
    
    def train_on_batch(self, states, actions, rewards, next_states, dones):
        """Train on a batch using Double DQN"""
        # Convert to tensors
        states = tf.convert_to_tensor(states, dtype=tf.float32)
        next_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.int32)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        dones = tf.convert_to_tensor(dones, dtype=tf.float32)
        
        # Compute targets using Double DQN
        with tf.GradientTape() as tape:
            # Current Q-values
            q_values = self.q_net(states, training=True)
            batch_indices = tf.range(tf.shape(states)[0])
            action_indices = tf.stack([batch_indices, actions], axis=1)
            current_q = tf.gather_nd(q_values, action_indices)
            
            # Target Q-values (Double DQN)
            next_q_online = self.q_net(next_states, training=False)
            next_actions = tf.argmax(next_q_online, axis=1, output_type=tf.int32)
            
            next_q_target = self.target_net(next_states, training=False)
            next_action_indices = tf.stack([batch_indices, next_actions], axis=1)
            next_q = tf.gather_nd(next_q_target, next_action_indices)
            
            # TD target
            target_q = rewards + (1.0 - dones) * self.gamma * next_q
            target_q = tf.stop_gradient(target_q)
            
            # Huber loss
            loss = tf.reduce_mean(tf.keras.losses.huber(target_q, current_q))
        
        # Check for NaN loss
        if tf.math.is_nan(loss):
            print("⚠️ WARNING: NaN loss detected! Skipping update.")
            return float('nan')
        
        # Compute and apply gradients
        gradients = tape.gradient(loss, self.q_net.trainable_variables)
        
        # Clip gradients
        gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
        
        # Check for NaN gradients
        has_nan = any(tf.reduce_any(tf.math.is_nan(g)) for g in gradients if g is not None)
        if has_nan:
            print("⚠️ WARNING: NaN gradient detected! Skipping update.")
            return float('nan')
        
        self.optimizer.apply_gradients(zip(gradients, self.q_net.trainable_variables))
        self.train_step_count += 1
        
        return float(loss.numpy())
    
    def update_target(self):
        """Update target network"""
        self.target_net.set_weights(self.q_net.get_weights())
    
    def save(self, path):
        """Save model weights"""
        if not path.endswith('.weights.h5'):
            path += '.weights.h5'
        self.q_net.save_weights(path)
    
    def load(self, path):
        """Load model weights"""
        if not path.endswith('.weights.h5'):
            path += '.weights.h5'
        self.q_net.load_weights(path)
        self.target_net.set_weights(self.q_net.get_weights())
    
    def get_q_value_stats(self):
        """Get Q-value statistics for debugging"""
        if self.last_q_values is None:
            return None
        return {
            'mean': float(np.mean(self.last_q_values)),
            'std': float(np.std(self.last_q_values)),
            'min': float(np.min(self.last_q_values)),
            'max': float(np.max(self.last_q_values))
        }