import gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
import pickle
from scipy.integrate import odeint
from torch.distributions import Categorical
from collections import deque

# ================== Tumor environment ==================
class MounthlyNewRL(gym.Env):
    def __init__(self, patient_params):
        super().__init__()
        # Initialize patient parameters
        self.r_S = patient_params['r_S']
        self.r_R = patient_params['r_R']
        self.K = patient_params['K']
        self.d_D = 1.5
        self.a = patient_params['a']
        self.b = patient_params['b']
        
        # Initial state
        self.S0 = patient_params['S0']
        self.R0 = patient_params['R0']
        self.state = np.array([self.S0, self.R0], dtype=np.float32)
        self.baseline = self.S0 + self.R0
        
        # Environment settings
        self.time = 0
        self.max_steps = 365 * 30 // 30  # Maximum number of monthly decision steps
        self.action_space = gym.spaces.Discrete(2)  # Two actions: 0 = no treatment, 1 = 19 days of treatment
        self.observation_space = gym.spaces.Box(low=0, high=np.inf, shape=(1,))
        
        # Trajectory records
        self.trajectory = {
            'timesteps': [],
            'S': [],
            'R': [],
            'actions': [],
            'tumor_burden': [],
            'resistance_ratio': []
        }
        
        # Survival-day counter
        self.total_days = 0

    def reset(self):
        self.state = np.array([self.S0, self.R0], dtype=np.float32)
        self.time = 0
        self.total_days = 0  # Reset day counter
        self._clear_trajectory()
        
        # Record initial state
        self._record_trajectory(0, self.S0 + self.R0)
        
        return self._get_obs()
    
    def step(self, action):
        # Action mapping: 0 = no treatment, 1 = 19 days of treatment
        treatment_days = 0 if action == 0 else 19
        
        weekly_reward = 0
        for day in range(30):
            # Determine whether treatment is given on the current day
            treatment = 1 if day < treatment_days else 0
            
            t_span = [self.time * 30 + day, self.time * 30 + day + 1]
            y0 = self.state.copy()
            solution = odeint(self._tumor_model, y0, t_span, args=(treatment,))
            self.state = solution[-1].astype(np.float32)
            
            total_tumor = self.state.sum()
            daily_reward = self._calculate_reward(total_tumor, treatment)
            weekly_reward += daily_reward
            
            # Update and record survival days
            self.total_days += 1
            self._record_trajectory(treatment, total_tumor)
            
            done = self._check_done(total_tumor)
            if done:
                break
        
        self.time += 1
        # Return additional information: total survival days
        return self._get_obs(), weekly_reward, done, {'total_days': self.total_days}
    
    def _tumor_model(self, y, t, treatment):
        S, R = y
        drug_effect = self.d_D if treatment == 1 else 0
        dSdt = self.r_S * S * (1 - (S+R)/self.K) * (1 - drug_effect) - self.a*S
        dRdt = self.r_R * R * (1 - (S+R)/self.K) - self.b*R
        return [dSdt, dRdt]
    
    def _get_obs(self):
        return np.array([self.state.sum() / self.baseline])
    
    def _calculate_reward(self, tumor_size, treatment):
        reward = 0.1
        # Add a small reward for no treatment to encourage reduced treatment exposure
        if treatment == 0:
            reward += 0.05
        if tumor_size >= 1.2 * self.baseline:
            reward -= 0.1
        return reward
    
    # Termination condition based on tumor burden
    def _check_done(self, tumor_size):
        return (tumor_size >= 1.2 * self.baseline) or (self.time >= self.max_steps)
    
    def _record_trajectory(self, treatment, tumor_size):
        # Use total days as the time index
        self.trajectory['timesteps'].append(self.total_days)
        self.trajectory['S'].append(self.state[0])
        self.trajectory['R'].append(self.state[1])
        self.trajectory['actions'].append(int(treatment))
        self.trajectory['tumor_burden'].append(tumor_size)
        self.trajectory['resistance_ratio'].append(
            self.state[1] / (self.state[0] + self.state[1] + 1e-8)
        )
    
    def _clear_trajectory(self):
        for key in self.trajectory:
            self.trajectory[key].clear()
    
    def get_full_trajectory(self):
        trajectory = {k: np.array(v) for k, v in self.trajectory.items()}
        # Add an explicit duration field
        trajectory['duration'] = self.total_days
        return trajectory

# ================== PPO algorithm ==================
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        
        # Input layer corresponding to V(t)
        self.input_layer = nn.Linear(state_dim, 32)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )
        
        # Deep pyramid network: 128 -> 64 -> 32 -> 16 -> 10
        self.shared = nn.Sequential(
            nn.Linear(64, 128),  # 128 neurons
            nn.ReLU(),
            nn.LayerNorm(128),
            
            nn.Linear(128, 64),  # 64 neurons
            nn.ReLU(),
            nn.LayerNorm(64),
            
            nn.Linear(64, 32),   # 32 neurons
            nn.ReLU(),
            nn.LayerNorm(32),
            
            nn.Linear(32, 16),   # 16 neurons
            nn.ReLU(),
            nn.LayerNorm(16),
            
            nn.Linear(16, 10)    # 10 neurons
        )
        
        # Actor head
        self.actor = nn.Linear(10, action_dim)
        
        # Critic head
        self.critic = nn.Linear(10, 1)
        
        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        # Orthogonal initialization for LSTM weights
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
        # Initialization for fully connected layers
        for layer in [self.input_layer, self.shared]:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, state):
        # Input shape should be [batch_size, state_dim]
        x = self.input_layer(state)  # [batch, 32]
        
        # Add sequence dimension for LSTM: [batch, seq_len=1, features=32]
        x = x.unsqueeze(1)  # Add the sequence dimension
        
        # LSTM processing
        lstm_out, _ = self.lstm(x)  # Output shape: [batch, 1, 64]
        lstm_out = lstm_out.squeeze(1)  # Remove sequence dimension -> [batch, 64]
        
        # Continue with the shared layers
        features = self.shared(lstm_out)
        action_probs = torch.softmax(self.actor(features), dim=-1)
        state_value = self.critic(features).squeeze()
        return action_probs, state_value

class PPO:
    def __init__(self, state_dim, action_dim):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=3e-4)
        self.gamma = 0.99
        self.clip_epsilon = 0.2
        
    def select_action(self, state):
        # Add batch dimension
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # Shape: [1, 1]
        with torch.no_grad():
            probs, value = self.policy(state_t)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()
    
    def update(self, states, actions, old_log_probs, returns):
        states_t = torch.FloatTensor(np.array(states)).to(self.device)  # Shape: [n_steps, 1]
        actions_t = torch.LongTensor(actions).to(self.device)
        old_log_probs_t = torch.FloatTensor(old_log_probs).to(self.device)
        
        probs, values = self.policy(states_t)
        dist = Categorical(probs)
        new_log_probs = dist.log_prob(actions_t)
        
        ratios = torch.exp(new_log_probs - old_log_probs_t)
        advantages = returns - values.detach()
        
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1-self.clip_epsilon, 1+self.clip_epsilon) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = (returns - values).pow(2).mean()
        
        loss = actor_loss + 0.5 * critic_loss
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

# ================== Training system ==================
class NTrainingSystem:
    def __init__(self, patient_params):
        self.env = MounthlyNewRL(patient_params)
        self.patient_params = patient_params
        self.agent = PPO(1, 2)  # Use a two-action space
        self.history = {
            'episodes': [],
            'rewards': [],
            'detailed_data': deque(maxlen=10000),
            'checkpoint_data': []
        }
        # Track the best TTP
        self.best_ttp = 0
        self.best_policy_state_dict = None
        self.best_episode_data = None
        self.best_episode = -1  # Initialize the best episode index as -1
    
    def train(self, total_episodes=100000):
        for ep in range(total_episodes):
            state = self.env.reset()
            rewards = []
            states, actions, log_probs = [], [], []
            
            while True:
                action, log_prob, _ = self.agent.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                
                states.append(state)
                actions.append(action)
                log_probs.append(log_prob)
                rewards.append(reward)
                
                state = next_state
                if done:
                    current_ttp = info['total_days']
                    
                    if current_ttp > self.best_ttp:
                        self.best_ttp = current_ttp
                        self.best_policy_state_dict = copy.deepcopy(self.agent.policy.state_dict())
                        self.best_episode_data = self.env.get_full_trajectory()
                        self.best_episode = ep  # Update the best episode index
                    
                    # Compute returns
                    returns = []
                    R = 0
                    for r in reversed(rewards):
                        R = r + self.agent.gamma * R
                        returns.insert(0, R)
                    returns = torch.FloatTensor(returns).to(self.agent.device)
                    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
                    
                    # Update policy
                    if len(rewards) > 5:
                        self.agent.update(states, actions, log_probs, returns)
                    
                    # Record training data
                    self._record_training_data(ep, rewards, current_ttp)
                    
                    # Save checkpoints periodically
                    if ep % 1000 == 0:
                        self.history['checkpoint_data'].append({
                            'episode': ep,
                            'policy_state': self.agent.policy.state_dict(),
                            'trajectory': self.env.get_full_trajectory(),
                            'ttp': current_ttp
                        })
                    break
    
    def _record_training_data(self, ep, rewards, ttp_days):
        """Record training data, including survival days"""
        self.history['episodes'].append(ep)
        self.history['rewards'].append(sum(rewards))
        self.history['detailed_data'].append({
            'episode': ep,
            'total_reward': sum(rewards),
            'duration': ttp_days,
            **self.env.get_full_trajectory()
        })
    
    def save_training_results(self, filename):
        """Save training results, including the best policy and full episode data"""
        save_data = {
            'patient_params': self.patient_params,
            'training_history': dict(self.history),
            'policy_state_dict': self.agent.policy.state_dict(),
            'best_ttp_policy': self.best_policy_state_dict,
            'best_ttp_info': {
                'ttp': self.best_ttp,
                'episode_data': self.best_episode_data  # Save full episode data
            }
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(save_data, f)