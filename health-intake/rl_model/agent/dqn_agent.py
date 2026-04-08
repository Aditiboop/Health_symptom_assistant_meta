"""
Deep Q-Network (DQN) Agent for Health Symptom Intake
Selects optimal next question based on patient state vector
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from typing import List, Tuple, Optional
import os
import json


# ─── Neural Network ──────────────────────────────────────────────────────────
class DQNNetwork(nn.Module):
    """
    Dueling DQN architecture:
    - Shared feature extractor
    - Separate value and advantage streams
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]):
        super().__init__()

        # Shared layers
        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU()]
            in_dim = h
        self.shared = nn.Sequential(*layers)

        # Dueling streams
        self.value_stream = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared(x)
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        # Dueling aggregation: Q = V + (A - mean(A))
        q_values = value + advantages - advantages.mean(dim=-1, keepdim=True)
        return q_values


# ─── Prioritized Replay Buffer ────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, valid_actions):
        self.buffer.append((state, action, reward, next_state, done, valid_actions))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, valid_actions = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
            valid_actions,
        )

    def __len__(self):
        return len(self.buffer)


# ─── DQN Agent ────────────────────────────────────────────────────────────────
class DQNAgent:
    """
    Double DQN agent with:
    - ε-greedy exploration
    - Target network soft updates
    - Mask for invalid actions (already-asked questions)
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        target_update_freq: int = 200,
        device: Optional[str] = None,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.train_step = 0

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.online_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay = ReplayBuffer()
        self.loss_history = []

    # ── Action selection ──────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray, valid_actions: List[int]) -> int:
        """ε-greedy with action masking."""
        if not valid_actions:
            return 0

        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_vals = self.online_net(s).squeeze(0)

            # Mask invalid actions
            mask = torch.full((self.action_dim,), float('-inf'))
            mask[valid_actions] = 0.0
            q_vals = q_vals + mask.to(self.device)

            return int(q_vals.argmax().item())

    def select_action_inference(self, state: np.ndarray, valid_actions: List[int]) -> int:
        """Pure greedy for production (no exploration)."""
        if not valid_actions:
            return 0
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_vals = self.online_net(s).squeeze(0)
            mask = torch.full((self.action_dim,), float('-inf'))
            mask[valid_actions] = 0.0
            q_vals = q_vals + mask.to(self.device)
            return int(q_vals.argmax().item())

    # ── Learning ──────────────────────────────────────────────────────────────

    def store(self, state, action, reward, next_state, done, valid_actions):
        self.replay.push(state, action, reward, next_state, done, valid_actions)

    def learn(self) -> Optional[float]:
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, valid_actions_batch = self.replay.sample(self.batch_size)

        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        current_q = self.online_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Double DQN target
        with torch.no_grad():
            next_actions = self.online_net(next_states_t).argmax(dim=1)
            next_q = self.target_net(next_states_t).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = nn.SmoothL1Loss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)
        self.optimizer.step()

        self.train_step += 1
        self.loss_history.append(loss.item())

        # Target network update
        if self.train_step % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item()

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "online_state_dict": self.online_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "train_step": self.train_step,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_state_dict"])
        self.target_net.load_state_dict(ckpt["target_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_end)
        self.train_step = ckpt.get("train_step", 0)
        self.online_net.eval()
        self.target_net.eval()

    def get_q_values(self, state: np.ndarray, valid_actions: List[int]) -> dict:
        """Return Q-values for explainability."""
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_vals = self.online_net(s).squeeze(0).cpu().numpy()
        return {i: float(q_vals[i]) for i in valid_actions}
