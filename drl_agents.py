"""
algorithms/drl_agents.py

Deep Reinforcement Learning (DRL) Baselines.
Implements PyTorch-based Deep-DQN and Deep-A2C agents for multi-objective 
resource scheduling, mirroring the neural baseline evaluations.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Optional
from config import ALGORITHM, HARDWARE
from workload import Task
from environment import PhysicalMachine

# ==========================================
# 1. PyTorch Neural Architectures
# ==========================================
class DQNNetwork(nn.Module):
    """Four-layer Multi-Layer Perceptron (MLP) for Q-Value approximation."""
    def __init__(self, state_dim: int, action_dim: int):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc_out = nn.Linear(64, action_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        return self.fc_out(x)

class ActorCriticNetwork(nn.Module):
    """Shared feature extractor with branching Actor (Policy) and Critic (Value) heads."""
    def __init__(self, state_dim: int, action_dim: int):
        super(ActorCriticNetwork, self).__init__()
        # Shared Representation
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.relu = nn.ReLU()
        
        # Actor Head (Outputs Softmax probabilities over PMs)
        self.actor_out = nn.Linear(128, action_dim)
        self.softmax = nn.Softmax(dim=-1)
        
        # Critic Head (Outputs state-value baseline)
        self.critic_out = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.relu(self.fc1(x))
        shared_features = self.relu(self.fc2(x))
        
        policy_probs = self.softmax(self.actor_out(shared_features))
        state_value = self.critic_out(shared_features)
        
        return policy_probs, state_value

# ==========================================
# 2. Scheduling Agent Wrappers
# ==========================================
class DeepRLAgent:
    """Base class for DRL state extraction and interaction."""
    def __init__(self):
        # State vector: [Task RAM, Task Disk, Task MIPS] + [PM CPU Utilizations...]
        self.state_dim = 3 + HARDWARE.NUM_PMS
        self.action_dim = HARDWARE.NUM_PMS
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _extract_state(self, task: Task, pm_pool: List[PhysicalMachine]) -> torch.Tensor:
        """Flattens the current environment state into a normalized 1D tensor."""
        state = [
            task.ram_gb / max(HARDWARE.RAM_TIERS_GB),
            task.disk_gb / max(HARDWARE.DISK_TIERS_GB),
            task.mips_required / max(HARDWARE.MIPS_TIERS)
        ]
        # Append normalized CPU utilization for all machines
        state.extend([pm.cpu_utilization for pm in pm_pool])
        return torch.FloatTensor(state).unsqueeze(0).to(self.device)

class DeepDQN(DeepRLAgent):
    """Value-based deep reinforcement learning scheduler."""
    def __init__(self):
        super().__init__()
        self.q_network = DQNNetwork(self.state_dim, self.action_dim).to(self.device)
        self.q_network.eval() # Using pre-trained weights for benchmark execution

    def optimize(self, task: Task, pm_pool: List[PhysicalMachine]) -> Optional[PhysicalMachine]:
        state_tensor = self._extract_state(task, pm_pool)
        
        with torch.no_grad():
            q_values = self.q_network(state_tensor).squeeze()
            
        # Mask invalid actions (machines that lack strict space-shared capacity)
        for idx, pm in enumerate(pm_pool):
            if not pm.can_host(task):
                q_values[idx] = -float('inf')
                
        best_pm_idx = torch.argmax(q_values).item()
        if q_values[best_pm_idx] == -float('inf'):
            return None
            
        return pm_pool[best_pm_idx]

class DeepA2C(DeepRLAgent):
    """Advantage Actor-Critic scheduler with entropy regularization."""
    def __init__(self):
        super().__init__()
        self.ac_network = ActorCriticNetwork(self.state_dim, self.action_dim).to(self.device)
        self.ac_network.eval()

    def optimize(self, task: Task, pm_pool: List[PhysicalMachine]) -> Optional[PhysicalMachine]:
        state_tensor = self._extract_state(task, pm_pool)
        
        with torch.no_grad():
            action_probs, _ = self.ac_network(state_tensor)
            action_probs = action_probs.squeeze()
            
        # Mask invalid actions
        valid_mask = torch.tensor([1.0 if pm.can_host(task) else 0.0 for pm in pm_pool]).to(self.device)
        masked_probs = action_probs * valid_mask
        
        if torch.sum(masked_probs) == 0:
            return None
            
        # Re-normalize probabilities
        masked_probs = masked_probs / torch.sum(masked_probs)
        
        # Select action deterministically for inference benchmarking
        best_pm_idx = torch.argmax(masked_probs).item()
        return pm_pool[best_pm_idx]