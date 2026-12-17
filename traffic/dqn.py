"""DQN with legal-action selection and one-step masked Bellman targets."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch import nn

from .simulator import Action, Observation


@dataclass(frozen=True)
class DQNConfig:
    hidden_size: int = 64
    learning_rate: float = 0.001
    gamma: float = 0.99
    batch_size: int = 64
    capacity: int = 20000
    learning_starts: int = 1000
    target_interval: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 8000
    gradient_clip: float = 10.0
    huber_delta: float = 1.0
    queue_scale: float = 20.0
    rate_scale: float = 1.0
    green_scale_s: float = 60.0
    clearance_scale_s: float = 5.0
    reward_divisor: float = 50.0

    def __post_init__(self):
        for n in (self.hidden_size, self.batch_size, self.capacity, self.target_interval,
                  self.epsilon_decay_steps):
            if type(n) is not int or n <= 0:
                raise ValueError("Network sizes, batch size, capacity and intervals must be positive integers")
        if self.capacity < self.batch_size or self.learning_starts < 0:
            raise ValueError("Invalid replay capacity or warm-up")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Invalid discount factor or exploration range")
        for scale in (self.learning_rate, self.gradient_clip, self.huber_delta, self.queue_scale,
                      self.rate_scale, self.green_scale_s, self.clearance_scale_s, self.reward_divisor):
            if not isfinite(scale) or scale <= 0:
                raise ValueError("Learning rate, clipping norm and scales must be positive and finite")

    def epsilon(self, steps):
        fraction = min(steps / self.epsilon_decay_steps, 1.0)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)


def encode(obs: Observation, cfg: DQNConfig):
    """Order queues and observed rates by current/upcoming green, then opposing."""
    i = obs.direction
    return np.array([
        obs.queues[i] / cfg.queue_scale, obs.queues[1 - i] / cfg.queue_scale,
        obs.arrival_rates[i] / cfg.rate_scale, obs.arrival_rates[1 - i] / cfg.rate_scale,
        obs.green_s / cfg.green_scale_s, obs.red_remaining_s / cfg.clearance_scale_s, i,
    ], dtype=np.float32)


def q_network(cfg):
    width = cfg.hidden_size
    return nn.Sequential(nn.Linear(7, width), nn.ReLU(), nn.Linear(width, width),
                         nn.ReLU(), nn.Linear(width, 2)).cpu()


@torch.no_grad()
def choose_action(network, state, mask, epsilon=0.0, rng=None):
    legal = [action for action in Action if mask[action]]
    if not legal:
        raise ValueError("No legal action")
    if epsilon > 0 and rng.random() < epsilon:
        return Action(rng.choice(legal))
    if len(legal) == 1:
        return legal[0]
    device = next(network.parameters()).device
    q = network(torch.as_tensor(state, device=device))
    # With two outputs and both actions legal the maximum needs no further masking.
    return Action(q.argmax().item())


@torch.no_grad()
def td_targets(rewards, next_q, next_masks, terminated, gamma):
    """Only true termination stops bootstrapping. Truncation still needs a legal action."""
    if (~terminated & ~next_masks.any(dim=1)).any():
        raise ValueError("A continuing state needs a legal action")
    best = next_q.masked_fill(~next_masks, -torch.inf).amax(dim=1)
    # Replace terminal values before multiplication, avoiding 0 * -inf.
    return rewards + gamma * best.masked_fill(terminated, 0.0)


class DQN:
    def __init__(self, cfg, device="cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.online = q_network(cfg).to(self.device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.learning_rate)
        self.loss = nn.HuberLoss(delta=cfg.huber_delta)

    def update(self, batch, step):
        """Consume transitions from any sampler. Step counts environment decisions."""
        # Phase 2 supplies individual transitions. The preallocated ring supplies columns.
        if not isinstance(batch, dict):
            batch = {name: np.asarray([getattr(t, name) for t in batch]) for name in
                     ("state", "next_state", "action", "reward", "next_mask", "terminated")}
        states = torch.as_tensor(batch["state"], device=self.device)
        next_states = torch.as_tensor(batch["next_state"], device=self.device)
        actions = torch.as_tensor(batch["action"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch["reward"], dtype=torch.float32, device=self.device)
        masks = torch.as_tensor(batch["next_mask"], dtype=torch.bool, device=self.device)
        terminated = torch.as_tensor(batch["terminated"], dtype=torch.bool, device=self.device)

        targets = td_targets(rewards / self.cfg.reward_divisor, self.target(next_states),
                             masks, terminated, self.cfg.gamma)
        values = self.online(states).gather(1, actions[:, None]).squeeze(1)
        loss = self.loss(values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.gradient_clip,
                                 error_if_nonfinite=True)
        self.optimizer.step()
        if step % self.cfg.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()
