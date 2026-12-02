"""Shared public feature encoder and masked four-action learning policies."""
from collections import deque
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np
import torch
from torch import nn

from .adaptive import pool_heads
from .four_pools import POOL_ORDER

ACTIONS = len(POOL_ORDER)
GLOBAL_FEATURES = (
    'fatigue', 'recovery_need', 'watch_ratio', 'watch_trend', 'pass_rate',
    'completion_rate', 'like_rate', 'pass_streak', 'progress', 'recent_impressions',
    'category_exposure_available', 'affect_exposure_available', 'affect_valence',
    'affect_arousal', 'stm_ltm_cosine', 'watch_available', 'trend_available',
    'pass_available', 'completion_available', 'like_available', 'progress_available',
)
ITEM_FEATURES = (
    'stm_cosine', 'pool_relevance', 'semantic_cost', 'affective_cost',
    'recovery_suitability', 'valence', 'arousal', 'category_exposure', 'onboarding_category',
)
WIDTH = 1 + len(GLOBAL_FEATURES) + len(ITEM_FEATURES)


@dataclass(frozen=True)
class EncodedState:
    rows: np.ndarray
    mask: np.ndarray

    def flatten(self):
        return np.concatenate((self.rows.ravel(), self.mask)).astype(np.float32)


def encode(state):
    """Encode only public quantities available before the impression."""
    heads = pool_heads(state)
    obs = state.observables
    recent = (obs.recent_mean_watch_ratio, obs.watch_ratio_trend, obs.recent_pass_rate,
              obs.recent_completion_rate, obs.recent_like_rate)
    short, long = np.asarray(state.stm_vector), np.asarray(state.ltm_vector)
    cosine = (short @ long) / (np.linalg.norm(short) * np.linalg.norm(long))
    exposure = dict(state.category_exposure)
    mood = state.affect_exposure
    common = (obs.fatigue_risk, obs.recovery_need, *(value or 0. for value in recent),
              min(1., obs.consecutive_passes / 10), obs.session_progress or 0.,
              obs.recent_impressions / 10, bool(exposure), bool(mood),
              *(mood[:2] if mood else (0., 0.)), np.clip(cosine, -1, 1),
              *(value is not None for value in recent), obs.session_progress is not None)
    rows = np.zeros((ACTIONS, WIDTH), dtype=np.float32)
    for action, head in heads.items():
        item = state.pools[action][0]
        rows[action] = (1., *common, head.relevance, item.relevance, head.semantic, head.affective,
                        head.suitability, item.affect.valence, item.affect.arousal,
                        exposure.get(item.category, 0.), item.category in state.categories)
    if not np.isfinite(rows).all():
        raise ValueError('Policy features must be finite')
    return EncodedState(rows, np.asarray(state.availability, dtype=bool))


def check_number(value, name, low, high, *, strictly_positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high
            or not math.isfinite(value) or (strictly_positive and value == 0)):
        raise ValueError(f'Invalid {name}: {value!r}')


def choose(scores, mask):
    available = np.flatnonzero(mask)
    if not len(available):
        raise ValueError('No pool actions available')
    return int(available[np.argmax(scores[available])])


@dataclass(frozen=True)
class LinUCBConfig:
    exploration: float = .5
    regularization: float = 1.0

    def __post_init__(self):
        check_number(self.exploration, 'exploration', 0, 1e6)
        check_number(self.regularization, 'regularization', 1e-8, 1e8)


class LinUCB:
    def __init__(self, config=LinUCBConfig()):
        self.config = config
        self.inverse = np.repeat((np.eye(WIDTH) / config.regularization)[None], ACTIONS, axis=0)
        self.b = np.zeros((ACTIONS, WIDTH))
        self.training = True

    def select_pool(self, state):
        return self.select_encoded(encode(state))

    def select_encoded(self, encoded):
        rows = encoded.rows
        estimates = np.einsum('ai,aij,aj->a', rows, self.inverse, self.b)
        if self.training:
            std = np.sqrt(np.maximum(0, np.einsum('ai,aij,aj->a', rows, self.inverse, rows)))
            estimates += self.config.exploration * std
        return choose(estimates, encoded.mask)

    def update(self, encoded, action, reward):
        if not self.training:
            raise RuntimeError('Cannot update a frozen policy')
        if not 0 <= action < ACTIONS or not encoded.mask[action]:
            raise ValueError('Cannot update an unavailable action')
        row = encoded.rows[action].astype(float)
        inverse = self.inverse[action]
        direction = inverse @ row
        self.inverse[action] -= np.outer(direction, direction) / (1 + row @ direction)
        self.b[action] += reward * row

    def freeze(self):
        self.training = False

    def checkpoint(self):
        return {'inverse': torch.from_numpy(self.inverse.copy()), 'b': torch.from_numpy(self.b.copy())}

    def restore(self, state):
        self.inverse = state['inverse'].numpy().copy()
        self.b = state['b'].numpy().copy()


@dataclass(frozen=True)
class DQNConfig:
    hidden: int = 48
    learning_rate: float = .001
    gamma: float = .95
    epsilon_start: float = .8
    epsilon_end: float = .05
    epsilon_steps: int = 1500
    replay_capacity: int = 10000
    batch_size: int = 32
    target_interval: int = 100
    gradient_clip: float = 5.0

    def __post_init__(self):
        for name in ('hidden', 'epsilon_steps', 'replay_capacity', 'batch_size', 'target_interval'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('gamma', 'epsilon_start', 'epsilon_end'):
            check_number(getattr(self, name), name, 0, 1)
        check_number(self.learning_rate, 'learning rate', 0, 1, strictly_positive=True)
        check_number(self.gradient_clip, 'gradient clip', 0, 1e6, strictly_positive=True)
        if self.batch_size > self.replay_capacity or self.epsilon_end > self.epsilon_start:
            raise ValueError('Invalid replay size or epsilon schedule')


def masked_targets(rewards, terminal, next_mask, next_values, gamma):
    valid = next_mask.any(dim=1) & ~terminal
    best = next_values.masked_fill(~next_mask, -torch.inf).max(dim=1).values
    return rewards + gamma * torch.where(valid, best, torch.zeros_like(best))


class DQN:
    def __init__(self, config=DQNConfig(), seed=5505):
        self.config = config
        self.training = True
        explore, replay = np.random.SeedSequence(seed).spawn(2)
        self.explore_rng = np.random.default_rng(explore)
        self.replay_rng = np.random.default_rng(replay)
        self.steps = self.updates = 0
        self.replay = deque(maxlen=config.replay_capacity)

        def network():
            return nn.Sequential(nn.Linear(ACTIONS * (WIDTH + 1), config.hidden),
                                 nn.ReLU(), nn.Linear(config.hidden, ACTIONS))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online = network()
            self.target = network()
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)

    @property
    def epsilon(self):
        if not self.training:
            return 0.
        progress = min(self.steps / self.config.epsilon_steps, 1)
        return self.config.epsilon_start + progress * (self.config.epsilon_end - self.config.epsilon_start)

    def select_pool(self, state):
        encoded = encode(state)
        available = np.flatnonzero(encoded.mask)
        if self.training and len(available) and self.explore_rng.random() < self.epsilon:
            return int(self.explore_rng.choice(available))
        with torch.no_grad():
            scores = self.online(torch.from_numpy(encoded.flatten())).numpy()
        return choose(scores, encoded.mask)

    def update(self, encoded, action, reward, following=None):
        if not self.training:
            raise RuntimeError('Cannot update a frozen policy')
        if not 0 <= action < ACTIONS or not encoded.mask[action]:
            raise ValueError('Cannot update an unavailable action')
        terminal = following is None
        next_state = torch.from_numpy(following.flatten()) if following else torch.zeros(ACTIONS * (WIDTH + 1))
        mask = torch.from_numpy(following.mask.copy()) if following else torch.zeros(ACTIONS, dtype=torch.bool)
        self.replay.append((torch.from_numpy(encoded.flatten()), action, float(reward), next_state, mask, terminal))
        self.steps += 1
        if len(self.replay) < self.config.batch_size:
            return None
        indices = self.replay_rng.choice(len(self.replay), self.config.batch_size, replace=False)
        states, actions, rewards, next_states, next_masks, terminals = zip(*(self.replay[i] for i in indices))
        chosen = self.online(torch.stack(states)).gather(1, torch.tensor(actions)[:, None]).squeeze(1)
        with torch.no_grad():
            targets = masked_targets(torch.tensor(rewards, dtype=torch.float32), torch.tensor(terminals),
                                     torch.stack(next_masks), self.target(torch.stack(next_states)),
                                     self.config.gamma)
        loss = nn.functional.smooth_l1_loss(chosen, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.config.gradient_clip)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())

    def freeze(self):
        self.training = False
        self.online.eval()

    def checkpoint(self):
        return {'online': self.online.state_dict(), 'target': self.target.state_dict(),
                'optimizer': self.optimizer.state_dict(), 'steps': self.steps, 'updates': self.updates,
                'replay': list(self.replay), 'explore_rng': self.explore_rng.bit_generator.state,
                'replay_rng': self.replay_rng.bit_generator.state}

    def restore(self, state):
        self.online.load_state_dict(state['online'])
        self.target.load_state_dict(state['target'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.steps, self.updates = state['steps'], state['updates']
        self.replay = deque(state['replay'], maxlen=self.config.replay_capacity)
        self.explore_rng.bit_generator.state = state['explore_rng']
        self.replay_rng.bit_generator.state = state['replay_rng']
