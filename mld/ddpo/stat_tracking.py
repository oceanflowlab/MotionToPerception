from collections import deque

import numpy as np


class PerActionStatTracker:
    def __init__(self, buffer_size, min_count):
        self.buffer_size = buffer_size
        self.min_count = min_count
        self.stats = {}

    def update(self, actions, rewards):
        actions = np.asarray(actions).reshape(-1)
        rewards = np.asarray(rewards)
        advantages = np.empty_like(rewards)
        for action in np.unique(actions):
            action_rewards = rewards[actions == action]
            key = int(action)
            if key not in self.stats:
                self.stats[key] = deque(maxlen=self.buffer_size)
            self.stats[key].extend(action_rewards)

            if len(self.stats[key]) < self.min_count:
                mean = np.mean(rewards)
                std = np.std(rewards) + 1e-6
            else:
                mean = np.mean(self.stats[key])
                std = np.std(self.stats[key]) + 1e-6
            advantages[actions == action] = (action_rewards - mean) / std
        return advantages

