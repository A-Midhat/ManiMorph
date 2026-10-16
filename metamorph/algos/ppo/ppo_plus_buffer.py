"""Rollout and replay storage for PPO+.

The rollout buffer is the on-policy actor set D of the paper's Algorithm 1; it
stores the pre-squash sample `u` next to the executed action so the actor can
re-score it without inverting tanh. The replay ring is the critic set B.
"""

import gym
import torch

from metamorph.config import cfg


def _zeros_like_space(obs_space, lead_shape, device):
    if isinstance(obs_space, gym.spaces.Dict):
        return {
            key: torch.zeros(*lead_shape, *space.shape, device=device)
            for key, space in obs_space.spaces.items()
        }
    return torch.zeros(*lead_shape, *obs_space.shape, device=device)


def _index_obs(obs, idx):
    if isinstance(obs, dict):
        return {key: val[idx] for key, val in obs.items()}
    return obs[idx]


def _flatten_obs(obs, lead_dims=2):
    if isinstance(obs, dict):
        return {key: val.reshape(-1, *val.shape[lead_dims:]) for key, val in obs.items()}
    return obs.reshape(-1, *obs.shape[lead_dims:])


class RolloutBufferPlus:
    def __init__(self, obs_space, act_shape):
        T, P = cfg.PPO.TIMESTEPS, cfg.PPO.NUM_ENVS
        self.T, self.P = T, P
        self.obs_space = obs_space
        self.obs = _zeros_like_space(obs_space, (T, P), "cpu")
        self.final_obs = _zeros_like_space(obs_space, (P,), "cpu")
        self.act = torch.zeros(T, P, *act_shape)
        self.pre_act = torch.zeros(T, P, *act_shape)
        self.logp = torch.zeros(T, P, 1)
        self.rew = torch.zeros(T, P, 1)
        self.masks = torch.ones(T, P, 1)
        self.timeout = torch.ones(T, P, 1)
        self.adv = torch.zeros(T, P, 1)
        self.unimal_ids = torch.zeros(T, P).long()
        self.final_unimal_ids = torch.zeros(P).long()
        self.step = 0

    def to(self, device):
        for name in ("act", "pre_act", "logp", "rew", "masks", "timeout", "adv",
                     "unimal_ids", "final_unimal_ids"):
            setattr(self, name, getattr(self, name).to(device))
        if isinstance(self.obs, dict):
            self.obs = {k: v.to(device) for k, v in self.obs.items()}
            self.final_obs = {k: v.to(device) for k, v in self.final_obs.items()}
        else:
            self.obs = self.obs.to(device)
            self.final_obs = self.final_obs.to(device)

    def insert(self, obs, act, pre_act, logp, rew, masks, timeouts, unimal_ids):
        if isinstance(obs, dict):
            for key, val in obs.items():
                self.obs[key][self.step] = val
        else:
            self.obs[self.step] = obs
        self.act[self.step] = act
        self.pre_act[self.step] = pre_act
        self.logp[self.step] = logp
        self.rew[self.step] = rew
        self.masks[self.step] = masks
        self.timeout[self.step] = timeouts
        self.unimal_ids[self.step] = torch.as_tensor(unimal_ids, dtype=torch.long).squeeze()
        self.step = (self.step + 1) % self.T

    def set_final(self, obs, unimal_ids):
        if isinstance(obs, dict):
            for key, val in obs.items():
                self.final_obs[key].copy_(val)
        else:
            self.final_obs.copy_(obs)
        self.final_unimal_ids.copy_(torch.as_tensor(unimal_ids, dtype=torch.long).squeeze())

    def all_obs_flat(self):
        """Every rollout observation followed by the final one: (T*P + P, ...), row t*P + p."""
        if isinstance(self.obs, dict):
            obs = {k: torch.cat([v.reshape(-1, *v.shape[2:]), self.final_obs[k]], dim=0)
                   for k, v in self.obs.items()}
        else:
            obs = torch.cat([self.obs.reshape(-1, *self.obs.shape[2:]), self.final_obs], dim=0)
        ids = torch.cat([self.unimal_ids.reshape(-1), self.final_unimal_ids], dim=0)
        return obs, ids

    def get_sampler(self, rng, batch_size):
        n = self.T * self.P
        assert n >= batch_size
        perm = torch.as_tensor(rng.permutation(n), device=self.adv.device)
        flat_obs = _flatten_obs(self.obs)
        for start in range(0, n - batch_size + 1, batch_size):
            idx = perm[start:start + batch_size]
            yield {
                "obs": _index_obs(flat_obs, idx),
                "pre_act": self.pre_act.reshape(n, -1)[idx],
                "logp_old": self.logp.reshape(n, 1)[idx],
                "adv": self.adv.reshape(n, 1)[idx],
                "unimal_ids": self.unimal_ids.reshape(n)[idx],
            }


class ReplayBufferPlus:
    """Fixed-capacity ring of (obs, act, rew, mask, next_obs, unimal_id) rows.

    Rows whose episode ended at that step are not stored: the vec env resets inside the
    worker, so the true final observation is not available, and with `ignore_done: False`
    every Door/Lift episode end is a time limit anyway (1 row in 500). Stored rows
    therefore always carry mask = 1.
    """

    def __init__(self, obs_space, act_shape, capacity, device):
        self.capacity = int(capacity)
        self.device = device
        self.obs_space = obs_space
        self.obs = _zeros_like_space(obs_space, (self.capacity,), device)
        self.next_obs = _zeros_like_space(obs_space, (self.capacity,), device)
        self.act = torch.zeros(self.capacity, *act_shape, device=device)
        self.rew = torch.zeros(self.capacity, device=device)
        self.mask = torch.zeros(self.capacity, device=device)
        self.unimal_ids = torch.zeros(self.capacity, dtype=torch.long, device=device)
        self.pos = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.pos

    @property
    def nbytes(self):
        tensors = [self.act, self.rew, self.mask, self.unimal_ids]
        for store in (self.obs, self.next_obs):
            tensors.extend(store.values() if isinstance(store, dict) else [store])
        return sum(t.numel() * t.element_size() for t in tensors)

    def _write(self, sl, obs, act, rew, mask, next_obs, ids):
        if isinstance(self.obs, dict):
            for key in self.obs:
                self.obs[key][sl] = obs[key].to(self.device)
                self.next_obs[key][sl] = next_obs[key].to(self.device)
        else:
            self.obs[sl] = obs.to(self.device)
            self.next_obs[sl] = next_obs.to(self.device)
        self.act[sl] = act.to(self.device)
        self.rew[sl] = rew.to(self.device)
        self.mask[sl] = mask.to(self.device)
        self.unimal_ids[sl] = ids.to(self.device)

    def add_batch(self, obs, act, rew, mask, next_obs, ids):
        n = act.shape[0]
        if n == 0:
            return 0
        if n > self.capacity:
            keep = slice(n - self.capacity, n)
            obs, next_obs = _index_obs(obs, keep), _index_obs(next_obs, keep)
            act, rew, mask, ids = act[keep], rew[keep], mask[keep], ids[keep]
            n = self.capacity
        end = self.pos + n
        if end <= self.capacity:
            self._write(slice(self.pos, end), obs, act, rew, mask, next_obs, ids)
            self.pos = end % self.capacity
            self.full = self.full or end >= self.capacity
            return n
        head = self.capacity - self.pos
        first, second = slice(0, head), slice(head, n)
        self.add_batch(_index_obs(obs, first), act[first], rew[first], mask[first],
                       _index_obs(next_obs, first), ids[first])
        self.add_batch(_index_obs(obs, second), act[second], rew[second], mask[second],
                       _index_obs(next_obs, second), ids[second])
        return n

    def add_rollout(self, rollout):
        T, P = rollout.T, rollout.P
        n = T * P
        if isinstance(rollout.obs, dict):
            next_obs = {k: torch.cat([v[1:], rollout.final_obs[k].unsqueeze(0)], dim=0)
                        for k, v in rollout.obs.items()}
        else:
            next_obs = torch.cat([rollout.obs[1:], rollout.final_obs.unsqueeze(0)], dim=0)
        keep = rollout.masks.reshape(n) > 0
        return self.add_batch(
            _index_obs(_flatten_obs(rollout.obs), keep),
            rollout.act.reshape(n, -1)[keep],
            rollout.rew.reshape(n)[keep],
            rollout.masks.reshape(n)[keep],
            _index_obs(_flatten_obs(next_obs), keep),
            rollout.unimal_ids.reshape(n)[keep],
        )

    def sample(self, idx):
        idx = torch.as_tensor(idx, device=self.device, dtype=torch.long)
        return (
            _index_obs(self.obs, idx),
            self.act[idx],
            self.rew[idx],
            self.mask[idx],
            _index_obs(self.next_obs, idx),
            self.unimal_ids[idx],
        )
