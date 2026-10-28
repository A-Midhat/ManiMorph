"""Full trainer state save and restore, so a run can be split across Slurm jobs.

A resume file holds everything `PPO.train` and `PPOPlus.train` need to continue
from the start of an iteration: the next iteration index, the actor-critic
weights, the observation normalizer, every optimizer, the LR scale, the
training meter, the RNG states, the PPO+ replay ring and the W&B run id.
Environments are re-created and reset by the new process, so the episodes in
flight at the save point are lost; nothing else is.
"""
import os
import random
import signal
import time

import numpy as np
import torch

from metamorph.config import cfg
from metamorph.algos.ppo.envs import get_ob_rms, set_ob_rms

PAUSE_EXIT_CODE = 3
OPTIMIZER_ATTRS = ("optimizer", "actor_optimizer", "critic_optimizer", "temp_optimizer")
REPLAY_TENSORS = ("obs", "next_obs", "act", "rew", "mask", "unimal_ids")


def resume_path():
    return os.path.join(cfg.OUT_DIR, cfg.PPO.RESUME_FILE)


def load_file():
    """The resume state on disk, or None when resuming is off or nothing was saved yet."""
    if not cfg.PPO.RESUME:
        return None
    path = resume_path()
    if not os.path.exists(path):
        print(f"[resume] no state at {path}; starting from iteration 0")
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    print(f"[resume] loaded state from {path}: next iteration {state['next_iter']}")
    return state


def install_pause_handler(trainer):
    """SIGTERM or SIGUSR1 asks the trainer to save and stop at the end of the current iteration."""
    trainer.pause_requested = False
    trainer.paused = False

    def handler(signum, frame):
        trainer.pause_requested = True
        print(f"[resume] signal {signum} received; pausing after the current iteration", flush=True)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGUSR1, handler)


def _tensor_tree(x, fn):
    if isinstance(x, dict):
        return {k: _tensor_tree(v, fn) for k, v in x.items()}
    return fn(x)


def _rng_state(trainer):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if getattr(trainer, "rng", None) is not None:
        state["trainer"] = trainer.rng.bit_generator.state
    return state


def _set_rng_state(trainer, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "trainer" in state and getattr(trainer, "rng", None) is not None:
        trainer.rng.bit_generator.state = state["trainer"]


def save(trainer, next_iter):
    """Write the resume file atomically. `next_iter` is the iteration the next process starts at."""
    opts, seen = {}, set()
    for name in OPTIMIZER_ATTRS:
        opt = getattr(trainer, name, None)
        if opt is None or id(opt) in seen:
            continue
        seen.add(id(opt))
        opts[name] = opt.state_dict()
    state = {
        "next_iter": int(next_iter),
        "actor_critic": trainer.actor_critic.state_dict(),
        "ob_rms": get_ob_rms(trainer.envs),
        "optimizers": opts,
        "lr_scale": list(trainer.lr_scale),
        "train_meter": trainer.train_meter,
        "elapsed": time.time() - trainer.start,
        "rng": _rng_state(trainer),
        "wandb_run_id": trainer.logger.id if trainer.logger_backend == "wandb" else None,
        "max_iters": cfg.PPO.MAX_ITERS,
    }
    replay = getattr(trainer, "replay", None)
    if replay is not None:
        state["replay"] = {
            "pos": replay.pos, "full": replay.full, "capacity": replay.capacity,
            **{k: _tensor_tree(getattr(replay, k), lambda t: t.detach().cpu()) for k in REPLAY_TENSORS},
        }
    path = resume_path()
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
    size = os.path.getsize(path) / 2 ** 30
    print(f"[resume] saved state for iteration {next_iter} to {path} ({size:.2f} GiB)", flush=True)


def apply(trainer, state):
    """Load `state` (from `load_file`) into a built trainer; returns the iteration to start at."""
    if state is None:
        return 0
    if state["max_iters"] != cfg.PPO.MAX_ITERS:
        print(f"[resume] note: MAX_ITERS was {state['max_iters']} at the save, now {cfg.PPO.MAX_ITERS}")
    trainer.actor_critic.load_state_dict(state["actor_critic"])
    set_ob_rms(trainer.envs, state["ob_rms"])
    for name, sd in state["optimizers"].items():
        opt = getattr(trainer, name, None)
        if opt is not None:
            opt.load_state_dict(sd)
    trainer.lr_scale = list(state["lr_scale"])
    trainer.train_meter = state["train_meter"]
    trainer.start = time.time() - state["elapsed"]
    _set_rng_state(trainer, state["rng"])
    replay = getattr(trainer, "replay", None)
    if replay is not None and "replay" in state:
        saved = state["replay"]
        if saved["capacity"] != replay.capacity:
            raise ValueError(f"replay capacity changed: saved {saved['capacity']}, now {replay.capacity}")
        for k in REPLAY_TENSORS:
            live, src = getattr(replay, k), saved[k]
            if isinstance(live, dict):
                for kk in live:
                    live[kk].copy_(src[kk].to(live[kk].device))
            else:
                live.copy_(src.to(live.device))
        replay.pos, replay.full = saved["pos"], saved["full"]
    print(f"[resume] resuming at iteration {state['next_iter']}", flush=True)
    return int(state["next_iter"])


def cleanup():
    """Remove the resume file once a run has finished; the checkpoints stay."""
    path = resume_path()
    if cfg.PPO.RESUME and os.path.exists(path):
        os.remove(path)
        print(f"[resume] run finished; removed {path}", flush=True)


def end_of_iteration(trainer, cur_iter):
    """Save when due or when a pause was requested; returns True when the loop should stop."""
    if not cfg.PPO.RESUME:
        return False
    next_iter = cur_iter + 1
    due = cfg.PPO.RESUME_PERIOD > 0 and next_iter % cfg.PPO.RESUME_PERIOD == 0
    if trainer.pause_requested or due:
        save(trainer, next_iter)
    if trainer.pause_requested and next_iter < cfg.PPO.MAX_ITERS:
        trainer.paused = True
        print(f"[resume] paused at iteration {next_iter} of {cfg.PPO.MAX_ITERS}", flush=True)
        return True
    return False
