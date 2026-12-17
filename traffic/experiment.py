"""Continuous Phase 3 training. Scheduling information stays outside the sampler."""

import csv
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from .age_replay import AgeReplay
from .dqn import DQN, DQNConfig, choose_action, encode
from .evaluation import run_episode
from .replay import Transition
from .simulator import DECISION_S, Intersection, SignalConfig
from .workloads import make_trace, measure


CONFIG = Path(__file__).resolve().parents[1] / "configs"
METHODS = ("uniform", "fixed", "adaptive")


def settings(path=CONFIG / "suite.json"):
    config = json.loads(Path(path).read_text())
    config["agent"] = json.loads((CONFIG / "dqn.json").read_text())["agent"]
    config["signal"] = json.loads((CONFIG / "simulation.json").read_text())["signal"]
    return config


def configure_worker(device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Select a CUDA build and a GPU allocation or use cpu.")
        torch.cuda.set_device(0)


def memory(device):
    # Linux peak resident set size includes the interpreter and shared libraries.
    return dict(peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
                peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else 0)


def fingerprint(trace):
    return hashlib.sha256(trace.astype("<i8", copy=False).tobytes()).hexdigest()


def atomic_write(path, writer):
    tmp = path.with_suffix(path.suffix + ".tmp")
    writer(tmp)
    tmp.replace(path)


def write_json(path, data):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n"))


def write_csv(path, rows, fields):
    def save(tmp):
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    atomic_write(path, save)


class Experiment:
    """One network, optimizer, queue trajectory and replay ring for a whole workload."""

    def __init__(self, config, workload, method, seed, device):
        self.config = config
        self.spec = config["workloads"][workload]
        self.device = device
        self.workload = workload
        self.method = method
        self.seed = seed
        self.cfg = DQNConfig(**config["agent"])
        self.signal = SignalConfig(**config["signal"])
        self.trace, self.shifts = make_trace(workload, config["steps"], seed, self.spec)
        self.env = Intersection(self.trace, self.signal)
        torch.manual_seed(seed)
        exploration, sampling = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(exploration)
        self.agent = DQN(self.cfg, device)
        self.replay = AgeReplay(self.cfg.capacity, sampling, method, config["replay"])
        self.step = self.updates = 0
        self.elapsed = 0.0
        self.history = []
        self._reset_stats()

    def _reset_stats(self):
        self.loss_sum = self.shift_sum = self.decay_sum = self.age_sum = 0.0
        self.histogram = np.zeros(10, dtype=np.int64)
        self.n_batches = 0

    def advance(self, end, *, learn=True, on_sample=None):
        """Run through decision end, preserving state across all demand changes."""
        cfg, env, replay = self.cfg, self.env, self.replay
        obs = env.observe()
        state = encode(obs, cfg)
        for i in range(self.step, end):
            action = choose_action(self.agent.online, state, obs.action_mask, cfg.epsilon(i), self.rng)
            t = env.time_s
            obs, reward, truncated = env.step(action)
            next_state = encode(obs, cfg)
            # Counts become observable only after these five seconds have elapsed.
            replay.observe(self.trace[t:env.time_s].sum(axis=0))
            replay.add(Transition(state, action, reward, next_state, env.continuation_mask,
                                  False, truncated, t))
            state = next_state
            self.step = i + 1
            self.shift_sum += replay.shift
            self.decay_sum += replay.decay
            if learn and self.step > cfg.learning_starts and len(replay) >= cfg.batch_size:
                batch = replay.sample(cfg.batch_size)
                if on_sample is not None:
                    on_sample(batch)
                self.loss_sum += self.agent.update(batch, self.step)
                self.n_batches += 1
                self.updates += 1
                ages = batch["age"]
                self.age_sum += float(ages.sum())
                bins = np.minimum((ages * 10).astype(int), 9)
                self.histogram += np.bincount(bins, minlength=10)
            if self.step % self.config["log_interval"] == 0 or env.done:
                self._log()

    def _log(self):
        start = self.history[-1]["step"] if self.history else 0
        n = self.step - start
        queues = self.env.queue_history[start * DECISION_S:self.env.time_s]
        count = int(self.histogram.sum())
        self.history.append(dict(
            step=self.step, avg_queue_veh=float(queues.sum()) / (n * DECISION_S),
            delay_veh_s=int(queues.sum()), loss=self.loss_sum / self.n_batches if self.n_batches else None,
            shift=self.shift_sum / n, decay=self.decay_sum / n,
            mean_age=self.age_sum / count if count else None,
            **{f"age_{k}": int(v) for k, v in enumerate(self.histogram)},
        ))
        self._reset_stats()

    def snapshot(self):
        """Checkpoints are written only on logging boundaries or at the horizon."""
        env = self.env
        if not self.history or self.history[-1]["step"] != self.step:
            raise ValueError("Checkpoint must follow a completed log interval")
        return dict(
            config=self.config, method=self.method, workload=self.workload, seed=self.seed,
            arrivals=fingerprint(self.trace), step=self.step, updates=self.updates,
            elapsed=self.elapsed, history=self.history, online=self.agent.online.state_dict(),
            target=self.agent.target.state_dict(), optimizer=self.agent.optimizer.state_dict(),
            replay=self.replay.state_dict(), rng=self.rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if self.device == "cuda" else None,
            direction=env.direction, green_s=env.green_s, red_remaining_s=env.red_remaining_s,
            switches=env.switches, queues=[list(q) for q in env.queues],
            waits=torch.tensor(env.waits_s, dtype=torch.int32),
            queue_history=torch.tensor(env.queue_history[:env.time_s], dtype=torch.int32),
        )

    def restore(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (any(data[k] != getattr(self, k) for k in ("config", "method", "workload", "seed"))
                or data["arrivals"] != fingerprint(self.trace)):
            raise ValueError("Checkpoint and run settings or arrival trace differ")
        self.step, self.updates = data["step"], data["updates"]
        self.elapsed, self.history = data["elapsed"], data["history"]
        self.agent.online.load_state_dict(data["online"])
        self.agent.target.load_state_dict(data["target"])
        self.agent.optimizer.load_state_dict(data["optimizer"])
        self.replay.load_state_dict(data["replay"])
        self.rng.bit_generator.state = data["rng"]
        torch.set_rng_state(data["torch_rng"])
        if self.device == "cuda" and data["cuda_rng"] is not None:
            torch.cuda.set_rng_state(data["cuda_rng"])
        env = self.env
        env.time_s = self.step * DECISION_S
        for k in ("direction", "green_s", "red_remaining_s", "switches"):
            setattr(env, k, data[k])
        for queue, values in zip(env.queues, data["queues"]):
            queue.clear()
            queue.extend(values)
        env.waits_s = data["waits"].tolist()
        env.queue_history[:env.time_s] = data["queue_history"].numpy()
        self._reset_stats()

    @torch.inference_mode()
    def evaluate(self):
        """Run separate frozen policies with no sampler or updates."""
        policy = self.agent.online.eval()

        def greedy(obs):
            return choose_action(policy, encode(obs, self.cfg), obs.action_mask)

        rows = []
        for seed in self.config["evaluation_seeds"]:
            trace, shifts = make_trace(self.workload, self.config["evaluation_steps"], seed, self.spec)
            env = run_episode(trace, self.signal, greedy)
            metrics, _ = measure(env, shifts, self.config["window"])
            rows.append(dict(seed=seed, arrival_sha256=fingerprint(trace), **metrics))
        return rows


def run_one(config, root, workload, method, seed, device, deadline=None):
    """Run through the budget or pause at a logging boundary. result.json commits a run."""
    path = root / workload / method / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "result.json").exists():
        return "complete"
    if deadline is not None and perf_counter() >= deadline:
        return "paused"

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    exp = Experiment(config, workload, method, seed, device)
    checkpoint = path / "resume.pt"
    if checkpoint.exists():
        exp.restore(checkpoint)
    started = perf_counter()
    prior = exp.elapsed
    while not exp.env.done:
        exp.advance(min(exp.step + config["log_interval"], config["steps"]))
        expired = deadline is not None and perf_counter() >= deadline
        if expired or exp.env.done or exp.step % config["checkpoint_interval"] == 0:
            exp.elapsed = prior + perf_counter() - started
            atomic_write(checkpoint, lambda tmp: torch.save(exp.snapshot(), tmp))
            write_csv(path / "progress.csv", exp.history, exp.history[0].keys())
        if expired:
            return "paused"

    elapsed = prior + perf_counter() - started
    # Rebuild progress even if the previous process stopped between the two writes.
    write_csv(path / "progress.csv", exp.history, exp.history[0].keys())
    train, events = measure(exp.env, exp.shifts, config["window"])
    write_csv(path / "adaptation.csv", events, ["shift_step", "offset", "queue", "delay_veh_s"])
    policy = {"state_dict": exp.agent.online.state_dict(), "agent": config["agent"],
              "signal": config["signal"], "method": method, "seed": seed,
              "workload": workload, "steps": exp.step}
    atomic_write(path / "policy.pt", lambda tmp: torch.save(policy, tmp))
    eval_start = perf_counter()
    evaluation = exp.evaluate()
    result = dict(workload=workload, method=method, seed=seed, steps=exp.step,
                  shifts=exp.shifts, train=train, evaluation=evaluation,
                  arrival_sha256=fingerprint(exp.trace), device=device, updates=exp.updates,
                  training_s=elapsed, evaluation_s=perf_counter() - eval_start,
                  decisions_s=exp.step / elapsed, updates_s=exp.updates / elapsed,
                  **memory(device))
    write_json(path / "result.json", result)
    return "finished"
