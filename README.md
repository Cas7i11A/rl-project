# Reinforcement Learning for Traffic Signal Control

This project uses a Deep Q-Network (DQN) to optimize traffic signals and reduce vehicle waiting time at a simulated intersection. It compares the DQN against two baseline methods: fixed-time control and longest-queue-first control. It also evaluates whether more frequent learning from recent experience improves adaptation to changing traffic patterns.

## How the signal learns

The simulator models two FIFO queues, north–south and east–west, with configurable Poisson arrivals. It advances one second at a time. Every five seconds, the controller chooses whether to **keep** the current green or **switch** directions.

- **Observation** — Queue lengths, recent arrival rates, signal direction, elapsed green time and remaining clearance time.
- **Reward** — The negative sum of both queue lengths over the five-second interval. Each vehicle that waits one second contributes −1.
- **Constraints** — All controllers use the same action mask, with 10–60 seconds of green and two seconds of all-red clearance when switching.

The DQN has two 64-unit hidden layers and one output per action. It uses a target network and samples batches of 64 transitions from a replay buffer of up to 20,000 entries.

## Setup

Tested on Linux with Python 3.9 and CPU PyTorch. Run the commands from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Train and evaluate

Run the **Fixed-Time** and **Max-Queue** controllers to generate `metrics.csv` and a queue-length plot, `queues.png`.

```bash
python evaluate.py --output results/baselines
```

Train a DQN with uniform replay for balanced and imbalanced stationary traffic. Evaluation compares the trained policies with both traditional controllers on identical unseen arrivals, with exploration and learning disabled.

```bash
python train_dqn.py --output results/quickstart
python evaluate_dqn.py --run-dir results/quickstart
```

Check `results/quickstart/learning.png` for training curves and `summary.csv` in the same directory for queue lengths, waiting times, throughput and switching frequency.

## Compare replay strategies

The experiment suite keeps the DQN and training budget fixed while changing how it samples past experience.

- **Uniform** gives every stored transition the same probability.
- **Fixed recency** gives newer transitions more weight using a constant decay rate.
- **Adaptive** increases the preference for recent transitions when observed arrival rates over the last 5 and 50 minutes diverge. It has no access to future traffic or scheduled changes.

Run a small comparison with one demand reversal and one training seed.

```bash
python run_suite.py --device cpu --workers 1 --workloads abrupt --seeds 123 --steps 3000 --output results/replay-demo
python plot_suite.py --output results/replay-demo
```

For the full experiment, run `python run_suite.py --workers 4 --output results/full`, then `python plot_suite.py --output results/full`. Rerun the same training command to resume interrupted runs.

## Results

The full experiment used five training seeds, 100,000 decisions per run and three shared test traces per workload. The table shows the **mean number of vehicles waiting** across both queues during evaluation. Lower is better.

| Demand | Fixed-Time | Max-Queue | DQN uniform | DQN fixed recency | DQN adaptive |
|---|---:|---:|---:|---:|---:|
| Stationary | 8.63 | 5.46 | **5.35** | 5.44 | 5.39 |
| Abrupt reversal | 17.64 | 6.47 | 5.86 | 6.00 | **5.76** |
| Recurring reversals | 18.17 | 6.44 | **5.71** | 5.76 | 5.87 |
| Demand surge | 18.62 | 7.51 | **6.52** | 6.55 | 6.60 |

Uniform DQN reduced mean queue length by 2.0% to 13.2% relative to Max-Queue. Adaptive replay had the lowest mean queue after training on the abrupt-reversal workload. These results cover a single simulated intersection with unlimited queues and no neighboring signals.

## Configuration

- `configs/simulation.json` and `configs/demand.json` control signal timing and baseline traffic.
- `configs/dqn.json` sets the network, optimizer, exploration schedule and stationary training scenarios.
- `configs/suite.json` defines demand shifts, replay parameters, training budgets and random seeds.

## Saved experiments

- [Main results](results/cpu-100k/summary.csv) cover all 60 runs. Each run includes the final policy, training logs and evaluation metrics.
- [Learning curves](results/learning/summary.csv) track five networks over seven checkpoints.
- [Reversal tests](results/branches/summary.csv) and [matched replay tests](results/matched/summary.csv) compare policies that start from the same five saved training states.


