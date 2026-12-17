"""Check the saved experiment against its common input and both queue histories."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from traffic.demand import generate_arrivals


def test_paired_outputs(tmp_path):
    config = {"duration_s": 100, "seed": 10, "fixed_green_s": 28, "signal": {}}
    demand = {"abrupt": {"rates": [[0.5, 0.2], [0.2, 0.5]], "shift_s": 50}}
    (tmp_path / "simulation.json").write_text(json.dumps({**config, "seed": 1}))
    (tmp_path / "demand.json").write_text(json.dumps(demand))
    script = Path(__file__).resolve().parents[1] / "evaluate.py"
    subprocess.run(
        [sys.executable, script, "--config", "simulation.json", "--demand", "demand.json",
         "--seed", "10", "--output", "."],
        cwd=tmp_path, check=True,
    )
    assert json.loads((tmp_path / "settings.json").read_text()) == {
        "simulation": config, "demand": demand,
    }
    assert (tmp_path / "queues.png").stat().st_size > 0
    with (tmp_path / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["controller"] for row in rows] == ["Fixed-Time", "Max-Queue"]
    trace = np.loadtxt(tmp_path / "abrupt.csv", delimiter=",", skiprows=1, dtype=int)
    np.testing.assert_array_equal(trace[:, 0], np.arange(100))
    arrivals = generate_arrivals("abrupt", 100, 10, **demand["abrupt"])
    np.testing.assert_array_equal(trace[:, 1:3], arrivals)
    for row, queues in zip(rows, (trace[:, 3:5], trace[:, 5:7])):
        assert int(row["delay_veh_s"]) == queues.sum()
        assert float(row["avg_queue_veh"]) == pytest.approx(queues.sum() / 100)
        assert int(row["unserved_veh"]) == queues[-1].sum()
        assert int(row["throughput_veh"]) == arrivals.sum() - queues[-1].sum()
        assert float(row["switches_h"]) == int(row["switches"]) * 36
