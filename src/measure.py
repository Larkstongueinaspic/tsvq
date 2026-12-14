"""Warm-up, wall time and actual Spark metrics keyed by job group."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


def compare(functions, expected, repeats=5, to_host=np.asarray):
    """Warm each method once. Rotate order, check every timed output outside timer."""
    names = list(functions)
    trials = {key: [] for key in names}
    for i in range(repeats + 1):
        for key in names:
            start = perf_counter()
            result = functions[key]()
            elapsed = perf_counter() - start
            np.testing.assert_array_equal(to_host(result), expected[key])
            if i:
                trials[key].append(elapsed)
        names = names[1:] + names[:1]
    return {
        key: dict(seconds=median(times), trials=times) for key, times in trials.items()
    }


class Timings:
    def __init__(self):
        self.rows = {}

    def time(self, name, blocks, function, sc=None):
        self.rows[name] = []
        print("running", name, flush=True)
        for i in range(4):
            result = self.trial(name, blocks, function, i, sc)
        return result

    def trial(self, name, blocks, function, i, sc=None):
        """Time one call, allowing paired experiments to rotate their run order."""
        group = f"{name}-{i}"
        if sc:
            sc.setJobGroup(group, group)
        try:
            start = perf_counter()
            result, workers = function()
            elapsed = perf_counter() - start
        finally:
            if sc:
                sc.setLocalProperty("spark.jobGroup.id", None)
        if i:
            self.rows.setdefault(name, []).append(
                dict(
                    group=group,
                    seconds=elapsed,
                    blocks=blocks,
                    workers=workers,
                    jobs=0,
                    tasks=0,
                    shuffle_written=0,
                    shuffle_read=0,
                )
            )
        return result

    def add_events(self, directory):
        lookup = {row["group"]: row for series in self.rows.values() for row in series}
        for path in Path(directory).glob("local-*"):
            stages = {}
            with path.open() as f:
                for line in f:
                    event = json.loads(line)
                    if event["Event"] == "SparkListenerJobStart":
                        group = (event.get("Properties") or {}).get("spark.jobGroup.id")
                        if group in lookup:
                            lookup[group]["jobs"] += 1
                            for stage in event["Stage IDs"]:
                                stages[stage] = lookup[group]
                    if (
                        event["Event"] == "SparkListenerTaskEnd"
                        and event["Stage ID"] in stages
                    ):
                        row = stages[event["Stage ID"]]
                        row["tasks"] += 1
                        metrics = event["Task Metrics"]
                        row["shuffle_written"] += metrics["Shuffle Write Metrics"][
                            "Shuffle Bytes Written"
                        ]
                        read = metrics["Shuffle Read Metrics"]
                        row["shuffle_read"] += (
                            read["Local Bytes Read"] + read["Remote Bytes Read"]
                        )

    def summarize(self):
        for name, rows in self.rows.items():
            t = median(r["seconds"] for r in rows)
            if name.startswith("spark") and not all(
                r["jobs"] and r["tasks"] for r in rows
            ):
                raise ValueError(f"missing events for {name}")
            yield name, dict(seconds=t, blocks_per_s=rows[0]["blocks"] / t, trials=rows)
