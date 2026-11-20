"""Annotate measured program-level sequence benefits without attributing set gains to individuals."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import yaml

from isaac_toolkit.eval.ise.cost import execution_cost


def annotate(index, measurements, output):
    data = yaml.safe_load(Path(index).read_text())
    rows = json.loads(Path(measurements).read_text())
    baselines = [row for row in rows if row["variant"] == "baseline"]
    if len(baselines) != 1:
        raise ValueError("Expected one measured baseline")
    baseline = baselines[0]
    for row in rows:
        if row.get("validation") is not True or any(
            type(row[k]) not in (int, float) or not math.isfinite(row[k]) or row[k] <= 0
            for k in ("cycles", "instructions")
        ):
            raise ValueError("Invalid measured sequence result")
        row["runtime_reduction_rel"] = 1 - row["cycles"] / baseline["cycles"]
        row["instruction_reduction_rel"] = 1 - row["instructions"] / baseline["instructions"]
        row["runtime_metric_basis"] = "cycles"
        row["measurement_scope"] = "program_candidate_set"
    data["sequence_program_measurements"] = rows
    for candidate in data["candidates"]:
        name = candidate["properties"]["InstrName"]
        metrics = candidate.setdefault("metrics", {})
        metrics.update(execution_cost(candidate["properties"]))
        metrics["sequence_program_measurements"] = [row for row in rows if name in row.get("operations", [])]
        individual = [row for row in rows if row.get("operations") == [name] and not row.get("pipeline", False)]
        if len(individual) == 1:
            row = individual[0]
            metrics["measured_runtime_reduction_rel"] = row["runtime_reduction_rel"]
            metrics["measured_instruction_reduction_rel"] = row["instruction_reduction_rel"]
            metrics["runtime_metric_basis"] = "cycles"
        # Multi-operation gains remain set-scoped, never individual selection scores.
    Path(output).write_text(yaml.safe_dump(data))
    table = Path(output).with_suffix(".measurements.csv")
    pd.DataFrame(rows).to_csv(table, index=False)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("--measurements", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    annotate(a.index, a.measurements, a.output)
