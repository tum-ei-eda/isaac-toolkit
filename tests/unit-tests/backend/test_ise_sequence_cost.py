"""Prevent one-instruction benefit estimates and instruction/runtime conflation."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from isaac_toolkit.eval.ise.cost import execution_cost, instructions_per_invocation, logical_histogram
from isaac_toolkit.utils.annotate_per_instr_metrics import annotate_per_instr_metrics
from isaac_toolkit.utils.annotate_sequence_measurements import annotate
from isaac_toolkit.utils.annotate_util_score import annotate_util_score
from isaac_toolkit.utils.analyze_encoding import collect_weights


def props():
    return {"InstrName": "F", "EncodingPolicy": "cfu_sequence", "#Instrs": 4}


def test_two_instructions_are_charged():
    assert instructions_per_invocation({}) == 1
    assert execution_cost(props())["instruction_savings_per_invocation"] == 2
    with pytest.raises(ValueError):
        instructions_per_invocation({**props(), "InstructionsPerInvocation": 1})
    zero = execution_cost({**props(), "#Instrs": 2})
    assert zero["instruction_savings_per_invocation"] == 0
    assert collect_weights({"candidates": [{"properties": props()}]})[0] == 2 / 1024


def test_phase_histogram_charges_all_preparation():
    names = pd.DataFrame([{"instr_lower": "f", "instructions_per_invocation": 2}])
    histogram = pd.DataFrame({"instr": ["f", "f.prepare", "add"], "count": [10, 12, 100]})
    row = logical_histogram(names, histogram).iloc[0]
    assert row["count"] == 10 and row["emitted_instruction_count"] == 22
    assert row["count"] * 4 - row["emitted_instruction_count"] == 18
    with pytest.raises(ValueError, match="Missing preparation"):
        logical_histogram(names, histogram[histogram["instr"] != "f.prepare"])
    legacy = logical_histogram(pd.DataFrame([{"instr_lower": "f"}]), histogram).iloc[0]
    assert legacy["emitted_instruction_count"] == 10


def test_instruction_counts_are_not_runtime(tmp_path):
    index = tmp_path / "index.yml"
    out = tmp_path / "out.yml"
    report = tmp_path / "report.csv"
    index.write_text(
        yaml.safe_dump({"candidates": [{"properties": props(), "metrics": {"runtime_reduction_rel": 0.9}}]})
    )
    pd.DataFrame({"Run Instructions (rel.)": [1, 0.8]}).to_csv(report, index=False)
    annotate_per_instr_metrics(index, report, output=out)
    metrics = yaml.safe_load(out.read_text())["candidates"][0]["metrics"]
    assert metrics["instruction_reduction_rel"] == pytest.approx(0.2)
    assert "runtime_reduction_rel" not in metrics
    assert metrics["runtime_metric_basis"] == "unavailable_without_cycles"
    pd.DataFrame({"Run Instructions (rel.)": [1, 0.8], "Run Cycles (rel.)": [1, 1.1]}).to_csv(report, index=False)
    annotate_per_instr_metrics(index, report, output=out)
    metrics = yaml.safe_load(out.read_text())["candidates"][0]["metrics"]
    assert metrics["runtime_reduction_rel"] == pytest.approx(-0.1)
    assert metrics["instructions_per_invocation"] == 2


def test_stale_util_scores_rejected(tmp_path):
    index = tmp_path / "index.yml"
    csv = tmp_path / "score.csv"
    out = tmp_path / "out.yml"
    index.write_text(yaml.safe_dump({"candidates": [{"properties": props()}]}))
    pd.DataFrame({"instr": ["F"], "util_score": [0.4]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="both emitted"):
        annotate_util_score(index, csv, output=out)
    pd.DataFrame({"instr": ["F"], "util_score": [0.2], "instructions_per_invocation": [2]}).to_csv(csv, index=False)
    annotate_util_score(index, csv, output=out)
    assert yaml.safe_load(out.read_text())["candidates"][0]["metrics"]["util_score"] == 0.2


def test_set_measurements_not_attributed_to_each_candidate(tmp_path):
    index = tmp_path / "index.yml"
    data = tmp_path / "results.json"
    out = tmp_path / "out.yml"
    index.write_text(
        yaml.safe_dump({"candidates": [{"properties": props()}, {"properties": {**props(), "InstrName": "G"}}]})
    )
    data.write_text(
        json.dumps(
            [
                {"variant": "baseline", "cycles": 100, "instructions": 100, "validation": True, "operations": []},
                {"variant": "F", "cycles": 90, "instructions": 95, "validation": True, "operations": ["F"]},
                {"variant": "combined", "cycles": 60, "instructions": 80, "validation": True, "operations": ["F", "G"]},
            ]
        )
    )
    result = annotate(index, data, out)
    f, g = [c["metrics"] for c in result["candidates"]]
    assert f["measured_runtime_reduction_rel"] == pytest.approx(0.1)
    assert "measured_runtime_reduction_rel" not in g
    assert g["sequence_program_measurements"][0]["runtime_reduction_rel"] == pytest.approx(0.4)
    assert g["sequence_program_measurements"][0]["measurement_scope"] == "program_candidate_set"


@pytest.mark.parametrize("fused,savings,relative", [(4, 2, 0.4), (2, 0, 0), (1, -1, -0.5)])
def test_full_utilization_report_counts_physical_pair(fused, savings, relative):
    from isaac_toolkit.eval.ise.util import check_util
    from isaac_toolkit.session.artifact import TableArtifact, InstrTraceArtifact

    names = pd.DataFrame(
        [{"instr": "F", "instr_lower": "f", "num_fused_instrs": fused, "instructions_per_invocation": 2}]
    )
    trace = pd.DataFrame({"pc": [0, 4, 8], "instr": ["f.prepare", "f", "add"]})
    hist = pd.DataFrame({"instr": ["f.prepare", "f", "add"], "count": [1, 1, 1]})
    artifacts = [
        TableArtifact(name, frame, attrs={})
        for name, frame in [
            ("ise_instrs", names),
            ("disass_instrs_hist", hist),
            ("instrs_hist", hist),
            ("disass", trace),
            ("func2pc", pd.DataFrame([{"func": "test", "pc_range": (0, 8)}])),
        ]
    ]
    artifacts.append(InstrTraceArtifact("trace", trace, attrs={}))
    sess = SimpleNamespace(artifacts=artifacts, add_artifact=lambda artifact, **kwargs: artifacts.append(artifact))
    check_util(sess)
    reports = {a.name: a.df for a in artifacts}
    for name in ["static_counts_custom", "dynamic_counts_custom"]:
        row = reports[name].query('instr == "F"').iloc[0]
        assert row["count"] == 1 and row["emitted_instruction_count"] == 2
        assert row["estimated_reduction"] == savings
        assert row["estimated_reduction_rel"] == pytest.approx(relative)
    assert reports["dynamic_counts_custom_per_func"]["f.prepare"].iloc[0] == 1


def test_aggregation_preserves_nonadditive_cost(tmp_path):
    from isaac_toolkit.utils.agg_util_scores import agg_util_scores
    from isaac_toolkit.utils.agg_counts import calc_agg_counts

    frame = pd.DataFrame(
        {
            "instr": ["F"],
            "util_score": [0.1],
            "dynamic_util_score": [0.1],
            "estimated_reduction_rel": [0.1],
            "instructions_per_invocation": [2],
        }
    )
    csvs = []
    pickles = []
    for i in range(2):
        csv = tmp_path / f"{i}.csv"
        pkl = tmp_path / f"{i}.pkl"
        frame.to_csv(csv, index=False)
        frame.to_pickle(pkl)
        csvs.append(csv)
        pickles.append(pkl)
    for function, paths, name in [(agg_util_scores, csvs, "util"), (calc_agg_counts, pickles, "count")]:
        out = tmp_path / (name + ".csv")
        function(paths, output=out)
        result = pd.read_csv(out).iloc[0]
        assert result["instructions_per_invocation"] == 2
        assert result["estimated_reduction_rel"] == pytest.approx(0.2)


def test_sequence_trace_retains_preparation_phase(tmp_path):
    from isaac_toolkit.frontend.instr_trace.cfu import read_trace

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": 1,
                "policy": "cfu_sequence",
                "opcode": 11,
                "xlen": 32,
                "operations": {
                    "XIsaac.F": {
                        "inputs": ["a", "b", "c"],
                        "output": "rd",
                        "source_sha256": "a" * 64,
                        "tree_sha256": "b" * 64,
                        "prepare_id": 0,
                        "execute_id": 1,
                    }
                },
            }
        )
    )
    dump = tmp_path / "firmware.dump"
    dump.write_text(
        "Disassembly of section .text:\n"
        " 0:\t00b5000b          \t.insn\t4, 0x00b5000b\n"
        " 4:\t0005150b          \t.insn\t4, 0x0005150b\n"
        " 8:\te40ecf0b 9309ff9d 0a00ae27 7d079eb1     ........\n"
    )
    trace = tmp_path / "trace.csv"
    trace.write_text("cycle,pc,bytecode\n1,0x0,0x00b5000b\n3,0x4,0x0005150b\n")
    frame = read_trace(trace, dump, manifest)
    assert frame.instr.tolist() == ["f.prepare", "f"]
    trace.write_text("cycle,pc,bytecode\n1,0x4,0x0005150b\n")
    with pytest.raises(ValueError, match="without matching preparation"):
        read_trace(trace, dump, manifest)


def test_selection_encoding_cost_is_linear_and_stale_scores_rejected(tmp_path):
    from isaac_toolkit.utils.annotate_score import annotate_score

    index = tmp_path / "index.yml"
    out = tmp_path / "out.yml"
    data = {
        "candidates": [
            {"properties": {"InstrName": "single"}, "metrics": {"util_score": 0.1, "enc_weight": 1 / 1024}},
            {
                "properties": props(),
                "metrics": {
                    "util_score": 0.1,
                    "enc_weight": 2 / 1024,
                    "instructions_per_invocation": 2,
                    "util_metric_basis": "instruction_count_estimate",
                },
            },
        ]
    }
    index.write_text(yaml.safe_dump(data))
    annotate_score(index, output=out)
    first, second = yaml.safe_load(out.read_text())["candidates"]
    assert second["metrics"]["score"] == first["metrics"]["score"] / 2
    data["candidates"][1]["metrics"].pop("util_metric_basis")
    index.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="both instructions"):
        annotate_score(index, output=out)
