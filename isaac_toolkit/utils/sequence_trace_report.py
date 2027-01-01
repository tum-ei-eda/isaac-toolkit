"""Produce normal ISAAC count/score annotations from a validated physical sequence trace."""

import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml
from elftools.elf.elffile import ELFFile

from isaac_toolkit.frontend.instr_trace.cfu import read_trace
from isaac_toolkit.generate.hardware.cfu_sequence import physical_instructions
from isaac_toolkit.eval.ise.util import check_util
from isaac_toolkit.session.artifact import TableArtifact, InstrTraceArtifact
from isaac_toolkit.utils.annotate_counts import annotate_counts
from isaac_toolkit.utils.annotate_util_score import annotate_util_score
from isaac_toolkit.utils.annotate_score import annotate_score
from isaac_toolkit.utils.analyze_encoding import collect_weights


def report(index, trace, disassembly, manifest, elf, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = read_trace(Path(trace), Path(disassembly), Path(manifest))
    by_id = {entry["function_id"]: entry for entry in physical_instructions(manifest).values()}
    static = []
    for line in Path(disassembly).read_text().splitlines():
        match = re.match(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})[ ]*\t(\S+)", line)
        if match:
            pc, word, name = match.groups()
            word = int(word, 16)
            if word & 127 == 11:
                name = by_id[((word >> 25) << 3) | ((word >> 12) & 7)]["trace_name"].lower()
            static.append({"pc": int(pc, 16), "instr": name})
    disass = pd.DataFrame(static)
    with Path(elf).open("rb") as handle:
        symbols = ELFFile(handle).get_section_by_name(".symtab")
        ranges = [
            {"func": symbol.name, "pc_range": (symbol["st_value"], symbol["st_value"] + symbol["st_size"] - 1)}
            for symbol in symbols.iter_symbols()
            if symbol["st_info"]["type"] == "STT_FUNC" and symbol["st_size"] > 0
        ]
    data = yaml.safe_load(Path(index).read_text())
    names = pd.DataFrame(
        [
            {
                "instr": c["properties"]["InstrName"],
                "instr_lower": c["properties"]["InstrName"].lower(),
                "num_fused_instrs": c["properties"]["#Instrs"],
                "instructions_per_invocation": 2,
            }
            for c in data["candidates"]
        ]
    )
    tables = [
        ("ise_instrs", names),
        ("disass_instrs_hist", disass["instr"].value_counts().rename_axis("instr").reset_index(name="count")),
        ("instrs_hist", frame["instr"].value_counts().rename_axis("instr").reset_index(name="count")),
        ("func2pc", pd.DataFrame(ranges)),
        ("disass", disass),
    ]
    artifacts = [TableArtifact(name, table, attrs={}) for name, table in tables]
    artifacts.append(InstrTraceArtifact("trace", frame, attrs={}))
    session = SimpleNamespace(artifacts=artifacts, add_artifact=lambda artifact, **kwargs: artifacts.append(artifact))
    check_util(session)
    for artifact in artifacts:
        if artifact.name in (
            "static_counts_custom",
            "dynamic_counts_custom",
            "ise_util",
            "dynamic_counts_custom_per_func",
            "static_counts_custom_per_func",
        ):
            artifact.df.to_csv(output / (artifact.name + ".csv"), index=False)
    counts = next(a.df for a in artifacts if a.name == "dynamic_counts_custom")
    static_counts = next(a.df for a in artifacts if a.name == "static_counts_custom")
    scores = counts[["instr", "instructions_per_invocation", "estimated_reduction_rel"]].merge(
        static_counts[["instr", "estimated_reduction_rel"]], on="instr", suffixes=("_dynamic", "_static")
    )
    scores = scores[scores["instr"].notna()].copy()
    scores["dynamic_util_score"] = scores["estimated_reduction_rel_dynamic"]
    scores["static_util_score"] = scores["estimated_reduction_rel_static"]
    scores["util_score"] = scores["dynamic_util_score"] + scores["static_util_score"]
    scores.to_csv(output / "util_score.csv", index=False)
    annotate_counts(index, output / "dynamic_counts_custom.csv", output=output / "count_index.yml")
    annotate_util_score(output / "count_index.yml", output / "util_score.csv", output=output / "util_index.yml")
    data = yaml.safe_load((output / "util_index.yml").read_text())
    _, weights, _, _, _ = collect_weights(data)
    for candidate in data["candidates"]:
        candidate["metrics"]["enc_weight"] = weights[candidate["properties"]["InstrName"]]
    (output / "util_index.yml").write_text(yaml.safe_dump(data))
    annotate_score(output / "util_index.yml", output=output / "selection_index.yml")
    return output / "selection_index.yml"
