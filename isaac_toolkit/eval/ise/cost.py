"""Physical instruction costs: a semantic ISE can emit multiple instructions.

Instruction savings are not cycle/runtime savings. Phase histograms include
preparation overhead; only execution counts represent complete operations.
"""

import math

import pandas as pd


def instructions_per_invocation(properties):
    expected = 2 if properties.get("EncodingPolicy") == "cfu_sequence" else 1
    value = properties.get("InstructionsPerInvocation", expected)
    if type(value) is not int or value < 1:
        raise ValueError("InstructionsPerInvocation must be a positive integer")
    if properties.get("EncodingPolicy") == "cfu_sequence" and value != 2:
        raise ValueError("Prepare/execute CFUs require two instructions per invocation")
    return value


def execution_cost(properties):
    emitted = instructions_per_invocation(properties)
    fused = properties.get("#Instrs")
    result = {"instructions_per_invocation": emitted}
    if fused is not None:
        if not isinstance(fused, (int, float)) or not math.isfinite(fused) or fused < 0:
            raise ValueError("Invalid fused instruction count")
        result.update(
            instruction_savings_per_invocation=fused - emitted,
            instruction_reduction_per_invocation_rel=1 - emitted / fused if fused else 0,
        )
    return result


def with_instruction_cost(names):
    """Legacy names tables default to one; new sequence rows carry two."""
    names = names.copy()
    if "instructions_per_invocation" not in names:
        names["instructions_per_invocation"] = 1
    costs = names["instructions_per_invocation"]
    if costs.isna().any() or (costs < 1).any() or (costs % 1 != 0).any():
        raise ValueError("Invalid emitted instruction counts in ISE table")
    return names


def logical_histogram(names, histogram, require_complete=True):
    """Fold phase counts without double-counting preparations as invocations.

    Runtime counters remain the original physical totals. Orphan preparations
    are charged too, so they cannot inflate estimated instruction savings.
    """
    rows = []
    for _, operation in with_instruction_cost(names).iterrows():
        name = operation["instr_lower"]
        execute = histogram[histogram["instr"].str.lower() == name]
        count = execute["count"].sum()
        emitted = count
        if operation["instructions_per_invocation"] == 2:
            prepare = histogram[histogram["instr"].str.lower() == name + ".prepare"]
            prep_count = prepare["count"].sum()
            if count and (not prep_count or (require_complete and prep_count < count)):
                raise ValueError(f"Missing preparation counts for sequence {name}")
            emitted += prep_count
        elif operation["instructions_per_invocation"] != 1:
            # Other sequences have no phase naming contract yet.
            raise ValueError("Unsupported instruction sequence histogram policy")
        rows.append(
            {
                "instr": name,
                "count": count,
                "emitted_instruction_count": emitted,
                "rel_count": emitted / histogram["count"].sum() if histogram["count"].sum() else 0,
            }
        )
    return pd.DataFrame(rows)
