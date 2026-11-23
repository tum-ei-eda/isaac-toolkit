#
# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
#
# This file is part of ISAAC Toolkit.
# See https://github.com/tum-ei-eda/isaac-toolkit.git for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Conservative, report-driven eligibility for instruction-boundary CFU pipelines.

This adapter recognizes Vivado post-route timing summaries for the generated
``Cfu/opN`` datapaths. It is a heuristic over reported paths, not an Fmax or
program-speedup estimator. Unsupported or incomplete evidence fails closed.
"""
import hashlib
import math
from pathlib import Path
import re


CELL = re.compile(r"^\s+\S+\s+(LUT[1-6]|CARRY[48]|DSP48E[12]|MUXF[789])\b")


def analyze_vivado_timing(report, minimum_slack_ns=0.0, critical_window_ns=0.05,
                          clock_group="main_crg_clkout0", cfu_instance="Cfu"):
    """Try stages only for a pressured CFU datapath, without co-critical blockers.

    CFU endpoint/net names alone do not count: the data section must contain a
    combinational cell in a generated opN hierarchy. Launch/capture clock paths,
    fixed max-delay exceptions, hold paths, and control-only paths do not count.
    """
    for value in (minimum_slack_ns, critical_window_ns):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Slack margin and critical window must be finite and nonnegative")
    if not clock_group or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_/]*", cfu_instance):
        raise ValueError("Expected a clock group and a literal CFU instance hierarchy")
    report = Path(report)
    raw = report.read_bytes()
    text = raw.decode()
    result = {"schema": 1, "try_pipeline": False, "reason": "unsupported_report",
              "report_sha256": hashlib.sha256(raw).hexdigest(),
              "minimum_slack_ns": minimum_slack_ns, "critical_window_ns": critical_window_ns,
              "clock_group": clock_group, "cfu_instance": cfu_instance,
              "scope": "reported post-route paths only; no runtime or Fmax inference", "paths": []}
    if not re.search(r"Design State\s*:\s*(?:.*postRoute|Routed)\b", text, re.IGNORECASE):
        return result
    checks = {name: int(count) for name, count in re.findall(
        r"^\d+\. checking (\w+) \((\d+)\)", text, re.MULTILINE)}
    result["timing_checks"] = checks
    if any(checks.get(name) != 0 for name in
           ("no_clock", "unconstrained_internal_endpoints", "loops", "latch_loops")):
        result["reason"] = "incomplete_internal_timing_coverage"
        return result
    summary = re.search(r"WNS\(ns\)[^\n]*\n[^\n]*\n\s*([^\n]+)", text)
    try:
        fields = summary[1].split()
        wns, whs, wpws = float(fields[0]), float(fields[4]), float(fields[8])
        if not all(math.isfinite(v) for v in (wns, whs, wpws)):
            raise ValueError("Non-finite slack")
    except (TypeError, IndexError, ValueError):
        result["reason"] = "missing_timing_summary"
        return result
    result.update(wns_ns=wns, whs_ns=whs, wpws_ns=wpws,
                  all_constraints_met="All user specified timing constraints are met." in text)
    if whs < 0:
        result["reason"] = "hold_violation"
        return result
    if wpws < 0:
        result["reason"] = "pulse_width_violation"
        return result
    instance = re.compile(r"(?:^|[\s/])" + re.escape(cfu_instance) + r"/op\d+[./]")
    for block in re.split(r"(?=^Slack \()", text, flags=re.MULTILINE)[1:]:
        if not re.search(r"Path Type:\s*Setup", block) or re.search(r"(?:Max|Min)Delay Path", block):
            continue
        matches = [re.search(pattern, block, re.MULTILINE) for pattern in (
            r"^Slack \([^)]*\)\s*:\s*([-0-9.]+)ns", r"^  Source:\s*(.+)",
            r"^  Destination:\s*(.+)", r"^  Path Group:\s*(\S+)")]
        if not all(matches):
            result["reason"] = "incomplete_path_evidence"
            return result
        slack, source, destination, group = [m[1].strip() for m in matches]
        try:
            slack = float(slack)
            if not math.isfinite(slack):
                raise ValueError("Non-finite path slack")
        except ValueError:
            result["reason"] = "incomplete_path_evidence"
            return result
        sections = re.split(r"^[ \t]+-{5,}(?:[ \t]+-{3,})*[ \t]*$", block, flags=re.MULTILINE)
        if len(sections) < 4:
            result["reason"] = "incomplete_path_evidence"
            return result
        # Vivado prints launch clock, then the data path, then capture clock.
        lines = sections[2].splitlines()
        cells = []
        for number, line in enumerate(lines):
            cell = CELL.match(line)
            if cell:
                resource = line
                if (not re.search(r"\s[rf]\s+\S+", line) and number+1 < len(lines)
                        and re.match(r"^\s+[-+]?\d", lines[number+1])):
                    resource += " " + lines[number+1]
                if instance.search(resource):
                    cells.append({"type": cell[1], "resource": resource.strip()})
        result["paths"].append({"slack_ns": slack, "source": source,
                                "destination": destination, "clock_group": group,
                                "cfu_datapath": bool(cells), "cfu_cells": cells})
    if not result["paths"] or not any(p["clock_group"] == clock_group for p in result["paths"]):
        result["reason"] = "no_functional_setup_paths"
        return result
    worst = min(p["slack_ns"] for p in result["paths"])
    result["worst_functional_slack_ns"] = worst
    critical = [p for p in result["paths"] if p["slack_ns"] <= worst + critical_window_ns]
    result["critical_path_count"] = len(critical)
    if worst >= minimum_slack_ns:
        result["reason"] = "timing_margin_already_met"
    elif wns < 0 and wns < worst - critical_window_ns:
        result["reason"] = "unrelated_or_unreported_constraint_violation"
    elif not any(p["cfu_datapath"] and p["clock_group"] == clock_group for p in critical):
        result["reason"] = "critical_path_outside_cfu_datapath"
    elif any(not p["cfu_datapath"] or p["clock_group"] != clock_group for p in critical):
        result["reason"] = "mixed_critical_paths"
    elif any((not p["cfu_datapath"] or p["clock_group"] != clock_group)
             and p["slack_ns"] < minimum_slack_ns for p in result["paths"]):
        result["reason"] = "non_cfu_path_below_target_margin"
    else:
        result.update(try_pipeline=True, reason="critical_cfu_datapath_under_timing_pressure")
    return result


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-slack-ns", type=float, default=0.0)
    parser.add_argument("--critical-window-ns", type=float, default=0.05)
    parser.add_argument("--clock-group", default="main_crg_clkout0")
    parser.add_argument("--cfu-instance", default="Cfu")
    args = parser.parse_args()
    decision = analyze_vivado_timing(args.report, args.minimum_slack_ns, args.critical_window_ns,
                                     args.clock_group, args.cfu_instance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps({key: decision[key] for key in ("try_pipeline", "reason")}, indent=2))
