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
"""Lower pure RV32 candidate trees to a CFU-Playground SystemVerilog module.

The first lowering supports integer arithmetic/logic and shifts. Unsupported
operations fail the export; this is not a replacement for a scheduling HLS tool.
Candidate pickle files must come from the trusted local generation flow.
"""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import re

import yaml

from isaac_toolkit.generate.iss.cfu import CFUEncoder, validate_candidate
from tool.gen.tree_utils import Assignment, Cast, Constant, Declaration, Operation, Ref, Register, Statements


def dtype(text):
    match = re.fullmatch(r"(unsigned|signed)(?:<(\d+)>)?", text)
    if not match:
        raise ValueError(f"Unsupported integer type: {text}")
    width = int(match[2] or 32)
    if not 1 <= width <= 64:
        raise ValueError(f"Unsupported integer width: {width}")
    return width, match[1] == "signed"


class Datapath:
    def __init__(self, mapping, input_signals=None):
        self.mapping = mapping
        self.input_signals = (
            input_signals
            if input_signals is not None
            else {
                mapping[field]: f"cmd_payload_inputs_{port}"
                for port, field in enumerate(("rs1", "rs2"))
                if mapping[field] is not None
            }
        )
        self.names = {}
        self.lines = []
        self.result = None

    def wire(self, expression, type_name):
        width, signed = dtype(type_name)
        name = f"v{len(self.lines)}"
        self.lines.append(f"  wire {'signed ' if signed else ''}[{width-1}:0] {name} = {expression};")
        return name

    def expression(self, node):
        if isinstance(node, Ref):
            if node.name not in self.names:
                raise ValueError(f"Undefined reference: {node.name}")
            return self.names[node.name]
        if isinstance(node, Constant):
            if type(node.value) is not int:
                raise ValueError("CFU requires integer constants")
            return self.wire(str(node.value), node.out_types[0])
        if isinstance(node, Register):
            if node.reg_class != "gpr" or len(node.children) != 1 or not isinstance(node.children[0], Ref):
                raise ValueError("Unsupported register read")
            operand = node.children[0].name
            if operand in self.input_signals:
                return self.input_signals[operand]
            raise ValueError(f"Register is not a mapped CFU input: {operand}")
        if isinstance(node, Cast):
            value = self.expression(node.children[0])
            # The wire assignment extends according to the source signedness,
            # then truncates to the explicit destination width.
            return self.wire(value, node.to)
        if isinstance(node, Operation):
            if len(node.children) != 2:
                raise ValueError(f"Unsupported operation arity: {node.name}")
            lhs, rhs = [self.expression(child) for child in node.children]
            binary = {
                "ADD": "+",
                "ADDI": "+",
                "SUB": "-",
                "MUL": "*",
                "AND": "&",
                "ANDI": "&",
                "OR": "|",
                "ORI": "|",
                "XOR": "^",
                "XORI": "^",
            }
            if node.name in binary:
                value = f"({lhs} {binary[node.name]} {rhs})"
            elif node.name in ("SLL", "SLLI", "SRL", "SRLI", "SRA", "SRAI"):
                # These are RV32 instruction operations, not generic LLVM shifts.
                operator = "<<" if node.name.startswith("SLL") else ">>"
                if node.name.startswith("SRA"):
                    lhs, operator = f"$signed(32'({lhs}))", ">>>"
                else:
                    lhs = f"$unsigned(32'({lhs}))"
                value = f"({lhs} {operator} ({rhs} & 32'd31))"
            else:
                raise ValueError(f"Unsupported CFU RTL operation: {node.name}")
            return self.wire(value, node.out_types[0])
        raise ValueError(f"Unsupported CFU expression: {type(node).__name__}")

    def lower(self, tree):
        if not isinstance(tree, Statements):
            raise ValueError("Expected a statement tree")
        for node in tree.children:
            if isinstance(node, Declaration):
                ref, value = node.children
                if not isinstance(ref, Ref) or ref.name in self.names:
                    raise ValueError("Invalid or duplicate declaration")
                self.names[ref.name] = self.wire(self.expression(value), node.decl_type)
            elif isinstance(node, Assignment):
                dest, value = node.children
                if (
                    self.result is not None
                    or not isinstance(dest, Register)
                    or dest.reg_class != "gpr"
                    or len(dest.children) != 1
                    or not isinstance(dest.children[0], Ref)
                    or dest.children[0].name != self.mapping["rd"]
                ):
                    raise ValueError("Expected one mapped architectural result")
                self.result = self.expression(value)
            else:
                raise ValueError(f"Unsupported CFU statement: {type(node).__name__}")
        if self.result is None:
            raise ValueError("Missing CFU result")
        return "\n".join(self.lines), self.result


# These are relative combinational costs, not clock-cycle latencies.
OPERATIONS = {
    "ADD",
    "ADDI",
    "SUB",
    "MUL",
    "AND",
    "ANDI",
    "OR",
    "ORI",
    "XOR",
    "XORI",
    "SLL",
    "SLLI",
    "SRL",
    "SRLI",
    "SRA",
    "SRAI",
}


def pipeline_settings(path):
    """Validate the explicit opt-in configuration before producing any RTL."""
    if path is None:
        return None
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or set(data) != {"pipeline"}:
        raise ValueError("Expected a pipeline configuration mapping")
    config = data["pipeline"]
    if not isinstance(config, dict) or set(config) - {"stage_budget", "default_weight", "weights"}:
        raise ValueError("Unknown pipeline configuration fields")
    config = {"default_weight": 1, "weights": {}, **config}
    for key in ("stage_budget", "default_weight"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(config["weights"], dict):
        raise ValueError("weights must be an operation-to-weight mapping")
    for operation, weight in config["weights"].items():
        if operation not in OPERATIONS or type(weight) is not int or weight < 1:
            raise ValueError(f"Invalid pipeline operation/weight: {operation}: {weight}")
    return config


class PipelineDatapath(Datapath):
    """Place cuts between instruction operations; casts/aliases carry no cost.

    Every signal records its stage and weighted arrival within that stage.
    Live values are delayed to the consumer's stage, including original inputs
    and values on shorter parallel paths. Register types preserve signedness.
    """

    def __init__(self, mapping, config, input_signals=None):
        super().__init__(mapping, input_signals)
        self.config = config
        self.signals = {f"cmd_payload_inputs_{i}": (0, 0, "unsigned<32>") for i in range(2)}
        self.signals.update({name: (0, 0, "unsigned<32>") for name in self.input_signals.values()})
        self.signal_pattern = r"\b(?:v[0-9]+|" + "|".join(re.escape(name) for name in sorted(self.signals)) + r")\b"
        self.delays = {}
        self.registers = []
        self.operation = None
        self.schedule = []

    def expression(self, node):
        previous = self.operation
        self.operation = node if isinstance(node, Operation) else None
        try:
            return super().expression(node)
        finally:
            self.operation = previous

    def delay(self, name, stage):
        source_stage, _, type_name = self.signals[name]
        for next_stage in range(source_stage + 1, stage + 1):
            key = (name, next_stage)
            if key not in self.delays:
                delayed = f"p{len(self.registers)}"
                width, signed = dtype(type_name)
                self.registers.append((delayed, name, width, signed))
                self.signals[delayed] = (next_stage, 0, type_name)
                self.delays[key] = delayed
            name = self.delays[key]
        return name

    def wire(self, expression, type_name):
        dependencies = sorted(set(re.findall(self.signal_pattern, expression)))
        stage = max((self.signals[name][0] for name in dependencies), default=0)
        arrival = max((self.signals[name][1] for name in dependencies if self.signals[name][0] == stage), default=0)
        weight = 0
        if self.operation is not None:
            weight = self.config["weights"].get(self.operation.name, self.config["default_weight"])
            if weight > self.config["stage_budget"]:
                raise ValueError(
                    f"{self.operation.name} weight {weight} exceeds stage budget; "
                    "internal operator pipelining is unsupported"
                )
            if arrival + weight > self.config["stage_budget"]:
                stage += 1
                arrival = 0
            self.schedule.append(
                {
                    "operation": self.operation.name,
                    "node_id": self.operation.node_id,
                    "stage": stage,
                    "weight": weight,
                    "arrival_weight": arrival + weight,
                }
            )
        replacements = {name: self.delay(name, stage) for name in dependencies}
        expression = re.sub(self.signal_pattern, lambda match: replacements[match[0]], expression)
        name = super().wire(expression, type_name)
        self.signals[name] = (stage, arrival + weight, type_name)
        return name

    def finish(self, last_stage):
        result = self.delay(self.result, last_stage)
        declarations, updates = [], []
        for name, source, width, signed in self.registers:
            declarations.append(f"  reg {'signed ' if signed else ''}[{width-1}:0] {name};")
            updates.append(f"    {name} <= {source};")
        # Free-running internal registers carry successive samples. The single
        # in-flight controller selects exactly the accepted sample's response.
        body = "\n".join(declarations + self.lines)
        if updates:
            body += "\n  always @(posedge clk) begin\n" + "\n".join(updates) + "\n  end"
        return body, result


def pipeline_controller(latency):
    if latency == 1:
        return None
    return f"""
  reg busy;
  reg [9:0] active_function;
  reg [{max(1, (latency - 1).bit_length()) - 1}:0] remaining;
  wire [9:0] selected_function = busy ? active_function : cmd_payload_function_id;
  assign cmd_ready = !reset && !busy && (!rsp_valid || rsp_ready);
  always @(posedge clk) begin
    if (reset) begin
      busy <= 1'b0;
      remaining <= 0;
      active_function <= 0;
      rsp_valid <= 1'b0;
      rsp_payload_outputs_0 <= 0;
    end else begin
      if (rsp_valid && rsp_ready) rsp_valid <= 1'b0;
      if (cmd_valid && cmd_ready) begin
        active_function <= cmd_payload_function_id;
        remaining <= {latency - 1};
        busy <= 1'b1;
      end else if (busy) begin
        if (remaining == 1) begin
          busy <= 1'b0;
          remaining <= 0;
          rsp_valid <= 1'b1;
          rsp_payload_outputs_0 <= selected_result;
        end else remaining <= remaining - 1'b1;
      end
    end
  end
endmodule
"""


def generate(index, manifest, output, set_name="XIsaac", pipeline_config=None):
    config = pipeline_settings(pipeline_config)
    datapaths = []
    ledger = CFUEncoder(manifest, allow_new=False).data["instructions"]
    declarations, cases, records = [], [], {}
    candidates = yaml.safe_load(index.read_text())["candidates"]
    if not candidates:
        raise ValueError("Cannot export an empty CFU")
    for number, candidate in enumerate(candidates):
        props, artifacts = candidate["properties"], candidate["artifacts"]
        validate_candidate(props)
        key = f"{set_name}.{props['InstrName']}"
        if props.get("EncodingPolicy") != "cfu" or key in records:
            raise ValueError("Invalid CFU policy or duplicate instruction")
        entry = ledger[key]
        source = Path(artifacts["cdsl"])
        normalized = "\n".join(line for line in source.read_text().splitlines() if not line.lstrip().startswith("//"))
        if hashlib.sha256(normalized.encode()).hexdigest() != entry["source_sha256"]:
            raise ValueError(f"CoreDSL differs from manifest: {key}")
        tree_path = Path(artifacts["tree"])
        with tree_path.open("rb") as handle:
            tree = pickle.load(handle)
        datapath = Datapath(entry["operands"]) if config is None else PipelineDatapath(entry["operands"], config)
        body, result = datapath.lower(tree)
        datapaths.append((key, datapath))
        declarations.append(
            f"  // {key}\n  if (1) begin : op{number}\n{body}\n" f"    assign results[{number}] = {result};\n  end"
        )
        cases.append(f"      10'd{entry['function_id']}: selected_result = results[{number}];")
        records[key] = {
            "function_id": entry["function_id"],
            "tree_sha256": hashlib.sha256(tree_path.read_bytes()).hexdigest(),
            "source_sha256": entry["source_sha256"],
        }
    latency = 1
    if config is not None:
        last_stage = max(datapath.signals[datapath.result][0] for _, datapath in datapaths)
        latency = last_stage + 1
        declarations = []
        for number, (key, datapath) in enumerate(datapaths):
            body, result = datapath.finish(last_stage)
            declarations.append(
                f"  // {key}\n  if (1) begin : op{number}\n{body}\n" f"    assign results[{number}] = {result};\n  end"
            )
            records[key]["pipeline_operations"] = datapath.schedule
            records[key]["pipeline_register_bits"] = sum(reg[2] for reg in datapath.registers)
            records[key]["response_latency_cycles"] = latency
    rtl = """// Generated ISAAC CFU: one registered response slot, pure RV32 datapaths.
`timescale 1ns/1ps
module Cfu (
  input wire cmd_valid, output wire cmd_ready,
  input wire [9:0] cmd_payload_function_id,
  input wire [31:0] cmd_payload_inputs_0, cmd_payload_inputs_1,
  output reg rsp_valid, input wire rsp_ready,
  output reg [31:0] rsp_payload_outputs_0,
  input wire reset, clk
);
"""
    rtl += f"  wire [31:0] results [0:{len(records)-1}];\n"
    rtl += "\n".join(declarations)
    rtl += "\n  reg [31:0] selected_result;\n  always @* begin\n    selected_result = 32'b0;\n    case (cmd_payload_function_id)\n"
    rtl += "\n".join(cases)
    rtl += """
      default: selected_result = 32'b0;
    endcase
  end
  assign cmd_ready = !reset && (!rsp_valid || rsp_ready);
  always @(posedge clk) begin
    if (reset) begin
      rsp_valid <= 1'b0;
      rsp_payload_outputs_0 <= 32'b0;
    end else if (cmd_ready) begin
      rsp_valid <= cmd_valid;
      if (cmd_valid) rsp_payload_outputs_0 <= selected_result;
    end
  end
endmodule
"""
    if latency > 1:
        rtl = rtl[: rtl.index("  assign cmd_ready =")] + pipeline_controller(latency)
        rtl = rtl.replace("case (cmd_payload_function_id)", "case (selected_function)")
    output.mkdir(parents=True, exist_ok=True)
    (output / "cfu.sv").write_text(rtl)
    report = {
        "instructions": records,
        "response_latency_cycles": latency,
        "response_capacity": 1,
        "unknown_function_result": 0,
        "rtl_sha256": hashlib.sha256(rtl.encode()).hexdigest(),
        "verification": "not yet verified",
    }
    if config is not None:
        report["pipeline"] = {
            **config,
            "mode": "single_in_flight",
            "initiation_interval_cycles": latency,
            "register_bits": sum(records[key]["pipeline_register_bits"] for key in records),
        }
    (output / "cfu_rtl.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set-name", default="XIsaac")
    parser.add_argument("--pipeline-config", type=Path, help="Opt-in weighted instruction-boundary pipeline YAML")
    args = parser.parse_args()
    generate(args.index, args.manifest, args.output, args.set_name, args.pipeline_config)
