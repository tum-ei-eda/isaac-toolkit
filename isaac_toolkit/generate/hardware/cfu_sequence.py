"""Experimental explicit prepare/execute CFUs for pure three/four-input DAGs.

This is a hardware protocol target, not automatic Seal5 sequence selection.
Candidate pickle files must be trusted local generation artifacts.
"""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import re

import yaml

from isaac_toolkit.generate.hardware.cfu import Datapath, PipelineDatapath, pipeline_settings
from isaac_toolkit.generate.iss.cfu import validate_candidate

ERROR_RESULT = 0xBAD0CF00


def digest(path, source=False):
    data = Path(path).read_bytes()
    if source:
        data = "\n".join(line for line in data.decode().splitlines() if not line.lstrip().startswith("//")).encode()
    return hashlib.sha256(data).hexdigest()


def load_candidates(index, set_name):
    candidates = yaml.safe_load(Path(index).read_text())["candidates"]
    if not candidates:
        raise ValueError("Cannot export an empty sequence CFU")
    records = {}
    for candidate in candidates:
        props, artifacts = candidate["properties"], candidate["artifacts"]
        validate_candidate(props, max_inputs=4)
        from isaac_toolkit.eval.ise.cost import instructions_per_invocation

        instructions_per_invocation(props)
        inputs = [name for name, direction in zip(props["OperandNames"], props["OperandDirs"]) if direction == "IN"]
        outputs = [name for name, direction in zip(props["OperandNames"], props["OperandDirs"]) if direction == "OUT"]
        if props.get("EncodingPolicy") != "cfu_sequence" or len(inputs) not in (3, 4):
            raise ValueError("Sequence candidates require cfu_sequence policy and three or four inputs")
        name = props["InstrName"]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
            raise ValueError("Instruction name must be a C identifier")
        key = f"{set_name}.{name}"
        if key in records:
            raise ValueError(f"Duplicate sequence operation: {key}")
        records[key] = {
            "inputs": inputs,
            "output": outputs[0],
            "source_sha256": digest(artifacts["cdsl"], source=True),
            "tree_sha256": digest(artifacts["tree"]),
            "artifacts": artifacts,
            "name": name,
        }
    return records


def encoding(function_id):
    return ((function_id >> 3) << 25) | ((function_id & 7) << 12) | 0x0B


def allocate(records, manifest, allow_new):
    """Separate persistent namespace: never reinterpret an ordinary CFU ledger."""
    manifest = Path(manifest)
    if manifest.exists():
        data = json.loads(manifest.read_text())
        if (data.get("schema"), data.get("policy"), data.get("xlen"), data.get("opcode")) != (
            1,
            "cfu_sequence",
            32,
            11,
        ):
            raise ValueError("Unsupported CFU sequence manifest")
    elif allow_new:
        data = {"schema": 1, "policy": "cfu_sequence", "xlen": 32, "opcode": 11, "operations": {}}
    else:
        raise ValueError("Sequence allocation requires --allocate for a new manifest")
    used = set()
    for key, entry in data["operations"].items():
        if set(entry) != {"inputs", "output", "source_sha256", "tree_sha256", "prepare_id", "execute_id"}:
            raise ValueError(f"Malformed sequence entry: {key}")
        if not isinstance(entry["inputs"], list) or len(entry["inputs"]) not in (3, 4):
            raise ValueError(f"Invalid sequence operands: {key}")
        names = entry["inputs"] + [entry["output"]]
        if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
            raise ValueError(f"Invalid sequence operands: {key}")
        for field in ("source_sha256", "tree_sha256"):
            if not isinstance(entry[field], str) or not re.fullmatch("[0-9a-f]{64}", entry[field]):
                raise ValueError(f"Invalid sequence digest: {key}")
        for field in ("prepare_id", "execute_id"):
            value = entry[field]
            if type(value) is not int or not 0 <= value < 1024 or value in used:
                raise ValueError("Invalid or colliding sequence function IDs")
            used.add(value)
    for key, record in records.items():
        identity = {field: record[field] for field in ("inputs", "output", "source_sha256", "tree_sha256")}
        if key in data["operations"]:
            entry = data["operations"][key]
            if any(entry[field] != value for field, value in identity.items()):
                raise ValueError(f"Sequence operation changed after allocation: {key}")
        else:
            if not allow_new:
                raise ValueError(f"No sequence allocation: {key}")
            available = [value for value in range(1024) if value not in used]
            if len(available) < 2:
                raise ValueError("CFU sequence function-ID namespace exhausted")
            entry = {**identity, "prepare_id": available[0], "execute_id": available[1]}
            data["operations"][key] = entry
            used.update(available[:2])
    return data


def physical_instructions(manifest):
    entries = allocate({}, manifest, allow_new=False)["operations"]
    physical = {}
    for name, entry in entries.items():
        logical = name.rsplit(".", 1)[-1]
        for phase in ("prepare", "execute"):
            function_id = entry[phase + "_id"]
            mask = 0xFE00707F
            if phase == "prepare":
                mask |= 0x00000F80
            elif len(entry["inputs"]) == 3:
                mask |= 0x01F00000
            physical[name + "." + phase] = {
                "function_id": function_id,
                "code": encoding(function_id),
                "mask": mask,
                "trace_name": logical + (".prepare" if phase == "prepare" else ""),
                "phase": phase,
                "logical_operation": logical,
                "instructions_per_invocation": 2,
            }
    return physical


def header(records, entries):
    lines = [
        "// Generated experimental single-context CFU sequences.",
        "// Interrupt handlers and other contexts must not use this CFU.",
        "#ifndef ISAAC_CFU_SEQUENCES_H",
        "#define ISAAC_CFU_SEQUENCES_H",
        "#include <stdint.h>",
        f"#define ISAAC_CFU_SEQUENCE_ERROR UINT32_C(0x{ERROR_RESULT:08x})",
    ]
    for key, record in records.items():
        entry = entries[key]
        prefix = "isaac_cfu_seq_" + record["name"]
        prep, execute = entry["prepare_id"], entry["execute_id"]

        def instruction(fid, rd, rs1, rs2):
            return f".insn r 0x0b, {fid & 7}, {fid >> 3}, {rd}, {rs1}, {rs2}"

        lines += [
            f"#define {prefix}_PREPARE_ID {prep}",
            f"#define {prefix}_EXECUTE_ID {execute}",
            f"static inline void {prefix}_prepare(uint32_t a, uint32_t b) {{",
            f'  __asm__ volatile("{instruction(prep, "x0", "%0", "%1")}" : : "r"(a), "r"(b) : "memory");',
            "}",
            f"static inline uint32_t {prefix}_execute(uint32_t c"
            + (", uint32_t d" if len(entry["inputs"]) == 4 else "")
            + ") {",
            "  uint32_t result;",
            f'  __asm__ volatile("{instruction(execute, "%0", "%1", "%2" if len(entry["inputs"]) == 4 else "x0")}"',
            '      : "=r"(result) : "r"(c)' + (', "r"(d)' if len(entry["inputs"]) == 4 else "") + ' : "memory");',
            "  return result;",
            "}",
            f"static inline uint32_t {prefix}(uint32_t a, uint32_t b, uint32_t c"
            + (", uint32_t d" if len(entry["inputs"]) == 4 else "")
            + ") {",
            "  uint32_t result;",
            f'  __asm__ volatile("{instruction(prep, "x0", "%1", "%2")}\\n\\t"',
            f'                   "{instruction(execute, "%0", "%3", "%4" if len(entry["inputs"]) == 4 else "x0")}"',
            '      : "=&r"(result) : "r"(a), "r"(b), "r"(c)'
            + (', "r"(d)' if len(entry["inputs"]) == 4 else "")
            + ' : "memory");',
            "  return result;",
            "}",
        ]
    return "\n".join(lines + ["#endif", ""])


def generate(index, manifest, output, set_name="XIsaac", pipeline_config=None, allow_new=False):
    config = pipeline_settings(pipeline_config)
    records = load_candidates(index, set_name)
    ledger = allocate(records, manifest, allow_new)
    entries = ledger["operations"]
    datapaths = []
    for key, record in records.items():
        inputs = ["prepared_inputs_0", "prepared_inputs_1", "cmd_payload_inputs_0", "cmd_payload_inputs_1"]
        signals = dict(zip(record["inputs"], inputs))
        mapping = {"rd": record["output"]}
        dp = Datapath(mapping, signals) if config is None else PipelineDatapath(mapping, config, signals)
        with Path(record["artifacts"]["tree"]).open("rb") as handle:
            tree = pickle.load(handle)
        body, result = dp.lower(tree)
        datapaths.append((key, dp, body, result))
    last_stage = max(dp.signals[dp.result][0] for _, dp, _, _ in datapaths) if config else 0
    latency = last_stage + 1
    rtl = """// Experimental CFU sequences: one prepared slot, one operation in flight.
`timescale 1ns/1ps
module Cfu (
  input wire cmd_valid, output wire cmd_ready,
  input wire [9:0] cmd_payload_function_id,
  input wire [31:0] cmd_payload_inputs_0, cmd_payload_inputs_1,
  output reg rsp_valid, input wire rsp_ready,
  output reg [31:0] rsp_payload_outputs_0,
  input wire reset, clk
);
  reg [31:0] prepared_inputs_0, prepared_inputs_1;
  reg [9:0] prepared_tag, active_function;
  reg prepared_valid, busy;
  // Sticky simulation-visible diagnostic; reset clears it. No extra public port.
  reg protocol_error;
"""
    rtl += f"  reg [{max(1, (latency-1).bit_length())-1}:0] remaining;\n"
    rtl += f"  wire [31:0] results [0:{len(datapaths)-1}];\n"
    selectors, commands, metadata = [], [], {}
    for number, (key, dp, body, result) in enumerate(datapaths):
        if config:
            body, result = dp.finish(last_stage)
        entry = entries[key]
        prep, execute = entry["prepare_id"], entry["execute_id"]
        rtl += f"  if (1) begin : op{number}\n{body}\n    assign results[{number}] = {result};\n  end\n"
        selectors.append(f"      10'd{execute}: selected_result = results[{number}];")
        commands.append(f"""          10'd{prep}: begin
            prepared_inputs_0 <= cmd_payload_inputs_0;
            prepared_inputs_1 <= cmd_payload_inputs_1;
            prepared_tag <= 10'd{execute};
            prepared_valid <= 1'b1;
            rsp_valid <= 1'b1;
            rsp_payload_outputs_0 <= 0;
          end
          10'd{execute}: begin
            prepared_valid <= 1'b0;
            if (!prepared_valid || prepared_tag != 10'd{execute}) begin
              protocol_error <= 1'b1;
              rsp_valid <= 1'b1;
              rsp_payload_outputs_0 <= 32'h{ERROR_RESULT:08x};
            end else begin
""")
        if latency == 1:
            commands.append("              rsp_valid <= 1'b1;\n              rsp_payload_outputs_0 <= selected_result;")
        else:
            commands.append(
                f"              busy <= 1'b1;\n              active_function <= 10'd{execute};\n              remaining <= {latency-1};"
            )
        commands.append("            end\n          end")
        metadata[key] = {
            **entry,
            "prepare_code": encoding(prep),
            "execute_code": encoding(execute),
            "instructions_per_invocation": 2,
            "prepare_latency_cycles": 1,
            "execute_latency_cycles": latency,
            "execute_unused_rs2_zero": len(entry["inputs"]) == 3,
        }
        if config:
            metadata[key]["pipeline_operations"] = dp.schedule
            metadata[key]["pipeline_register_bits"] = sum(reg[2] for reg in dp.registers)
    rtl += """  reg [31:0] selected_result;
  wire [9:0] selected_function = busy ? active_function : cmd_payload_function_id;
  always @* begin
    selected_result = 0;
    case (selected_function)
"""
    rtl += "\n".join(selectors) + """
      default: selected_result = 0;
    endcase
  end
  assign cmd_ready = !reset && !busy && (!rsp_valid || rsp_ready);
  always @(posedge clk) begin
    if (reset) begin
      prepared_inputs_0 <= 0;
      prepared_inputs_1 <= 0;
      prepared_tag <= 0;
      prepared_valid <= 0;
      active_function <= 0;
      busy <= 0;
      remaining <= 0;
      protocol_error <= 0;
      rsp_valid <= 0;
      rsp_payload_outputs_0 <= 0;
    end else begin
      if (rsp_valid && rsp_ready) rsp_valid <= 0;
      if (cmd_valid && cmd_ready) begin
        case (cmd_payload_function_id)
"""
    rtl += "\n".join(commands) + """
          default: begin rsp_valid <= 1'b1; rsp_payload_outputs_0 <= 0; end
        endcase
      end else if (busy) begin
        if (remaining == 1) begin
          busy <= 0;
          remaining <= 0;
          rsp_valid <= 1'b1;
          rsp_payload_outputs_0 <= selected_result;
        end else remaining <= remaining - 1'b1;
      end
    end
  end
endmodule
"""
    # Only persist IDs after all validation and lowering succeeded.
    output, manifest = Path(output), Path(manifest)
    output.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if allow_new:
        temporary = manifest.with_suffix(manifest.suffix + ".tmp")
        temporary.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
        temporary.replace(manifest)
    (output / "cfu.sv").write_text(rtl)
    (output / "cfu_sequences.h").write_text(header(records, entries))
    (output / "cfu_sequence_manifest.json").write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    from isaac_toolkit.eval.ise.cost import execution_cost

    annotated = yaml.safe_load(Path(index).read_text())
    for candidate in annotated["candidates"]:
        candidate["properties"]["InstructionsPerInvocation"] = 2
        candidate.setdefault("metrics", {}).update(execution_cost(candidate["properties"]))
    (output / "sequence_index.yml").write_text(yaml.safe_dump(annotated))
    report = {
        "operations": metadata,
        "protocol": "prepare_execute_v1",
        "prepared_slots": 1,
        "response_capacity": 1,
        "error_result": ERROR_RESULT,
        "invalid_execute_consumes_preparation": True,
        "invalid_execute_latency_cycles": 1,
        "unknown_function_latency_cycles": 1,
        "unknown_function_result": 0,
        "pipeline": config,
        "single_context_required": True,
        "rtl_sha256": hashlib.sha256(rtl.encode()).hexdigest(),
        "verification": "not yet verified",
    }
    (output / "cfu_sequence_rtl.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set-name", default="XIsaac")
    parser.add_argument("--pipeline-config", type=Path)
    parser.add_argument("--allocate", action="store_true", help="Allow initial or additional stable ID allocation")
    args = parser.parse_args()
    generate(args.index, args.manifest, args.output, args.set_name, args.pipeline_config, args.allocate)
