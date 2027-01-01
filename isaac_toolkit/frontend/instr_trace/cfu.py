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
"""Load CFU-Playground VexRiscv retirement CSV with static-word validation.

The pinned full+cfu+debug configuration and current firmware use RV32IM without
compressed instructions. Runtime operand values are not captured by this trace.
"""

import argparse
import json
from pathlib import Path
import re

import pandas as pd

from isaac_toolkit.generate.iss.cfu import CFUEncoder
from isaac_toolkit.session import Session
from isaac_toolkit.session.artifact import InstrTraceArtifact


def read_trace(trace, disassembly, manifest=None, chunk_size=250000):
    static = {}
    for line in disassembly.read_text().splitlines():
        match = re.match(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8})\s+([^\s]+)", line)
        if match:
            address, word, mnemonic = match.groups()
            if re.fullmatch(r"[0-9a-fA-F]{8}", mnemonic):
                continue  # objdump data symbol in an executable section
            static[int(address, 16)] = (int(word, 16), mnemonic.lower())
    if manifest and json.loads(manifest.read_text()).get("policy") == "cfu_sequence":
        from isaac_toolkit.generate.hardware.cfu_sequence import physical_instructions

        entries = physical_instructions(manifest)
    else:
        entries = CFUEncoder(manifest, allow_new=False).data["instructions"] if manifest else {}
    names = {}
    for address, (word, mnemonic) in static.items():
        if word & 0x7F == 0x0B:
            matches = [key for key, entry in entries.items() if word & entry["mask"] == entry["code"]]
            if len(matches) != 1:
                raise ValueError(f"Unmapped custom instruction at 0x{address:x}")
            mnemonic = entries[matches[0]].get("trace_name", matches[0].split(".")[-1]).lower()
        names[address] = mnemonic
    phase_ids = {entry["function_id"]: entry for entry in entries.values() if "phase" in entry}
    prepared_operation = None
    parts, previous_cycle = [], -1
    for frame in pd.read_csv(trace, chunksize=chunk_size):
        if list(frame.columns) != ["cycle", "pc", "bytecode"]:
            raise ValueError("Unexpected VexRiscv trace columns")
        for column in ("pc", "bytecode"):
            frame[column] = frame[column].map(lambda value: int(value, 16))
        if frame.empty:
            continue
        if frame["cycle"].iloc[0] <= previous_cycle or (frame["cycle"].diff().dropna() <= 0).any():
            raise ValueError("Retirement cycles must strictly increase")
        previous_cycle = int(frame["cycle"].iloc[-1])
        expected = frame["pc"].map({address: value[0] for address, value in static.items()})
        if expected.isna().any() or (frame["bytecode"] != expected).any():
            raise ValueError("Retirement word/PC differs from firmware disassembly")
        if ((frame["bytecode"] & 3) != 3).any():
            raise ValueError("Compressed retirement trace is not supported")
        if phase_ids:
            for word in frame.loc[(frame["bytecode"] & 0x7F) == 0x0B, "bytecode"]:
                phase = phase_ids[((word >> 25) << 3) | ((word >> 12) & 7)]
                if phase["phase"] == "prepare":
                    prepared_operation = phase["logical_operation"]
                else:
                    if prepared_operation != phase["logical_operation"]:
                        raise ValueError("Sequence trace executes without matching preparation")
                    prepared_operation = None
        frame["instr"] = frame["pc"].map(names)
        frame["size"] = 4
        parts.append(frame)
    if not parts:
        raise ValueError("Empty retirement trace")
    result = pd.concat(parts, ignore_index=True)
    for column in ("pc", "bytecode"):
        result[column] = pd.to_numeric(result[column], downcast="unsigned")
    for column in ("instr", "size"):
        result[column] = result[column].astype("category")
    return result


def load_instr_trace(sess, input_file, disassembly, manifest=None, force=False, start_func=None, end_func=None):
    frame = read_trace(input_file, disassembly, manifest)
    attrs = {
        "simulator": "cfu_playground_verilator",
        "cpu_arch": "rv32im",
        "cpu_variant": "full+cfu+debug",
        "operand_values": "not captured",
        "by": "isaac_toolkit.frontend.instr_trace.cfu",
    }
    if start_func:
        attrs["benchmark_start_func"] = start_func
    if end_func:
        attrs["benchmark_end_func"] = end_func
    sess.add_artifact(InstrTraceArtifact(input_file.name, frame, attrs=attrs), override=force)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--disassembly", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    session = Session.from_dir(args.session)
    frame = load_instr_trace(session, args.file, args.disassembly, args.manifest, args.force)
    session.save()
    print(f"Loaded {len(frame)} validated VexRiscv retirements")
