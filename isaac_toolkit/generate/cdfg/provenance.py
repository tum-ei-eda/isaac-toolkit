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
"""Recover final blocks from exact stage-32 origins before publishing an import."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from isaac_toolkit.logging import get_logger
from isaac_toolkit.utils.bb_identity import BBIdentityError, block_id

logger = get_logger()


def read_lineage(path):
    records = {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            name = record["function"]
            ids = [block["bb_id"] for block in record["blocks"]]
            if (record["version"], record["stage"]) != (1, 32) or name in records or len(ids) != len(set(ids)):
                raise BBIdentityError(f"Invalid or ambiguous CDFG lineage for {name}")
            records[name] = record
    if not records:
        raise BBIdentityError("Empty stage-32 provenance file")
    return records


def matching_opcodes(instructions, disassembly):
    """Check final positions against the linked ELF, including common RISC-V aliases."""
    if len(instructions) != len(disassembly):
        return False
    aliases = {
        "mv": "addi",
        "li": "addi",
        "nop": "addi",
        "j": "pseudobr",
        "ret": "pseudoret",
        "beqz": "beq",
        "bnez": "bne",
        "seqz": "sltiu",
        "snez": "sltu",
        "not": "xori",
    }
    for index, (mi, name) in enumerate(zip(instructions, disassembly)):
        if mi["position"] != index or mi["opcode"].lower() != aliases.get(name, name):
            return False
    return True


def project(instructions, nodes, edges):
    """Construct a DFG for one final path, retaining unproven operands as inputs.

    Node IDs in this routine are local indices into the returned node list.
    No operation or edge on the source CDFGs is changed.
    """
    origins = {}
    for key, props in nodes.items():
        oid = props.get("origin_id")
        if not oid or props["op_type"] in ("input", "constant", "label"):
            continue
        if oid in origins:
            raise BBIdentityError(f"Ambiguous stage-32 instruction origin {oid}")
        origins[oid] = key

    counts = Counter(mi["origin"] for mi in instructions)
    selected = {}
    projected = []
    for mi in instructions:
        oid = mi["origin"]
        if not oid or counts[oid] != 1 or not mi["compatible"] or mi["opcode"] != mi["origin_opcode"]:
            continue
        if oid not in origins:
            continue
        props = nodes[origins[oid]]
        if (props["bb_id"], props["name"]) != (mi["origin_bb"], mi["opcode"]):
            raise BBIdentityError(f"Instruction origin {oid} disagrees with stage-32 export")
        selected[oid] = len(projected)
        projected.append(dict(props, origin_bb_id=props["bb_id"], final_position=mi["position"]))

    incoming = defaultdict(list)
    for src, dst, edge in edges:
        incoming[dst].append((src, edge))

    external = {}
    links = []
    for mi in instructions:
        oid = mi["origin"]
        if oid not in selected:
            continue
        dst = selected[oid]
        proven = {link["operand"]: link["origin"] for link in mi["links"]}
        for key, edge in incoming[origins[oid]]:
            props = nodes[key]
            parent = proven.get(edge["op_idx"])
            if parent in selected:
                src = selected[parent]
                # The local input proxy printed by LLVM must describe the
                # same definition as the verified reaching SSA instruction.
                if src >= dst or props["inst"] != projected[src]["inst"]:
                    raise BBIdentityError(f"Inconsistent CDFG operand for origin {oid}")
            else:
                # A non-surviving operation is a boundary, never a shortcut
                # through a PHI or through another arm of the branch.
                if key not in external:
                    external[key] = len(projected)
                    operand = dict(props)
                    operand.pop("origin_id", None)
                    if operand["op_type"] not in ("label", "constant"):
                        operand["op_type"] = "input"
                    projected.append(operand)
                src = external[key]
            links.append((src, dst, edge))

    producers = {src for src, _, _ in links}
    for idx in selected.values():
        if idx not in producers:
            projected[idx]["op_type"] = "output"
    return projected, links


def load_graph(db, scope):
    nodes = {
        row["key"]: row["props"]
        for row in db.run(
            """MATCH (i:INSTR) WHERE i.session=$session AND i.stage=32
               AND i.module_name=$module AND i.func_name=$func
               RETURN id(i) AS key, properties(i) AS props""",
            **scope,
        )
    }
    edges = [
        (r["src"], r["dst"], r["props"])
        for r in db.run(
            """MATCH (i:INSTR)-[e:DFG]->(j:INSTR) WHERE i.session=$session AND i.stage=32
               AND i.module_name=$module AND i.func_name=$func
               RETURN id(i) AS src, id(j) AS dst, properties(e) AS props""",
            **scope,
        )
    ]
    if any(dst not in nodes for _, dst, _ in edges):
        raise BBIdentityError("Stage-32 dependency crosses compilation scope")
    return nodes, edges


def store_projection(db, scope, bid, nodes, edges):
    # Projected names have a separate namespace from LLVM's mutable MIR numbering.
    name = f"%projected.{bid}"
    common = dict(
        session=scope["session"],
        module_name=scope["module"],
        func_name=scope["func"],
        stage=32,
        bb_id=bid,
        projected=True,
    )
    bb = dict(
        common,
        name=name,
        bb_identity_version=1,
        bb_clone_id=0,
        kind="basicblock",
        origin_blocks=sorted({n["origin_bb_id"] for n in nodes if "origin_bb_id" in n}),
    )
    with db.begin_transaction() as tx:
        tx.run("CREATE (b:BB) SET b = $props", props=bb).consume()
        ids = []
        for props in nodes:
            row = tx.run(
                "CREATE (n:INSTR) SET n = $props RETURN id(n) AS key", props=dict(props, **common, basic_block=name)
            ).single()
            ids.append(row["key"])
        for src, dst, props in edges:
            tx.run(
                """MATCH (s:INSTR), (d:INSTR) WHERE id(s)=$src AND id(d)=$dst
                      CREATE (s)-[e:DFG]->(d) SET e = $props""",
                src=ids[src],
                dst=ids[dst],
                props=props,
            ).consume()


def recover_blocks(driver, staging, module, source, inventory, records, choices, elf, disass):
    """Only materialize missing selected blocks proven by the same compilation."""
    native = {(r["func"], r["bb_id"]) for r in inventory if r["stage"] == 32}
    recovered = set()
    with driver.session() as db:
        for func, group in choices.groupby("func_name"):
            graph = None
            scope = dict(session=staging, module=module, func=func)
            for choice in group.to_dict("records"):
                if str(Path(choice["file"]).resolve()) != source:
                    continue
                bid = block_id(choice["bb_name"], choice.get("bb_id"))
                if (func, bid) in recovered:
                    raise BBIdentityError(f"Duplicate selected block for {func} ID {bid}")
                if (func, bid) in native or func not in records:
                    continue
                record = records[func]
                initial = {e["bb_id"] for e in record["events"] if e.get("pass") == "stage32"}
                if not initial or initial != {i for f, i in native if f == func}:
                    raise BBIdentityError(f"Stage-32 inventory disagrees with LLVM provenance for {func}")
                final = next((b for b in record["blocks"] if b["bb_id"] == bid), None)
                if final is None:
                    continue
                rows = elf[(elf.func_name == func) & (elf.bb_name == choice["bb_name"])]
                if len(rows) != 1:
                    raise BBIdentityError(f"Expected a unique ELF block for {func} ID {bid}")
                start, end = rows.iloc[0].pcs
                ops = disass[(disass.pc >= start) & (disass.pc < end)].sort_values("pc").instr.tolist()
                instructions = final["instructions"]
                if len(ops) != choice["num_instrs"] or not matching_opcodes(instructions, ops):
                    raise BBIdentityError(f"Cannot align LLVM and linked ELF instructions for {func} ID {bid}")
                if graph is None:
                    graph = load_graph(db, scope)
                nodes, links = project(instructions, *graph)
                if not nodes:
                    raise BBIdentityError(f"No compatible stage-32 origins for {func} ID {bid}")
                store_projection(db, scope, bid, nodes, links)
                recovered.add((func, bid))
                origins = [n["origin_bb_id"] for n in nodes if "origin_bb_id" in n]
                logger.info(
                    "Recovered %s %%bb.%d from fixed IDs %s (%d/%d instructions)",
                    func,
                    bid,
                    sorted(set(origins)),
                    len(origins),
                    len(ops),
                )
