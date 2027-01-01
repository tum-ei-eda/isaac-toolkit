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
"""Projection preserves fixed IDs, instruction positions and proved data flow."""

import json

import pytest

from isaac_toolkit.generate.cdfg.provenance import matching_opcodes, project, read_lineage
from isaac_toolkit.utils.bb_identity import BBIdentityError


def example():
    compare = dict(
        origin=600, origin_bb=71, position=0, opcode="SLTIU", origin_opcode="SLTIU", links=[], compatible=True
    )
    add = dict(
        origin=606,
        origin_bb=83,
        position=1,
        opcode="ADD",
        origin_opcode="ADD",
        links=[dict(operand=1, origin=600)],
        compatible=True,
    )
    copy = dict(origin=0, opcode="ADDI", position=2, links=[], compatible=False)
    nodes = {
        11: dict(op_type="operator", name="SLTIU", origin_id=600, bb_id=71, inst="cmp"),
        12: dict(op_type="input", name="SLTIU", bb_id=83, inst="cmp"),
        13: dict(op_type="operator", name="ADD", origin_id=606, bb_id=83, inst="add"),
        14: dict(op_type="constant", name="Const", bb_id=71, inst="2"),
    }
    edges = [(14, 11, dict(op_idx=1)), (12, 13, dict(op_idx=1))]
    return [compare, add, copy], nodes, edges


def test_joint_query_connects_only_verified_producers():
    rows, nodes, edges = example()
    projected, links = project(rows, nodes, edges)
    assert [n.get("origin_bb_id") for n in projected] == [71, 83, None]
    assert [n["op_type"] for n in projected] == ["operator", "output", "constant"]
    assert links == [(2, 0, dict(op_idx=1)), (0, 1, dict(op_idx=1))]
    assert nodes[13]["op_type"] == "operator"
    assert matching_opcodes(rows, ["sltiu", "add", "mv"])
    assert not matching_opcodes(rows, ["add", "sltiu", "mv"])
    assert not matching_opcodes(rows, ["sltiu", "add"])


def test_lost_reaching_definition_remains_external():
    rows, nodes, edges = example()
    rows[1]["links"] = []
    projected, links = project(rows, nodes, edges)
    assert projected[links[1][0]]["op_type"] == "input"
    assert not any(src == 0 and dst == 1 for src, dst, _ in links)


def test_rewritten_and_repeated_origins_are_not_guessed():
    rows, nodes, edges = example()
    rows[0]["compatible"] = False
    rows.append(dict(rows[1], position=3))
    assert project(rows, nodes, edges) == ([], [])


def test_contradictory_operand_and_duplicate_graph_identity_fail():
    rows, nodes, edges = example()
    nodes[12]["inst"] = "unrelated"
    with pytest.raises(BBIdentityError, match="operand"):
        project(rows, nodes, edges)
    nodes[15] = dict(nodes[11])
    with pytest.raises(BBIdentityError, match="Ambiguous"):
        project(rows, nodes, edges)


def test_lineage_requires_one_record_per_function(tmp_path):
    path = tmp_path / "trace.jsonl"
    record = dict(version=1, stage=32, function="f", blocks=[dict(bb_id=0)])
    path.write_text(json.dumps(record) + "\n")
    assert read_lineage(path) == {"f": record}
    path.write_text(path.read_text() * 2)
    with pytest.raises(BBIdentityError, match="ambiguous"):
        read_lineage(path)
