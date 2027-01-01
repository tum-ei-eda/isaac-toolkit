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
"""Guard profile annotation against ELF/CDFG identity and count drift."""

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

m = importlib.import_module("isaac_toolkit.backend.memgraph.annotate_bb_weights")


def elf(*counts):
    return pd.DataFrame(
        [dict(func_name="f", bb_name=f"%bb.{i}", num_instrs=n, freq=0, rel_weight=0.0) for i, n in enumerate(counts)],
        columns=["func_name", "bb_name", "num_instrs", "freq", "rel_weight"],
    )


def graph(*counts):
    return [dict(func_name="f", bb_name=f"%bb.{i}", bb_id=i, graph_nodes=n, graph_blocks=1,
                 graph_modules=["module"], graph_stages=[32], graph_compilations=["receipt"],
                 graph_names=[f"%bb.{i}"], graph_block_ids=[i]) for i, n in enumerate(counts)]


def test_counts_are_checked_in_both_directions_with_combined_tolerance():
    report = m.compare_bb_counts(elf(100, 100, 100, 100, 100), graph(100, 115, 85, 116, 84))
    assert report.status.tolist() == ["exact", "tolerated", "tolerated", "mismatch", "mismatch"]
    assert report.allowance.tolist() == [15] * 5
    with pytest.raises(m.BBMismatchError, match="2 invalid blocks"):
        m.enforce_bb_report(report)
    m.enforce_bb_report(report, "warn")


def test_unselected_count_mismatches_warn_and_remain_in_report(monkeypatch):
    warning = MagicMock()
    monkeypatch.setattr(m.logger, "warning", warning)
    report = m.compare_bb_counts(elf(14, 36, 25), graph(15, 1, 59), selected=[("f", "%bb.0")])
    m.enforce_bb_report(report)
    assert report.status.tolist() == ["tolerated", "mismatch", "mismatch"]
    assert report.severe.tolist() == [False, False, False]
    warning.assert_called_once()
    assert warning.call_args.args[1] == 2


def test_selected_count_warning_preserves_structural_checks(monkeypatch):
    warning = MagicMock()
    monkeypatch.setattr(m.logger, "warning", warning)
    options = dict(selected=[("f", "%bb.0")], warn_selected_count_mismatches=True)
    report = m.compare_bb_counts(elf(23), graph(5), **options)
    m.enforce_bb_report(report)
    assert report.status.tolist() == ["mismatch"]
    assert report.severe.tolist() == [False]
    warning.assert_called_once()
    assert "%bb.0" in warning.call_args.args[-1]

    for counts in (graph(0, 10), graph(5, 10) + graph(5)):
        with pytest.raises(m.BBMismatchError):
            m.enforce_bb_report(m.compare_bb_counts(elf(23, 10), counts, **options))
    with pytest.raises(m.BBMismatchError):
        m.enforce_bb_report(m.compare_bb_counts(elf(23), graph(5), warn_selected_count_mismatches=True))


def test_missing_selected_blocks_and_empty_graph_are_errors():
    report = m.compare_bb_counts(elf(3, 0, 10, 8), graph(0, 0), selected=[("f", "%bb.0"), ("f", "%bb.2")])
    assert report.status.tolist() == ["empty_graph", "exact", "missing_graph", "not_exported"]
    assert report.severe.tolist() == [True, False, True, False]


def test_empty_graph_without_choices_stays_fatal():
    with pytest.raises(m.BBMismatchError, match="1 invalid blocks"):
        m.enforce_bb_report(m.compare_bb_counts(elf(2, 87), graph(0, 88)))


def test_unselected_empty_graph_warns_and_skips_weight_write(monkeypatch):
    blocks = elf(2, 87)
    blocks["freq"] = 1248
    blocks["rel_weight"] = 0.1
    sess = SimpleNamespace(
        artifacts=[m.TableArtifact("llvm_bbs_new", blocks), m.TableArtifact("choices", blocks.iloc[[1]])],
        config=SimpleNamespace(memgraph=None),
        add_artifact=MagicMock(),
    )
    monkeypatch.setattr(m, "verified_imports", lambda *a: [dict(module_name="module", stage=32, compilation_id="receipt")])
    monkeypatch.setattr(m, "verify_graph_receipts", lambda *a: None)
    monkeypatch.setattr(m.GraphDatabase, "driver", MagicMock())
    monkeypatch.setattr(m, "graph_bb_counts", lambda *a, **kw: graph(0, 88))
    annotate = MagicMock()
    monkeypatch.setattr(m, "anonotate_helper", annotate)
    warning = MagicMock()
    monkeypatch.setattr(m.logger, "warning", warning)
    m.annotate_bb_weights(sess)
    warning.assert_called_once()
    annotate.assert_called_once()
    assert annotate.call_args.args[2] == "%bb.1"
    report = sess.add_artifact.call_args.args[0].df
    assert report.status.tolist() == ["empty_graph", "tolerated"]
    assert not report.severe.any()


def test_unmatched_graph_blocks_are_reported_and_selected_missing_elf_fails():
    report = m.compare_bb_counts(elf(10), graph(10, 3), selected=[("f", "%bb.1")])
    assert report.status.tolist() == ["exact", "missing_elf"]
    assert report.severe.tolist() == [False, True]


def test_duplicate_elf_or_database_block_identity_is_rejected():
    db = graph(10)
    db[0]["graph_blocks"] = 2
    assert m.compare_bb_counts(elf(10), db).status.tolist() == ["ambiguous"]
    assert m.compare_bb_counts(pd.concat([elf(10), elf(10)]), graph(10)).status.tolist() == ["ambiguous"]


@pytest.mark.parametrize("count", [float("nan"), float("inf"), -1, 2.5])
def test_invalid_elf_count_is_not_silently_accepted(count):
    report = m.compare_bb_counts(elf(count), graph(10))
    assert report.status.tolist() == ["invalid_elf_count"]
    with pytest.raises(m.BBMismatchError):
        m.enforce_bb_report(report)


@pytest.mark.parametrize("counts", [[], graph(10)])
def test_no_comparable_blocks_cannot_pass(counts):
    with pytest.raises(m.BBMismatchError, match="0 comparable blocks"):
        m.enforce_bb_report(m.compare_bb_counts(elf(), counts))


@pytest.mark.parametrize(
    "options",
    [
        dict(relative_tolerance=-1),
        dict(absolute_tolerance=float("nan")),
        dict(relative_tolerance=float("inf")),
        dict(mismatch_action="ignore"),
    ],
)
def test_invalid_options_fail_before_database_access(monkeypatch, options):
    driver = MagicMock()
    monkeypatch.setattr(m.GraphDatabase, "driver", driver)
    with pytest.raises(ValueError):
        m.annotate_bb_weights(None, **options)
    driver.assert_not_called()


@pytest.mark.parametrize("with_choices", [True, False])
def test_cold_block_mismatch_stops_all_writes_and_keeps_report(monkeypatch, with_choices):
    monkeypatch.setattr(m, "verified_imports", lambda *a: [dict(module_name="module", stage=32, compilation_id="receipt")])
    monkeypatch.setattr(m, "verify_graph_receipts", lambda *a: None)
    sess = SimpleNamespace(
        artifacts=[m.TableArtifact("llvm_bbs_new", elf(10, 100))],
        config=SimpleNamespace(memgraph=None),
        add_artifact=MagicMock(),
    )
    if with_choices:
        sess.artifacts.append(m.TableArtifact("choices", elf(10, 100).iloc[[1]]))
    driver = MagicMock()
    monkeypatch.setattr(m.GraphDatabase, "driver", lambda *a, **kw: driver)
    monkeypatch.setattr(m, "graph_bb_counts", lambda *a, **kw: graph(10, 200))
    annotate = MagicMock()
    monkeypatch.setattr(m, "anonotate_helper", annotate)
    with pytest.raises(m.BBMismatchError):
        m.annotate_bb_weights(sess)
    annotate.assert_not_called()
    report = sess.add_artifact.call_args.args[0]
    assert report.name == "bb_cdfg_validation"
    assert report.df.status.tolist() == ["exact", "mismatch"]
    driver.close.assert_called_once()


def test_count_query_uses_session_scope_and_excludes_operand_nodes():
    driver = MagicMock()
    session = driver.session.return_value.__enter__.return_value
    session.run.return_value = graph(7)
    label = "a'quoted-session"
    assert m.graph_bb_counts(driver, label) == graph(7)
    query = session.run.call_args.args[0]
    assert label not in query.text
    assert session.run.call_args.kwargs == dict(label=label, func_name=None, bb_id=None,
        stage=None, module_name=None, compilation_id=None)
    assert "OPTIONAL MATCH (i:INSTR)" in query.text
    assert "['input', 'constant', 'label']" in query.text
    assert "i.module_name = b.module_name AND i.stage = b.stage" in query.text


def test_cli_saves_report_when_validation_stops(tmp_path, monkeypatch):
    sess = MagicMock()
    monkeypatch.setattr(m.Session, "from_dir", lambda path: sess)
    monkeypatch.setattr(m, "annotate_bb_weights", MagicMock(side_effect=m.BBMismatchError("mismatch")))
    args = m.get_parser().parse_args(["--session", str(tmp_path), "--label", "test"])
    with pytest.raises(m.BBMismatchError):
        m.handle(args)
    sess.save.assert_called_once()


@pytest.mark.parametrize("action,count", [("error", 11), ("warn", 100)])
def test_tolerated_or_explicit_warning_mode_can_annotate(monkeypatch, action, count):
    blocks = elf(10)
    blocks["freq"] = 3
    blocks["rel_weight"] = 0.25
    sess = SimpleNamespace(
        artifacts=[m.TableArtifact("llvm_bbs_new", blocks)],
        config=SimpleNamespace(memgraph=None),
        add_artifact=MagicMock(),
    )
    monkeypatch.setattr(m, "verified_imports", lambda *a: [dict(module_name="module", stage=32, compilation_id="receipt")])
    monkeypatch.setattr(m, "verify_graph_receipts", lambda *a: None)
    monkeypatch.setattr(m.GraphDatabase, "driver", MagicMock())
    monkeypatch.setattr(m, "graph_bb_counts", lambda *a, **kw: graph(count))
    annotate = MagicMock()
    monkeypatch.setattr(m, "anonotate_helper", annotate)
    m.annotate_bb_weights(sess, mismatch_action=action)
    annotate.assert_called_once()
    assert annotate.call_args.kwargs["check"] is False


def test_weight_writes_bind_names_as_parameters_and_consume_results(monkeypatch):
    driver = MagicMock()
    session = driver.session.return_value.__enter__.return_value
    tx = session.begin_transaction.return_value.__enter__.return_value
    tx.run.return_value.single.return_value = {"updated": 1}
    rows = graph(10)
    rows[0]["func_name"] = 'f"quoted'
    monkeypatch.setattr(m, "graph_bb_counts", lambda *a: rows)
    monkeypatch.setattr(m, "resolve_block", lambda *a: dict(graph_block_id=42, mir_name="%bb.7"))
    m.anonotate_helper(driver, 'f"quoted', "%bb.0", 10, 3, 0.2, label="test", check=False)
    assert tx.run.call_count == 2
    assert tx.run.return_value.consume.call_count == 1
    for call in tx.run.call_args_list:
        assert 'f"quoted' not in call.args[0]
        assert call.kwargs["func_name"] == 'f"quoted'
        assert call.kwargs["instr_weight"] == 0.02
        assert call.kwargs["bb_id"] == 0
        assert call.kwargs["mir_name"] == "%bb.7"
        assert call.kwargs["compilation_id"] == "receipt"


def test_missing_receipt_rejects_before_any_weights_are_written(monkeypatch):
    sess = SimpleNamespace(artifacts=[], config=SimpleNamespace(memgraph=None))
    driver = MagicMock()
    monkeypatch.setattr(m.GraphDatabase, "driver", lambda *a, **kw: driver)
    annotate = MagicMock()
    monkeypatch.setattr(m, "anonotate_helper", annotate)
    with pytest.raises(m.BBIdentityError, match="receipt"):
        m.annotate_bb_weights(sess)
    annotate.assert_not_called()
    driver.close.assert_called_once()


@pytest.mark.parametrize("stage,selected,missing,skip", [
    (32, [0, 2], 2, True),
    (32, [0, 1], 1, False),
    (32, [2], 2, False),
    (8, [0, 2], 2, False),
])
def test_stage_coverage_requires_usable_sibling_and_out_of_range_id(stage, selected, missing, skip):
    blocks = elf(11, 8, 5)
    choices = blocks.iloc[selected]
    counts = graph(14, 9, 5)
    counts.pop(missing)
    for row in counts:
        row["graph_stages"] = [stage]
    report = m.compare_bb_counts(blocks, counts, selected=zip(choices.func_name, choices.bb_name))
    imports = [dict(module_name="module", stage=stage, compilation_id="receipt")]
    m.mark_out_of_range_bbs(report, choices, imports, blocks)
    if skip:
        m.enforce_bb_report(report)
        assert report.iloc[missing].status == "outside_stage"
        assert report.iloc[missing].skipped_compilation == "receipt"
    else:
        with pytest.raises(m.BBMismatchError):
            m.enforce_bb_report(report)


def test_weak_definitions_match_only_the_linked_object():
    copies = [dict(graph(n)[0], source_file=source, graph_modules=[source])
              for n, source in [(1, "a.c"), (2, "b.c"), (3, "c.c")]]
    linked = m.compare_bb_counts(elf(2), copies, linked_owners={"f": "b.c"})
    assert linked.status.tolist() == ["exact"]
    assert linked.iloc[0].graph_modules == ["b.c"]
    assert linked.iloc[0].excluded_sources == ["a.c", "c.c"]
    outside = m.compare_bb_counts(elf(1), copies, linked_owners={"f": "main.c"})
    assert outside.status.tolist() == ["not_linked"]
    assert not outside.severe.any()
    selected = m.compare_bb_counts(elf(1), copies, linked_owners={"f": "main.c"}, selected=[("f", "%bb.0")])
    assert selected.status.tolist() == ["missing_graph"]
    assert selected.severe.all()
    assert m.compare_bb_counts(elf(1), copies).severe.all()
    assert m.compare_bb_counts(elf(1), copies * 2, linked_owners={"f": "a.c"}).severe.all()
