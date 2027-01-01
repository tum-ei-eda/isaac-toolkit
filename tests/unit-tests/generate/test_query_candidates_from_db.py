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
"""Verify the toolkit forwards candidate options to the query backend."""
import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import networkx as nx
import pandas as pd
import pytest

module = importlib.import_module('isaac_toolkit.generate.ise.query_candidates_from_db')


def test_parser_options_and_yaml_delegation():
    parser = module.get_parser()
    defaults = parser.parse_args(['--session', 's'])
    for name in ('query_timeout', 'min_path_length', 'max_path_length', 'max_path_width',
                 'ignore_names', 'ignore_op_types', 'allowed_reg_classes', 'limit_results'):
        assert getattr(defaults, name) is None
    args = parser.parse_args(['--session', 's', '--query-timeout', '2.5', '--max-path-width', '4',
                              '--min-path-length', '0', '--max-path-length', '5',
                              '--ignore-names', 'PHI,COPY', '--ignore-op-types', 'input',
                              '--allowed-reg-classes', '3', '--limit-results', '0'])
    assert (args.query_timeout, args.max_path_width, args.min_path_length, args.max_path_length) == (2.5, 4, 0, 5)
    assert (args.ignore_names, args.ignore_op_types, args.allowed_reg_classes, args.limit_results) == ('PHI,COPY', 'input', 3, 0)


def test_subprocess_receives_options(tmp_path, monkeypatch):
    choices = SimpleNamespace(df=pd.DataFrame([dict(func_name='f', bb_name='%bb.0', rel_weight=1.0, num_instrs=4)]))
    monkeypatch.setattr(module, 'filter_artifacts', lambda *args: [choices])
    graph = nx.DiGraph()
    graph.add_node(0, properties=dict(func_name='f', session='s', bb_id=0,
        module_name='module', stage=8, compilation_id='receipt'))
    monkeypatch.setattr(module, 'memgraph_to_nx', lambda result: graph)
    monkeypatch.setattr(module, 'verified_imports', lambda *a: [])
    monkeypatch.setattr(module, 'verify_graph_receipts', lambda *a: None)
    monkeypatch.setattr(module, 'context_for_choice', lambda *a:
        dict(module_name='module', stage=8, compilation_id='receipt'))
    monkeypatch.setattr(module, 'resolve_block', lambda *a: dict(mir_name='%bb.7'))
    monkeypatch.setenv('MEMGRAPH_HOST', '127.0.0.1')
    monkeypatch.setenv('MEMGRAPH_PORT', '28763')
    driver = MagicMock()
    driver.session.return_value.run.return_value.to_df.return_value = pd.DataFrame({'bb_id': [0]})
    monkeypatch.setattr(module.GraphDatabase, 'driver', lambda *args, **kwargs: driver)
    sess = SimpleNamespace(artifacts=[], config=SimpleNamespace(memgraph=None))
    captured = []

    class StopAfterCapture(Exception):
        pass

    def capture(args, check):
        captured.extend(map(str, args))
        assert check
        raise StopAfterCapture
    monkeypatch.setattr(module.subprocess, 'run', capture)
    with pytest.raises(StopAfterCapture):
        module.query_candidates_from_db(
            sess, workdir=tmp_path, label='s', partition_with_maxmiso=False, scale_iso_weight=None,
            query_timeout=2.5, limit_results=0, MIN_PATH_LENGTH=0, MAX_PATH_LENGTH=5, MAX_PATH_WIDTH=4,
            IGNORE_NAMES=['PHI', 'COPY'], IGNORE_OP_TYPES=['input', 'label'], allowed_reg_classes=3,
            ALLOWED_ENC_SIZES=[16, 32],
        )
    for option, value in [('--host', '127.0.0.1'), ('--port', '28763'),
                          ('--module-name', 'module'), ('--compilation-id', 'receipt'),
                          ('--query-timeout', '2.5'), ('--limit-results', '0'), ('--max-path-width', '4'),
                          ('--min-path-length', '0'), ('--max-path-length', '5'), ('--ignore-names', 'PHI,COPY'),
                          ('--ignore-op-types', 'input,label'), ('--allowed_reg_classes', '3')]:
        assert captured[captured.index(option) + 1] == value
    idx = captured.index('--allowed-enc-sizes')
    assert captured[idx + 1:idx + 3] == ['16', '32']
    for call in driver.__enter__.return_value.session.return_value.run.call_args_list:
        assert call.args[0].timeout == 2.5


def test_lookup_queries_escape_names():
    for make_query in (module.get_func_query, module.get_bbs_query):
        q = make_query('s"\\\n', 8, 'f"\\\n', timeout=3)
        assert q.timeout == 3
        assert '"s\\"\\\\\\n"' in q.text
        assert '"f\\"\\\\\\n"' in q.text


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf'), True])
def test_invalid_timeout_rejected_before_db_access(timeout):
    with pytest.raises(ValueError, match='query_timeout'):
        module.query_candidates_from_db(None, query_timeout=timeout)


def test_handle_forwards_cli_options(tmp_path, monkeypatch):
    sess = MagicMock()
    monkeypatch.setattr(module.Session, 'from_dir', lambda path: sess)
    captured = {}
    monkeypatch.setattr(module, 'query_candidates_from_db', lambda session, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(module, 'set_log_level', lambda **kwargs: None)
    args = module.get_parser().parse_args([
        '--session', str(tmp_path), '--query-timeout', '4', '--max-path-width', '3',
        '--min-path-length', '1', '--max-path-length', '2', '--ignore-names', 'PHI',
        '--ignore-op-types', 'input', '--allowed-reg-classes', '2',
    ])
    module.handle(args)
    assert captured['query_timeout'] == 4
    assert captured['MAX_PATH_WIDTH'] == 3
    assert captured['MIN_PATH_LENGTH'] == 1
    assert captured['MAX_PATH_LENGTH'] == 2
    assert captured['IGNORE_NAMES'] == 'PHI'
    assert captured['IGNORE_OP_TYPES'] == 'input'
    assert captured['allowed_reg_classes'] == 2
    sess.save.assert_called_once()


def test_lightweight_exports_follow_backend_settings(tmp_path):
    full, light = tmp_path / "full", tmp_path / "light"
    full.mkdir()
    light.mkdir()
    (full / "settings.yml").write_text("write: {lightweight: false}\n")
    (light / "settings.yml").write_text("write: {lightweight: true}\n")
    assert not module._lightweight_exports([full / "index.yml"])
    assert module._lightweight_exports([light / "index.yml"])
    assert module._lightweight_exports([full / "index.yml", light / "index.yml"])


@pytest.mark.parametrize("lightweight,render", [(True, False), (True, True), (False, False), (False, True)])
def test_finish_query_optional_render(tmp_path, monkeypatch, lightweight, render):
    session = MagicMock()
    combine = MagicMock()
    monkeypatch.setattr(module, "combine_pdfs", combine)
    index = tmp_path / "combined_index.yml"
    names = tmp_path / "names.csv"
    names.write_text("instr\nCUSTOM0\n")
    index.write_text("candidates:\n- properties: {InstrName: CUSTOM0, '#Instrs': 3}\n"
                     f"  artifacts: {{io_sub: '{tmp_path / 'io_sub0.pkl'}'}}\n")
    if render:
        (tmp_path / "io_sub0.pdf").touch()
    module._finish_query(session, index, names, lightweight=lightweight, force=False)
    artifact = session.add_artifact.call_args.args[0]
    assert artifact.name == "ise_instrs"
    assert artifact.df["num_fused_instrs"].tolist() == [3]
    assert combine.call_count == int(render and not lightweight)


@pytest.mark.parametrize("receipt,first_id", [("current", 48), ("stale", 92)])
def test_stage_coverage_skip_is_scoped_to_compilation(tmp_path, monkeypatch, receipt, first_id):
    choices = pd.DataFrame([
        dict(func_name="compdecomp", bb_name=f"%bb.{i}", rel_weight=0.1, num_instrs=5)
        for i in (92, 48)
    ])
    report = pd.DataFrame([dict(func_name="compdecomp", bb_name="%bb.92",
                                status="outside_stage", skipped_compilation=receipt)])
    sess = SimpleNamespace(artifacts=[
        module.TableArtifact("choices", choices),
        module.TableArtifact("bb_cdfg_validation", report, attrs={"label": "demo"}),
    ], config=SimpleNamespace(memgraph=None))
    imports = [dict(module_name="module", stage=32, compilation_id="current")]
    monkeypatch.setattr(module, "verified_imports", lambda *args: imports)
    monkeypatch.setattr(module, "verify_graph_receipts", lambda *args: None)
    monkeypatch.setattr(module.GraphDatabase, "driver", MagicMock())
    resolve = MagicMock(side_effect=RuntimeError("stop at first lookup"))
    monkeypatch.setattr(module, "resolve_block", resolve)
    with pytest.raises(RuntimeError, match="stop at first lookup"):
        module.query_candidates_from_db(sess, workdir=tmp_path, label="demo", stage=32)
    assert resolve.call_args.args[3] == first_id


@pytest.mark.parametrize('scale,expected', [('auto', [0.1, 0.025]), (0.25, [0.05, 0.05]), (None, [0.2, 0.2])])
@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_weight_and_auto_nodes_are_local_to_each_choice(tmp_path, monkeypatch, scale, expected, order):
    weights = [0.5, 0.125]
    choices = SimpleNamespace(df=pd.DataFrame([
        dict(func_name='f', bb_name=f'%bb.{i}', rel_weight=weights[i], num_instrs=20) for i in order
    ]))
    monkeypatch.setattr(module, 'filter_artifacts', lambda *args: [choices])
    context = dict(module_name='module', stage=8, compilation_id='receipt')
    graph = nx.DiGraph()
    for i in order:
        graph.add_node(i, properties=dict(func_name='f', session='s', bb_id=i, **context))
    monkeypatch.setattr(module, 'memgraph_to_nx', lambda result: graph)
    monkeypatch.setattr(module, 'verified_imports', lambda *a: [])
    monkeypatch.setattr(module, 'verify_graph_receipts', lambda *a: None)
    monkeypatch.setattr(module, 'context_for_choice', lambda *a: context)
    monkeypatch.setattr(module, 'resolve_block', lambda *a: dict(mir_name='%bb.7'))
    monkeypatch.setenv('MEMGRAPH_HOST', '127.0.0.1')
    monkeypatch.setenv('MEMGRAPH_PORT', '28763')
    monkeypatch.setattr(module.GraphDatabase, 'driver', lambda *args, **kwargs: MagicMock())
    seen = []

    class CapturedBoth(Exception):
        pass

    def capture(args, check):
        def option(key):
            return args[args.index(key) + 1]
        i = int(option('--basic-block').split('.')[-1])
        seen.append(i)
        assert float(option('--min-iso-weight')) == pytest.approx(expected[i])
        assert int(option('--min-nodes')) == round(expected[i] * 20 / weights[i])
        if len(seen) == 2:
            raise CapturedBoth
        (option('--output-dir') / 'query_metrics.csv').write_text('num_rows,num_nodes,num_edges\n0,0,0\n')

    monkeypatch.setattr(module.subprocess, 'run', capture)
    sess = SimpleNamespace(artifacts=[], config=SimpleNamespace(memgraph=None))
    with pytest.raises(CapturedBoth):
        module.query_candidates_from_db(
            sess, workdir=tmp_path, label='s', partition_with_maxmiso=False, min_iso_weight=0.2,
            scale_iso_weight=scale, MIN_NODES='auto', MAX_NODES=100,
        )
    assert seen == list(order)
