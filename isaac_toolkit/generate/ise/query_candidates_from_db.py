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
import os
import json
import math
import sys
import yaml
import argparse
import subprocess
from typing import Optional, Union
from pathlib import Path
from collections import defaultdict

import pandas as pd
from neo4j import GraphDatabase, Query
import networkx as nx
import networkx.algorithms.isomorphism as iso


from isaac_toolkit.session import Session
from isaac_toolkit.session.artifact import ArtifactFlag, filter_artifacts, TableArtifact
from isaac_toolkit.utils.graph_utils import memgraph_to_nx
from isaac_toolkit.algorithm.ise.identification.maxmiso import maxmiso_algo
from isaac_toolkit.logging import get_logger, set_log_level
from isaac_toolkit.utils.bb_identity import (
    BBIdentityError,
    block_id,
    verified_imports,
    verify_graph_receipts,
    context_for_choice,
    resolve_block,
)
from isaac_toolkit.utils.assign_names import assign_names
from isaac_toolkit.utils.combine_pdfs import combine_pdfs

logger = get_logger()


def _csv_option(value):
    """Accept API lists and the comma-separated form used by the backend CLI."""
    return value if isinstance(value, str) else ",".join(map(str, value))


def get_unique_maxmisos(maxmisos):
    isos_map = defaultdict(list)
    covered = set()
    for i, m1 in enumerate(maxmisos):
        if i in covered:
            continue
        for j, m2 in enumerate(maxmisos):

            if j <= i:
                continue

            def node_match(*args):
                ret = iso.categorical_node_match("label", None)(*args)
                return ret

            def edge_match(*args):
                return iso.categorical_edge_match("label", None)(*args)

            is_iso = nx.is_isomorphic(m1, m2, node_match=node_match, edge_match=edge_match)
            if is_iso:
                isos_map[i].append(j)
                covered.add(j)

    logger.debug("isos_map", isos_map, len(isos_map))
    isos_size = {k: len(v) for k, v in isos_map.items()}
    logger.debug("isos_size", isos_size)
    logger.debug("covered", covered, len(covered))
    non_isos = [i for i in range(len(maxmisos)) if i not in covered]
    logger.debug("non_isos", non_isos, len(non_isos))
    unique_maxmisos = [maxmisos[i] for i in non_isos]
    duplicate_maxmisos = [maxmisos[i] for i in covered]
    logger.debug("unique_maxmisos", list(map(str, unique_maxmisos)))
    factors = [isos_size.get(i, 1) for i in non_isos]
    return unique_maxmisos, factors, duplicate_maxmisos


def get_func_query(session, stage, func_name, timeout=None, module_name=None, compilation_id=None):
    def scope(node):
        parts = [
            f"{node}.func_name = {json.dumps(func_name)}",
            f"{node}.session = {json.dumps(session)}",
            f"{node}.stage = {int(stage)}",
        ]
        if module_name is not None:
            parts.append(f"{node}.module_name = {json.dumps(module_name)}")
        if compilation_id is not None:
            parts.append(f"{node}.compilation_id = {json.dumps(compilation_id)}")
        return " AND ".join(parts)

    return Query(
        f"""MATCH (n00:INSTR) WHERE {scope('n00')}
        OPTIONAL MATCH (n00)-[r01:DFG]->(n01:INSTR)
        WHERE {scope('n01')} AND NOT n01.name IN ['PHI', 'G_PHI']
        RETURN n00, r01, n01""",
        timeout=timeout,
    )


def get_bbs_query(session, stage, func_name, timeout=None):
    return Query(
        f"""MATCH (n00:INSTR)
        WHERE n00.func_name = {json.dumps(func_name, ensure_ascii=False)}
        AND n00.session = {json.dumps(session, ensure_ascii=False)}
        AND n00.stage = {stage}
        RETURN n00.bb_id as bb_id, count(*) as num_instrs
        ORDER BY bb_id
        """,
        timeout=timeout,
    )


def get_update_nodes_query(maxmiso_idx, maxmiso_nodes, factor=1, **scope):
    terms = [f"id(n) IN {maxmiso_nodes}"]
    properties = dict(
        label="session",
        func_name="func_name",
        bb_id="bb_id",
        stage="stage",
        module_name="module_name",
        compilation_id="compilation_id",
    )
    for key, value in scope.items():
        terms.append(f"n.{properties[key]} = {json.dumps(value)}")
    return Query(f"""MATCH (n:INSTR) WHERE {' AND '.join(terms)}
        SET n.maxmiso_idx = {maxmiso_idx}, n.maxmiso_factor = {factor}, n.maxmiso_size = {len(maxmiso_nodes)}
        RETURN count(n) AS updated""")


def update_partition(session, query, expected):
    result = session.run(query).single()
    if result is None or result["updated"] != expected:
        raise BBIdentityError("CDFG nodes changed during partition annotation")


def _lightweight_exports(index_files):
    """Use the backend's effective settings even for mixed or resumed runs."""
    for index_file in index_files:
        settings = index_file.parent / "settings.yml"
        if settings.is_file() and yaml.safe_load(settings.read_text())["write"].get("lightweight"):
            return True
    return False


def _finish_query(sess, combined_index_file, names_csv, *, lightweight, force):
    """Register selected instructions independently of optional graph renders."""
    from isaac_toolkit.eval.ise.cost import instructions_per_invocation

    names_df = pd.read_csv(names_csv)
    candidates = yaml.safe_load(combined_index_file.read_text())["candidates"]
    sizes = {c["properties"]["InstrName"]: c["properties"]["#Instrs"] for c in candidates}
    names_df["num_fused_instrs"] = names_df["instr"].apply(sizes.__getitem__)
    costs = {c["properties"]["InstrName"]: instructions_per_invocation(c["properties"]) for c in candidates}
    names_df["instructions_per_invocation"] = names_df["instr"].map(costs)
    sess.add_artifact(TableArtifact("ise_instrs", names_df, attrs={}), override=force)

    if names_df.empty or lightweight:
        return
    for candidate in candidates:
        source = candidate.get("artifacts", {}).get("io_sub")
        if not source or not any(Path(source).with_suffix(ext).is_file() for ext in (".pdf", ".dot")):
            logger.warning("Skipping combined PDF because a selected candidate has no I/O graph render")
            return
    combine_pdfs(combined_index_file, output=combined_index_file.parent / "all_io_subs.pdf")


def query_candidates_from_db(
    sess: Session,
    workdir: Optional[Union[str, Path]] = None,
    label: Optional[str] = None,
    stage: int = 8,
    force: bool = False,
    progress: bool = False,
    query_config_yaml: Optional[Union[str, Path]] = None,
    limit_results: Optional[int] = None,
    # LIMIT_RESULTS: Optional[int] = 5000,
    # LIMIT_RESULTS: Optional[int] = 500,
    MIN_INPUTS: Optional[int] = 1,
    MAX_INPUTS: Optional[int] = 4,
    # MAX_INPUTS: Optional[int] = 3,
    MIN_OUTPUTS: Optional[int] = None,
    MAX_OUTPUTS: Optional[int] = 2,
    # MAX_OUTPUTS: Optional[int] = 1,
    # TODO: implement topk!
    MAX_NODES: Optional[int] = int(1e3),
    # MAX_NODES: Optional[int] = int(5),
    MAX_ENC_FOOTPRINT: Optional[float] = 1.0,
    MAX_ENC_WEIGHT: Optional[float] = 1.0,
    MIN_ENC_BITS_LEFT: Optional[int] = 5,
    # MIN_NODES: Optional[Union[int, str]] = "auto",
    MIN_NODES: Optional[Union[int, str]] = None,
    MIN_PATH_LENGTH: Optional[int] = 1,
    # MAX_PATH_LENGTH = 3,
    MAX_PATH_LENGTH=3,
    MAX_PATH_WIDTH=2,
    # MAX_PATH_WIDTH = 4,
    INSTR_PREDICATES=511,  # ALL?
    IGNORE_NAMES=None,
    IGNORE_OP_TYPES=None,
    ALLOWED_ENC_SIZES=[32],
    min_iso_weight=0.05,
    scale_iso_weight: Union[bool, str] = "auto",
    MAX_LOADS=1,
    MAX_STORES=1,
    MAX_MEMS: Optional[int] = None,
    MAX_BRANCHES: Optional[int] = 1,
    xlen: Optional[int] = 32,  # TODO: do not hardcode
    ENABLE_VARIATION_REUSE_IO=False,
    # ENABLE_VARIATION_REUSE_IO=True,
    HALT_ON_ERROR: bool = True,
    sort_by: Optional[str] = "IsoWeight",
    topk: Optional[int] = None,
    partition_with_maxmiso: Union[str, bool] = "auto",
    enable_venn: bool = False,
    new: bool = False,
    encoding_policy: str = "auto",
    query_timeout: Optional[float] = None,
    allowed_reg_classes: Optional[int] = None,
    query_level_filtering: Optional[bool] = None,
    n_parallel: Optional[int] = None,
):
    """Query bounded candidates through memgraph_experiments.

    None options delegate to the query YAML/backend defaults (100000 results,
    60 seconds per candidate query). Finite limits select traversal-order results
    before sorting by size. Register classes use the backend bitmask: UNKNOWN=1,
    GPR=2, FPR=4, CSR=8. Path lengths count edges; width permits repeated slots.
    """
    if n_parallel is not None and (isinstance(n_parallel, bool) or not isinstance(n_parallel, int) or n_parallel < 1):
        raise ValueError("n_parallel must be a positive integer or None")
    if query_timeout is not None and (
        isinstance(query_timeout, bool) or not math.isfinite(query_timeout) or query_timeout <= 0
    ):
        raise ValueError("query_timeout must be a positive finite number of seconds")
    logger.info("Querying candidates from DB...")
    if query_config_yaml is None:
        # Keep legacy API defaults without overriding an explicitly supplied
        # query configuration's memory and effect-output limits.
        if MIN_OUTPUTS is None:
            MIN_OUTPUTS = 1
        if MAX_MEMS is None:
            MAX_MEMS = 0
    if encoding_policy == "cfu":
        if xlen != 32:
            raise ValueError("CFU requires RV32")
        if query_config_yaml is None or not yaml.safe_load(Path(query_config_yaml).read_text()).get("filters", {}).get(
            "cfu"
        ):
            raise ValueError("CFU query requires a configuration with filters.cfu enabled")
        # Physical operands are checked after variation generation. Allow internal
        # constants as input nodes without admitting extra encoded operands.
        MIN_INPUTS, MAX_INPUTS, MIN_OUTPUTS, MAX_OUTPUTS = 1, sys.maxsize, 1, 1
        MAX_LOADS, MAX_STORES, MAX_MEMS, MAX_BRANCHES = 0, 0, 0, 0
    elif encoding_policy != "auto":
        raise ValueError(f"Unknown encoding policy: {encoding_policy}")
    artifacts = sess.artifacts
    choices_artifacts = filter_artifacts(artifacts, lambda x: x.flags & ArtifactFlag.TABLE and x.name == "choices")
    assert len(choices_artifacts) == 1
    choices_artifact = choices_artifacts[0]
    choices_df = choices_artifact.df
    logger.debug("choices_df", choices_df)
    if workdir is None:
        raise NotImplementedError("automatic workdir not supported yet!")
    if isinstance(workdir, str):
        workdir = Path(workdir)
    assert isinstance(workdir, Path)
    workdir = workdir.resolve()
    assert label is not None
    index_files = []
    # FUNC_ONLY = True
    FUNC_ONLY = False
    if FUNC_ONLY:
        # TODO: for real!
        funcs_df = choices_df.groupby("func_name", as_index=False)[["rel_weight", "num_instrs", "freq"]].sum()
        funcs_df["bb_name"] = None
        choices_df = funcs_df

    logger.debug("choices_df", choices_df)

    combined_query_metrics_df = pd.DataFrame()
    imports = verified_imports(sess, label, stage)
    skipped = set()
    for artifact in artifacts:
        if artifact.name == "bb_cdfg_validation" and artifact.attrs.get("label") == label and stage == 32:
            skipped = {
                (r.func_name, r.bb_name, r.skipped_compilation)
                for r in artifact.df.itertuples() if r.status == "outside_stage"
            }
    receipts_checked = False
    for index, row in choices_df.iterrows():
        # logger.debug("index", index)
        # logger.debug("row", row)
        # if index != 1:
        #     continue
        # input(">")
        func_name = row["func_name"]
        bb_name = row["bb_name"]
        rel_weight = row["rel_weight"]
        num_instrs = row["num_instrs"]
        logger.debug("func_name", func_name)
        logger.debug("bb_name", bb_name)

        bb_id = block_id(bb_name, row.get("bb_id"))
        context = context_for_choice(imports, row)
        if (func_name, bb_name, context["compilation_id"]) in skipped:
            logger.warning("Skipping %s %s outside the validated stage-32 range", func_name, bb_name)
            continue

        memgraph_config = sess.config.memgraph
        memgraph_host = os.environ.get("MEMGRAPH_HOST")
        memgraph_port = os.environ.get("MEMGRAPH_PORT")
        user = ""
        password = ""
        if memgraph_config is not None:
            memgraph_host = memgraph_host or memgraph_config.hostname
            memgraph_port = memgraph_port or memgraph_config.port
            user = memgraph_config.user
            password = memgraph_config.password

        with GraphDatabase.driver(f"bolt://{memgraph_host}:{memgraph_port}", auth=(user, password)) as driver:
            if not receipts_checked:
                verify_graph_receipts(driver, imports, label)
                receipts_checked = True
            resolve_block(driver, label, func_name, bb_id, context, query_timeout or 120)
            update_scope = dict(label=label, func_name=func_name, bb_id=bb_id, **context)
            session = driver.session()
            try:
                func_query = get_func_query(
                    label,
                    stage,
                    func_name,
                    timeout=query_timeout,
                    module_name=context["module_name"],
                    compilation_id=context["compilation_id"],
                )
                logger.debug("func_query", func_query)
                # print("func_query", func_query)
                func_results = session.run(func_query)
                func = memgraph_to_nx(func_results)
                logger.debug("func", func)
                # print("func", func)
                # input(">>")
            finally:
                session.close()
            for node in func.nodes:
                props = func.nodes[node]["properties"]
                if (
                    props.get("func_name") != func_name
                    or props.get("session") != label
                    or any(props.get(k) != value for k, value in context.items())
                ):
                    raise BBIdentityError("Fetched function graph contains nodes outside its verified compilation")
            if not any(func.nodes[n]["properties"].get("bb_id") == bb_id for n in func.nodes):
                raise BBIdentityError(f"Fixed BB {bb_id} has no instructions at stage {stage}; refusing to guess")
            maxmiso_idxs = []
            # TODO: skip maxmisos which are unsuitable?
            if isinstance(partition_with_maxmiso, str):
                # TODO: Handle 1/0/true/false/...
                # TODO: if numeric parse number!
                assert partition_with_maxmiso == "auto"
                num_instrs_threshold = 250
                partition_with_maxmiso = num_instrs > num_instrs_threshold
            if partition_with_maxmiso:
                bb_nodes = [node for node in func.nodes if func.nodes[node]["properties"]["bb_id"] == bb_id]
                # logger.debug("bb_nodes", bb_nodes)
                bb = func.subgraph(bb_nodes)
                # logger.debug("bb", bb)
                maxmisos = maxmiso_algo(bb)
                # logger.debug("maxmisos", maxmisos)
                # input(">")
                unique_maxmisos, factors, duplicate_maxmisos = get_unique_maxmisos(maxmisos)
                # TODO: write maxmisos to file?
                # maxmiso_node_ids = [[maxmiso.nodes[n]["key"] for n in maxmiso.nodes] for maxmiso in maxmisos]
                unique_maxmiso_node_ids = [
                    [maxmiso.nodes[n]["key"] for n in maxmiso.nodes] for maxmiso in unique_maxmisos
                ]
                duplicate_maxmiso_node_ids = [
                    [maxmiso.nodes[n]["key"] for n in maxmiso.nodes] for maxmiso in duplicate_maxmisos
                ]
                remaining_nodes = set(bb_nodes)
                total_idx = 0
                session = driver.session()
                try:
                    # TODO: make unique optional!
                    # for i, node_ids in enumerate(maxmiso_node_ids):
                    for i, node_ids in enumerate(duplicate_maxmiso_node_ids):
                        factor = 0
                        idx = -1
                        # Negative -> ignore
                        query = get_update_nodes_query(idx, node_ids, factor=0, **update_scope)
                        update_partition(session, query, len(node_ids))
                        remaining_nodes -= set(node_ids)
                    for i, node_ids in enumerate(unique_maxmiso_node_ids):
                        factor = factors[i]
                        query = get_update_nodes_query(total_idx, node_ids, factor=factor, **update_scope)
                        maxmiso_idxs.append(total_idx)
                        # logger.debug("query", query)
                        update_partition(session, query, len(node_ids))
                        # logger.debug("results3", results3)
                        remaining_nodes -= set(node_ids)
                        total_idx += 1
                    logger.debug("remaining_nodes", remaining_nodes)
                    if len(remaining_nodes) > 0:
                        query = get_update_nodes_query(total_idx, list(remaining_nodes), factor=1, **update_scope)
                        update_partition(session, query, len(remaining_nodes))
                        maxmiso_idxs.append(total_idx)
                    total_idx += 1
                finally:
                    session.close()

        out_name = f"{func_name}_{bb_name}_0"
        out_dir = workdir / out_name
        logger.debug("out_dir", out_dir)
        out_dir.mkdir(exist_ok=True, parents=True)
        # tool.main always writes index.yml for one query. `new` only chooses
        # the filename of the aggregate ISAAC index below.
        index_file = out_dir / "index.yml"
        index_files.append(index_file)
        # TODO: to not hardcode this, call directly via python

        # Always derive this choice's cutoff from the original caller settings.
        block_min_iso_weight = min_iso_weight
        if scale_iso_weight is not None and min_iso_weight is not None:
            scale = rel_weight if scale_iso_weight == "auto" else scale_iso_weight
            assert isinstance(scale, float) and scale > 0
            block_min_iso_weight = min(max(0.0, min_iso_weight * scale), 1.0)

        # dynamically determine min_nodes
        min_nodes = MIN_NODES
        if isinstance(min_nodes, str):
            assert min_nodes == "auto"
            assert num_instrs != 0
            assert rel_weight > 0.0
            weight_per_instr = rel_weight / num_instrs
            assert weight_per_instr > 0.0
            min_nodes = None
            if block_min_iso_weight is not None:
                required_instrs = block_min_iso_weight / weight_per_instr
                # TODO: div by 2 to consider ISOs
                required_instrs = int(required_instrs + 0.5)  # TODO: round?
                required_instrs = max(1, required_instrs)
                if MAX_NODES is not None:
                    required_instrs = min(required_instrs, MAX_NODES)
                min_nodes = required_instrs

        args = [
            "python3",
            "-m",
            "tool.main",
        ]
        args += [
            *(["--progress"] if progress else []),
            *["--times"],
            *(["--yaml", query_config_yaml] if query_config_yaml is not None else []),
            *["--host", str(memgraph_host)],
            *["--port", str(memgraph_port)],
            *["--session", label],
            *["--function", func_name],
            *(["--basic-block", bb_name] if bb_name is not None else []),
            *["--stage", str(stage)],
            *["--module-name", context["module_name"]],
            *["--compilation-id", context["compilation_id"]],
            *["--output-dir", out_dir],
            # *["--ignore-const-inputs"],
            *(["--limit-results", str(limit_results)] if limit_results is not None else []),
            *(["--query-timeout", str(query_timeout)] if query_timeout is not None else []),
            *(["--n-parallel", str(n_parallel)] if n_parallel is not None else []),
            *(
                ["--query-level-filtering" if query_level_filtering else "--no-query-level-filtering"]
                if query_level_filtering is not None
                else []
            ),
            *(["--allowed_reg_classes", str(allowed_reg_classes)] if allowed_reg_classes is not None else []),
            *(["--min-inputs", str(MIN_INPUTS)] if MIN_INPUTS is not None else []),
            *(["--max-inputs", str(MAX_INPUTS)] if MAX_INPUTS is not None else []),
            *(["--min-outputs", str(MIN_OUTPUTS)] if MIN_OUTPUTS is not None else []),
            *(["--max-outputs", str(MAX_OUTPUTS)] if MAX_OUTPUTS is not None else []),
            *(["--max-nodes", str(MAX_NODES)] if MAX_NODES is not None else []),
            *(["--min-nodes", str(min_nodes)] if min_nodes is not None else []),
            *(["--max-loads", str(MAX_LOADS)] if MAX_LOADS is not None else []),
            *(["--max-stores", str(MAX_STORES)] if MAX_STORES is not None else []),
            *(["--max-mems", str(MAX_MEMS)] if MAX_MEMS is not None else []),
            *(["--max-branches", str(MAX_BRANCHES)] if MAX_BRANCHES is not None else []),
            *(["--max-enc-footprint", str(MAX_ENC_FOOTPRINT)] if MAX_ENC_FOOTPRINT is not None else []),
            *(["--max-enc-weight", str(MAX_ENC_WEIGHT)] if MAX_ENC_WEIGHT is not None else []),
            *(["--min-enc-bits-left", str(MIN_ENC_BITS_LEFT)] if MIN_ENC_BITS_LEFT is not None else []),
            *(["--min-path-length", str(MIN_PATH_LENGTH)] if MIN_PATH_LENGTH is not None else []),
            *(["--max-path-length", str(MAX_PATH_LENGTH)] if MAX_PATH_LENGTH is not None else []),
            *(["--max-path-width", str(MAX_PATH_WIDTH)] if MAX_PATH_WIDTH is not None else []),
            *(["--min-iso-weight", str(block_min_iso_weight)] if block_min_iso_weight is not None else []),
            *(["--instr-predicates", str(INSTR_PREDICATES)] if INSTR_PREDICATES is not None else []),
            *(["--ignore-names", _csv_option(IGNORE_NAMES)] if IGNORE_NAMES is not None else []),
            *(["--ignore-op-types", _csv_option(IGNORE_OP_TYPES)] if IGNORE_OP_TYPES is not None else []),
            *(["--allowed-enc-sizes", *map(str, ALLOWED_ENC_SIZES)] if ALLOWED_ENC_SIZES is not None else []),
            *(["--xlen", str(xlen)] if xlen is not None else []),
            *(["--enable-variation-reuse-io"] if ENABLE_VARIATION_REUSE_IO else []),  # TODO: use FLT instead?
            *(["--halt-on-error"] if HALT_ON_ERROR else []),  # TODO: use FLT instead?
            *["--write-func"],
            # *["--write-func-fmt", WRITE_FUNC_FMT],
            # *["--write-func-flt", WRITE_FUNC_FLT],
            *["--write-sub"],
            # *["--write-sub-fmt", WRITE_SUB_FMT],
            # *["--write-sub-flt", WRITE_SUB_FLT],
            *["--write-io-sub"],
            # *["--write-io-sub-fmt", WRITE_IO_SUB_FMT],
            # *["--write-io-sub-flt", WRITE_IO_SUB_FLT],
            *["--write-tree"],
            # *["--write-tree-fmt", WRITE_TREE_FMT],
            # *["--write-treee-flt", WRITE_TREE_FLT],
            # *["--write-gen"],
            # *["--write-gen-fmt", WRITE_GEN_FMT],
            # *["--write-gen-flt", WRITE_GEN_FLT],
            *["--write-pie"],
            # *["--write-pie-fmt", WRITE_PIE_FMT],
            # *["--write-pie-flt", WRITE_PIE_FLT],
            *["--write-df"],
            # *["--write-df-fmt", WRITE_DF_FMT],
            # *["--write-df-flt", WRITE_DF_FLT],
            *["--write-index"],
            # *["--write-index-fmt", WRITE_INDEX_FMT],
            # *["--write-index-flt", WRITE_INDEX_FLT],
            *["--write-queries"],
            *["--write-query-metrics"],
        ]
        if partition_with_maxmiso and len(maxmiso_idxs) > 0:
            maxmiso_idxs_str = ",".join(map(str, maxmiso_idxs))
            args += ["--maxmisos", maxmiso_idxs_str]
        # args += ["--help"]
        logger.debug(">", " ".join(map(str, args)))
        subprocess.run(args, check=True)
        query_metrics_file = out_dir / "query_metrics.csv"
        query_metrics_df = pd.read_csv(query_metrics_file)
        query_metrics_df["func"] = func_name
        query_metrics_df["basic_block"] = bb_name
        combined_query_metrics_df = pd.concat([combined_query_metrics_df, query_metrics_df])

    if skipped and not index_files:
        raise BBIdentityError("No queryable choices remain after stage-32 coverage checks")
    combined_query_metrics_file = workdir / "combined_query_metrics.csv"
    combined_query_metrics_df.to_csv(combined_query_metrics_file, index=False)
    if new:
        combined_index_file = workdir / "index.yml"
    else:
        combined_index_file = workdir / "combined_index.yml"
    combine_args = [
        "python3",
        "-m",
        "tool.combine_index",
        *index_files,
        "--drop-duplicates",
        "--drop-name-isos",  # NEW
        *(["--progress"] if progress else []),
        *(["--sort-by", sort_by] if sort_by is not None else []),
        *(["--topk", str(topk)] if topk is not None else []),
        "--out",
        combined_index_file,
    ]
    if enable_venn:
        if len(index_files) in [2, 3]:
            venn_diagram_file = workdir / "venn.jpg"
            combine_args += ["--venn", venn_diagram_file]
    lightweight = _lightweight_exports(index_files)
    if not lightweight:
        combine_args += ["--sankey", workdir / "sankey.md"]
    overlaps_file = workdir / "overlaps.csv"
    combine_args += ["--overlaps", overlaps_file]
    # logger.debug("combine_args", combine_args)
    subprocess.run(combine_args, check=True)
    if encoding_policy == "cfu":
        from isaac_toolkit.generate.iss.cfu import validate_candidate

        data = yaml.safe_load(combined_index_file.read_text())
        if len(data["candidates"]) > 1024:
            raise ValueError("CFU candidate count exceeds the CUSTOM0 namespace")
        for candidate in data["candidates"]:
            validate_candidate(candidate["properties"])
            candidate["properties"]["EncodingPolicy"] = "cfu"
        combined_index_file.write_text(yaml.safe_dump(data))

    # TODO: index and cdsl should use the same instruction names?
    # names = [f"CUSTOM{i}" for i, candidate in enumerate(combined_index_data["candidates"])]
    # num_fused_instrs = [
    #     candidate["properties"]["#Instrs"] for i, candidate in enumerate(combined_index_data["candidates"])
    # ]
    # names_df = pd.DataFrame({"instr": names, "num_fused_instrs": num_fused_instrs})
    # names_df["instr_lower"] = names_df["instr"].apply(lambda x: x.lower())
    names_csv = workdir / "names.csv"
    assign_names(combined_index_file, inplace=True, csv=names_csv)

    _finish_query(sess, combined_index_file, names_csv, lightweight=lightweight, force=force)

    # gen_dir = Path(gen_dir) if gen_dir is not None else workdir / "gen"
    # gen_dir.mkdir(exist_ok=True)
    # generate_args = [
    #     combined_index_file,
    #     "--output",
    #     gen_dir,
    #     "--split",
    #     "--split-files",
    #     "--progress",
    #     "--inplace",  # TODO use gen/index.yml instead!
    # ]
    # generate_cdsl_args = [
    #     "python3",
    #     "-m",
    #     "tool.gen.cdsl",
    #     *generate_args,
    # ]
    # generate_flat_args = [
    #     "python3",
    #     "-m",
    #     "tool.gen.flat",
    #     *generate_args,
    # ]
    # generate_fuse_cdsl_args = [
    #     "python3",
    #     "-m",
    #     "tool.gen.fuse_cdsl",
    #     *generate_args,
    # ]
    # logger.debug("generate_cdsl_args", generate_cdsl_args)
    # logger.debug("generate_flat_args", generate_flat_args)
    # logger.debug("generate_fuse_cdsl_args", generate_fuse_cdsl_args)
    # subprocess.run(generate_cdsl_args, check=True)
    # subprocess.run(generate_flat_args, check=True)
    # subprocess.run(generate_fuse_cdsl_args, check=True)


def handle(args):
    assert args.session is not None
    session_dir = Path(args.session)
    assert session_dir.is_dir(), f"Session dir does not exist: {session_dir}"
    sess = Session.from_dir(session_dir)
    set_log_level(console_level=args.log, file_level=args.log)
    query_candidates_from_db(
        sess,
        workdir=args.workdir,
        label=args.label,
        stage=args.stage,
        force=args.force,
        progress=args.progress,
        query_config_yaml=args.query_config_yaml,
        limit_results=args.limit_results,
        query_timeout=args.query_timeout,
        query_level_filtering=args.query_level_filtering,
        n_parallel=args.n_parallel,
        MIN_PATH_LENGTH=args.min_path_length,
        MAX_PATH_LENGTH=args.max_path_length,
        MAX_PATH_WIDTH=args.max_path_width,
        IGNORE_NAMES=args.ignore_names,
        IGNORE_OP_TYPES=args.ignore_op_types,
        allowed_reg_classes=args.allowed_reg_classes,
        xlen=args.xlen,
        min_iso_weight=args.min_iso_weight,
        scale_iso_weight=args.scale_iso_weight,
        sort_by=args.sort_by,
        topk=args.topk,
        partition_with_maxmiso=False if os.getenv("ISAAC_DIRECT_CYPHER") == "1" else args.partition_with_maxmiso,
        encoding_policy=args.encoding_policy,
    )
    sess.save()


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log",
        default="info",
        choices=["critical", "error", "warning", "info", "debug"],
    )  # TODO: move to defaults
    parser.add_argument("--session", "--sess", "-s", type=str, required=True)
    parser.add_argument("--force", "-f", action="store_true")
    parser.add_argument("--workdir", type=str, default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--progress", action="store_true", default=None)
    parser.add_argument(
        "--n-parallel", type=int, default=None, help="Maximum graph export workers (positive; 1 forces serial export)"
    )
    parser.add_argument("--stage", type=int, default=8)
    parser.add_argument(
        "--query-level-filtering",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable query predicate and memory/branch filtering (backend default: enabled)",
    )
    parser.add_argument("--limit-results", type=int, default=None)
    parser.add_argument(
        "--query-timeout", type=float, default=None, help="Seconds per candidate query (YAML/backend default: 60)"
    )
    parser.add_argument("--min-path-length", type=int, default=None, help="Minimum edges per path")
    parser.add_argument("--max-path-length", type=int, default=None, help="Maximum edges per path")
    parser.add_argument("--max-path-width", type=int, default=None, help="Number of path slots (repetition allowed)")
    parser.add_argument("--ignore-names", default=None, help="Comma-separated instruction names to exclude during DFS")
    parser.add_argument("--ignore-op-types", default=None, help="Comma-separated operand types to exclude during DFS")
    parser.add_argument(
        "--allowed-reg-classes",
        "--allowed_reg_classes",
        type=int,
        default=None,
        help="Register-class mask: UNKNOWN=1, GPR=2, FPR=4, CSR=8",
    )
    parser.add_argument("--query-config-yaml", type=str, default=None)
    parser.add_argument("--encoding-policy", choices=["auto", "cfu"], default="auto")
    parser.add_argument("--xlen", type=int, default=32)
    parser.add_argument("--min-iso-weight", type=float, default=None)
    parser.add_argument("--scale-iso-weight", type=str, default="auto")
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--sort-by", type=str, default=None)
    parser.add_argument("--partition-with-maxmiso", type=str, default="auto")
    # TODO: !
    return parser


def main(argv):
    parser = get_parser()
    args = parser.parse_args(argv)
    handle(args)


if __name__ == "__main__":
    main(sys.argv[1:])
