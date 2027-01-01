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
"""Resolve linker-map object paths against the compile database."""

from pathlib import Path

import pandas as pd
import pytest

from isaac_toolkit.generate.cdfg.memgraph import resolve_choice_source
from isaac_toolkit.session.artifact import TableArtifact
from isaac_toolkit.utils.bb_identity import BBIdentityError, compile_directory, linked_sources


def commands(*paths):
    return pd.DataFrame(
        [
            dict(
                directory="/build",
                command=f"clang -o CMakeFiles/{i}.dir/{Path(path).name}.obj -c {path}",
                file=path,
                file_resolved=path,
                file_name=Path(path).name,
            )
            for i, path in enumerate(paths)
        ]
    )


def owners(db, obj):
    return linked_sources(
        [
            TableArtifact("compile_commands.json", db, attrs={"kind": "compile_commands"}),
            TableArtifact("symbol_map", pd.DataFrame([dict(symbol="malloc_beebs", object_full=obj)])),
        ]
    )


def test_archive_object_resolves_to_full_source():
    db = commands("/bench/support/beebsc.c")
    choice = dict(func_name="malloc_beebs", file="beebsc.c")
    linked = owners(db, "beebsc.c.obj")
    assert linked == {"malloc_beebs": "/bench/support/beebsc.c"}
    assert resolve_choice_source(choice, db, linked) == "/bench/support/beebsc.c"
    assert resolve_choice_source(choice, db, {}) == "/bench/support/beebsc.c"


def test_duplicate_basenames_need_linker_evidence():
    db = commands("/a/beebsc.c", "/b/beebsc.c")
    choice = dict(func_name="malloc_beebs", file="beebsc.c")
    assert owners(db, "beebsc.c.obj") == {}
    with pytest.raises(BBIdentityError):
        resolve_choice_source(choice, db, {})
    linked = owners(db, "CMakeFiles/1.dir/beebsc.c.obj")
    assert resolve_choice_source(choice, db, linked) == "/b/beebsc.c"
    with pytest.raises(BBIdentityError):
        resolve_choice_source(dict(choice, file="/a/beebsc.c"), db, linked)


def test_archive_directory_only_for_expired_mlif_run(tmp_path):
    original = tmp_path / "runs/0/mlif/lib/embench"
    archive = tmp_path / "run/mlif/lib/embench"
    archive.mkdir(parents=True)
    row = dict(directory=str(original), file="/bench/support/beebsc.c")
    assert compile_directory(row, tmp_path / "sess") == str(archive)
    original.mkdir(parents=True)
    assert compile_directory(row, tmp_path / "sess") == str(original)
