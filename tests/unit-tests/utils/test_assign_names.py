import pandas as pd
import yaml

from isaac_toolkit.utils.assign_names import assign_names


def test_empty_index_preserves_names_schema(tmp_path):
    index = tmp_path / "index.yml"
    index.write_text("candidates: []\n")
    csv = tmp_path / "names.csv"
    assign_names(index, inplace=True, csv=csv)
    names = pd.read_csv(csv)
    assert names.empty
    assert list(names) == ["instr", "instr_lower", "idx", "num_fused_instrs"]
    assert yaml.safe_load(index.read_text()) == {"candidates": []}
