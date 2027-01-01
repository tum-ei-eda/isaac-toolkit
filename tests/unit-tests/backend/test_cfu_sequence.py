"""Exercise sequence allocation and generated RTL, including pipeline composition."""

import json
import pickle
import random
import shutil
import subprocess

import pytest
import yaml

from isaac_toolkit.generate.hardware.cfu_sequence import generate, ERROR_RESULT
from tool.gen.tree_utils import Assignment, Operation, Register, Ref, Statements


def reg(name):
    return Register("X", "gpr", children=[Ref(name)], out_types=["unsigned<32>"])


def op(name, *args):
    return Operation(name, children=args, out_types=["unsigned<32>"])


def candidates(root):
    trees = [
        op("XOR", op("ADD", reg("a"), reg("b")), reg("c")),
        op("MUL", op("ADD", op("XOR", reg("a"), reg("b")), reg("c")), reg("d")),
    ]
    records = []
    for name, count, expression in zip(["ADD_XOR3", "XOR_ADD_MUL4"], [3, 4], trees):
        source, tree = root / (name + ".core_desc"), root / (name + ".pkl")
        args = ["a", "b", "c", "d"][:count]
        # This semantic source is provenance, not an encodable 3/4-source R-type instruction.
        source.write_text(
            "// Fused pure RISC-V DAG\n" + ("rd = (a + b) ^ c;\n" if count == 3 else "rd = ((a ^ b) + c) * d;\n")
        )
        tree.write_bytes(pickle.dumps(Statements(children=[Assignment(children=[reg("rd"), expression])])))
        records.append(
            {
                "properties": {
                    "InstrName": name,
                    "EncodingPolicy": "cfu_sequence",
                    "OperandNames": ["rd"] + args,
                    "OperandDirs": ["OUT"] + ["IN"] * count,
                    "OperandTypes": ["REG"] * (count + 1),
                    "OperandRegClasses": ["GPR"] * (count + 1),
                    "OperandEncBits": [5] * (count + 1),
                    **{field: 0 for field in ["#Loads", "#Stores", "#Mems", "#Branches", "#Terminators"]},
                },
                "artifacts": {"tree": str(tree), "cdsl": str(source)},
            }
        )
    index = root / "index.yml"
    index.write_text(yaml.safe_dump({"candidates": records}))
    return index


def test_allocation_stable_and_fail_closed(tmp_path):
    index = candidates(tmp_path)
    manifest = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match="allocate"):
        generate(index, manifest, tmp_path / "out")
    first = generate(index, manifest, tmp_path / "out", allow_new=True)
    assert [v["prepare_id"] for v in first["operations"].values()] == [0, 2]
    subset = yaml.safe_load(index.read_text())
    subset["candidates"] = subset["candidates"][1:]
    index.write_text(yaml.safe_dump(subset))
    second = generate(index, manifest, tmp_path / "filtered")
    assert second["operations"]["XIsaac.XOR_ADD_MUL4"]["execute_id"] == 3
    (tmp_path / "XOR_ADD_MUL4.core_desc").write_text("changed behavior")
    original = manifest.read_bytes()
    with pytest.raises(ValueError, match="changed after allocation"):
        generate(index, manifest, tmp_path / "bad", allow_new=True)
    assert manifest.read_bytes() == original
    assert not (tmp_path / "bad").exists()


def test_collision_and_policy_rejection(tmp_path):
    index = candidates(tmp_path)
    manifest = tmp_path / "manifest.json"
    generate(index, manifest, tmp_path / "out", allow_new=True)
    data = json.loads(manifest.read_text())
    data["operations"]["XIsaac.XOR_ADD_MUL4"]["prepare_id"] = 0
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="colliding"):
        generate(index, manifest, tmp_path / "bad")
    data["policy"] = "cfu"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unsupported"):
        generate(index, manifest, tmp_path / "bad")


@pytest.mark.parametrize(
    "field,value",
    [
        ("#Loads", 1),
        ("#Stores", 1),
        ("#Branches", 1),
        ("EncodingPolicy", "cfu"),
        ("OperandDirs", ["OUT", "INOUT", "IN", "IN"]),
    ],
)
def test_invalid_candidates(tmp_path, field, value):
    index = candidates(tmp_path)
    data = yaml.safe_load(index.read_text())
    data["candidates"][0]["properties"][field] = value
    index.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        generate(index, tmp_path / "manifest.json", tmp_path / "out", allow_new=True)
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("budget", [None, 1, 3])
def test_protocol_rtl(tmp_path, budget):
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        pytest.skip("requires Icarus Verilog")
    index = candidates(tmp_path)
    cfg = None
    if budget is not None:
        cfg = tmp_path / "pipeline.yml"
        cfg.write_text(
            yaml.safe_dump({"pipeline": {"stage_budget": budget, "weights": {"MUL": 3} if budget == 3 else {}}})
        )
    report = generate(index, tmp_path / "manifest.json", tmp_path / "out", pipeline_config=cfg, allow_new=True)
    latency = report["operations"]["XIsaac.ADD_XOR3"]["execute_latency_cycles"]
    assert latency == {None: 1, 1: 3, 3: 2}[budget]
    calls = []
    rng = random.Random(791)
    for i in range(60):
        a, b, c, d = [rng.getrandbits(32) for _ in range(4)]
        f3 = ((a + b) ^ c) & 0xFFFFFFFF
        f4 = (((a ^ b) + c) * d) & 0xFFFFFFFF
        calls += [
            f"check(0,32'h{a:08x},32'h{b:08x},0,1);",
            f"check(1,32'h{c:08x},32'hdeadbeef,32'h{f3:08x},LATENCY);",
            f"check(2,32'h{a:08x},32'h{b:08x},0,1);",
            f"check(3,32'h{c:08x},32'h{d:08x},32'h{f4:08x},LATENCY);",
        ]
    tb = """module tb;
reg clk=0;always #5 clk=~clk;
reg reset=1,cmd_valid=0,rsp_ready=0;
reg [9:0] cmd_payload_function_id=0;
reg [31:0] cmd_payload_inputs_0=0,cmd_payload_inputs_1=0;
wire cmd_ready,rsp_valid;wire [31:0] rsp_payload_outputs_0;
Cfu dut(.*);
task check(input [9:0] id,input [31:0] a,b,expected,input integer latency);
integer cycle;begin
 @(negedge clk); if(!cmd_ready) $fatal(1,"not ready");
 cmd_valid=1;cmd_payload_function_id=id;cmd_payload_inputs_0=a;cmd_payload_inputs_1=b;
 @(posedge clk);#1;
 for(cycle=1;cycle<latency;cycle=cycle+1) begin
  if(rsp_valid||cmd_ready) $fatal(1,"early response or acceptance");
  @(negedge clk);cmd_payload_inputs_0=$random;cmd_payload_inputs_1=$random;cmd_payload_function_id=0;
  @(posedge clk);#1;
 end
 if(!rsp_valid||rsp_payload_outputs_0!==expected) $fatal(1,"id %d got %h expected %h",id,rsp_payload_outputs_0,expected);
 repeat(3) begin
  @(negedge clk);cmd_payload_inputs_0=$random;cmd_payload_inputs_1=$random;
  @(posedge clk);#1;
  if(cmd_ready||!rsp_valid||rsp_payload_outputs_0!==expected) $fatal(1,"backpressure");
 end
 @(negedge clk);cmd_valid=0;rsp_ready=1;
 @(posedge clk);#1;if(rsp_valid) $fatal(1,"response not consumed");
 @(negedge clk);rsp_ready=0;
end endtask
task do_reset;begin
 @(negedge clk);reset=1;cmd_valid=0;
 @(posedge clk);#1;
 if(rsp_valid||cmd_ready||dut.protocol_error||dut.prepared_valid) $fatal(1,"reset state");
 @(negedge clk);reset=0;
 repeat(LATENCY+2) begin @(posedge clk);#1;if(rsp_valid) $fatal(1,"stale completion");end
end endtask
initial begin
 repeat(2) @(negedge clk);reset=0;
 check(1,0,0,ERROR,1);
 if(!dut.protocol_error) $fatal(1,"missing diagnostic");
 do_reset();
 // Preparation overwrites the slot, including its operation tag.
 check(0,5,6,0,1);check(2,9,8,0,1);
 check(1,7,0,ERROR,1);check(3,7,6,ERROR,1);
 do_reset();
 check(0,5,6,0,1);check(0,7,8,0,1);check(1,9,0,6,LATENCY);
 check(1,9,0,ERROR,1);
 do_reset();
 // Unknown functions acknowledge zero and preserve the slot.
 check(0,5,6,0,1);check(1023,0,0,0,1);check(1,7,0,12,LATENCY);
 do_reset();
 CALLS
 if(dut.protocol_error) $fatal(1,"unexpected protocol error");
 // Reset after preparation invalidates it.
 check(0,1,2,0,1);do_reset();check(1,3,0,ERROR,1);do_reset();
 // Reset while compute/response is pending cancels it.
 check(0,1,2,0,1);
 @(negedge clk);cmd_valid=1;cmd_payload_function_id=1;cmd_payload_inputs_0=3;
 @(posedge clk);#1;do_reset();check(1,3,0,ERROR,1);do_reset();
 $display("PASS");$finish;
end
initial begin #200000;$fatal(1,"timeout");end
endmodule
""".replace("CALLS", "\n".join(calls)).replace("LATENCY", str(latency)).replace("ERROR", f"32'h{ERROR_RESULT:08x}")
    (tmp_path / "tb.sv").write_text(tb)
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-s",
            "tb",
            "-o",
            str(tmp_path / "sim"),
            str(tmp_path / "out/cfu.sv"),
            str(tmp_path / "tb.sv"),
        ],
        capture_output=True,
        check=True,
    )
    result = subprocess.run(["vvp", str(tmp_path / "sim")], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_sequence_synthesis(tmp_path):
    yosys = shutil.which("yosys")
    if yosys is None:
        pytest.skip("requires pinned Yosys frontend")
    index = candidates(tmp_path)
    cfg = tmp_path / "pipeline.yml"
    cfg.write_text("pipeline:\n  stage_budget: 1\n")
    generate(index, tmp_path / "manifest.json", tmp_path / "out", pipeline_config=cfg, allow_new=True)
    result = subprocess.run(
        [
            yosys,
            "-Q",
            "-T",
            "-p",
            f"read_verilog -sv {tmp_path}/out/cfu.sv; hierarchy -check -top Cfu; proc; opt; check -assert",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_pipeline_rejects_without_allocating(tmp_path):
    index = candidates(tmp_path)
    cfg = tmp_path / "pipeline.yml"
    cfg.write_text("pipeline:\n  stage_budget: 1\n  weights:\n    MUL: 3\n")
    with pytest.raises(ValueError, match="internal operator pipelining"):
        generate(index, tmp_path / "manifest.json", tmp_path / "out", pipeline_config=cfg, allow_new=True)
    assert not (tmp_path / "manifest.json").exists()
    assert not (tmp_path / "out").exists()
