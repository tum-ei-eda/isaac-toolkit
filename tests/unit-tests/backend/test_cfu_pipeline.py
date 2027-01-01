"""Simulate generated pipelines, including live-value alignment and handshakes."""

import hashlib
import json
import pickle
import random
import shutil
import subprocess

import pytest
import yaml

from isaac_toolkit.generate.hardware.cfu import generate, pipeline_settings
from tool.gen.tree_utils import Assignment, Cast, Declaration, Operation, Ref, Register, Statements, Constant


def reg(name):
    return Register("X", "gpr", children=[Ref(name)], out_types=["unsigned<32>"])


def op(name, *children):
    return Operation(name, children=children, out_types=["unsigned<32>"])


def tree():
    # Shared result, shorter side input, signed cast, shift masking, and wraparound.
    return Statements(
        children=[
            Declaration("unsigned<32>", children=[Ref("t"), op("ADD", reg("a"), reg("b"))]),
            Assignment(
                children=[
                    reg("rd"),
                    op(
                        "XOR",
                        op("MUL", Ref("t"), reg("a")),
                        op("SRA", Cast("signed<32>", children=[Ref("t")]), reg("b")),
                    ),
                ]
            ),
        ]
    )


def fixture(tmp_path, trees):
    candidates, entries = [], {}
    for i, item in enumerate(trees):
        source = tmp_path / f"op{i}.core_desc"
        source.write_text(f"fixture {i}\n")
        pickled = tmp_path / f"op{i}.pkl"
        pickled.write_bytes(pickle.dumps(item))
        props = {
            "InstrName": f"op{i}",
            "EncodingPolicy": "cfu",
            "OperandNames": ["rd", "a", "b"],
            "OperandDirs": ["OUT", "IN", "IN"],
            "OperandTypes": ["REG"] * 3,
            "OperandRegClasses": ["GPR"] * 3,
            "OperandEncBits": [5] * 3,
            **{k: 0 for k in ["#Loads", "#Stores", "#Mems", "#Branches", "#Terminators"]},
        }
        candidates.append({"properties": props, "artifacts": {"cdsl": str(source), "tree": str(pickled)}})
        entries[f"XIsaac.op{i}"] = {
            "function_id": i,
            "source_sha256": hashlib.sha256(source.read_text().rstrip("\n").encode()).hexdigest(),
            "operands": {"rd": "rd", "rs1": "a", "rs2": "b"},
            "code": ((i >> 3) << 25) | ((i & 7) << 12) | 11,
            "mask": 0xFE00707F,
        }
    index, manifest = tmp_path / "index.yml", tmp_path / "manifest.json"
    index.write_text(yaml.safe_dump({"candidates": candidates}))
    manifest.write_text(json.dumps({"schema": 1, "policy": "cfu", "opcode": 11, "xlen": 32, "instructions": entries}))
    return index, manifest


def config(tmp_path, budget=3):
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump({"pipeline": {"stage_budget": budget, "weights": {"MUL": 3}}}))
    return path


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"pipeline": {}},
        {"pipeline": {"stage_budget": True}},
        {"pipeline": {"stage_budget": 2, "weights": {"TYPO": 1}}},
        {"pipeline": {"stage_budget": 2, "weights": {"ADD": 0}}},
        {"pipeline": {"stage_budget": 2, "latency": 4}},
    ],
)
def test_invalid_config(tmp_path, data):
    path = tmp_path / "bad.yml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        pipeline_settings(path)


def test_oversized_operator(tmp_path):
    index, manifest = fixture(tmp_path, [tree()])
    with pytest.raises(ValueError, match="internal operator pipelining"):
        generate(index, manifest, tmp_path / "out", pipeline_config=config(tmp_path, 2))
    assert not (tmp_path / "out/cfu.sv").exists()


@pytest.mark.parametrize("budget", [None, 1, 3, 20])
def test_rtl_handshake_and_results(tmp_path, budget):
    if not shutil.which("iverilog") or not shutil.which("vvp"):
        pytest.skip("requires Icarus Verilog")
    narrow = Statements(
        children=[
            Assignment(
                children=[
                    reg("rd"),
                    op(
                        "ADD",
                        op(
                            "XOR",
                            Cast("unsigned<8>", children=[reg("a")]),
                            Cast("signed<32>", children=[Cast("signed<8>", children=[reg("b")])]),
                        ),
                        Constant(-3, out_types=["signed<32>"]),
                    ),
                ]
            )
        ]
    )
    index, manifest = fixture(
        tmp_path, [tree(), Statements(children=[Assignment(children=[reg("rd"), reg("a")])]), narrow]
    )
    cfg = None if budget is None else config(tmp_path, budget)
    if budget == 1:
        cfg.write_text("pipeline:\n  stage_budget: 1\n")
    report = generate(index, manifest, tmp_path / "out", pipeline_config=cfg)
    latency = report["response_latency_cycles"]
    if budget in (1, 3):
        assert latency >= 3
        assert report["instructions"]["XIsaac.op0"]["pipeline_register_bits"] > 0
    else:
        assert latency == 1
    rng = random.Random(491)
    vectors = [(0, 0), (0xFFFFFFFF, 31), (0x80000000, 32), (0x7FFFFFFF, 0xFFFFFFFF)]
    vectors += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(50)]
    calls = []
    for a, b in vectors:
        total = (a + b) & 0xFFFFFFFF
        signed = total if total < 0x80000000 else total - 0x100000000
        expected = ((total * a) ^ (signed >> (b & 31))) & 0xFFFFFFFF
        calls.append(f"check(0, 32'h{a:08x}, 32'h{b:08x}, 32'h{expected:08x});")
        calls.append(f"check(1, 32'h{a:08x}, 32'h{b:08x}, 32'h{a:08x});")
        signed_byte = (b & 255) if (b & 255) < 128 else (b & 255) - 256
        narrow_expected = (((a & 255) ^ signed_byte) - 3) & 0xFFFFFFFF
        calls.append(f"check(2, 32'h{a:08x}, 32'h{b:08x}, 32'h{narrow_expected:08x});")
    calls.append("check(1023, 32'h1234, 32'h5678, 0);")
    tb = """module tb;
reg clk=0; always #5 clk=~clk;
reg reset=1, cmd_valid=0, rsp_ready=0;
reg [9:0] cmd_payload_function_id=0;
reg [31:0] cmd_payload_inputs_0=0,cmd_payload_inputs_1=0;
wire cmd_ready,rsp_valid; wire [31:0] rsp_payload_outputs_0;
Cfu dut(.*);
task check(input [9:0] id, input [31:0] a,b,expected);
integer cycle; begin
 @(negedge clk); if(!cmd_ready) $fatal(1,"not ready");
 cmd_valid=1; cmd_payload_function_id=id; cmd_payload_inputs_0=a; cmd_payload_inputs_1=b;
 @(posedge clk); #1;
 for(cycle=1;cycle<LATENCY;cycle=cycle+1) begin
  if(rsp_valid || cmd_ready) $fatal(1,"early response/acceptance");
  @(negedge clk); cmd_payload_inputs_0=$random;cmd_payload_inputs_1=$random;cmd_payload_function_id=1023;
  @(posedge clk); #1;
 end
 if(!rsp_valid || rsp_payload_outputs_0!==expected) $fatal(1,"result id=%d got=%h expected=%h",id,rsp_payload_outputs_0,expected);
 // Leave cmd_valid asserted: it must not be accepted while response is blocked.
 repeat(3) begin
  @(negedge clk); cmd_payload_inputs_0=$random;
  @(posedge clk); #1;
  if(cmd_ready || !rsp_valid || rsp_payload_outputs_0!==expected) $fatal(1,"response not held");
 end
 @(negedge clk);cmd_valid=0;rsp_ready=1;
 @(posedge clk);#1;
 if(rsp_valid) $fatal(1,"response not consumed");
 @(negedge clk);rsp_ready=0;
end endtask
initial begin
 repeat(2) @(negedge clk);reset=0;
 CALLS
 // Keep command valid and response ready high across a stream of transactions.
 @(negedge clk);cmd_valid=1;rsp_ready=1;cmd_payload_function_id=1;
 for(integer sample=0;sample<20;sample=sample+1) begin
  cmd_payload_inputs_0=sample;
  while(!cmd_ready) @(negedge clk);
  @(posedge clk);#1;
  for(integer wait_cycle=1;wait_cycle<LATENCY;wait_cycle=wait_cycle+1) begin
   if(rsp_valid) $fatal(1,"early stream response");
   @(posedge clk);#1;
  end
  if(!rsp_valid || rsp_payload_outputs_0!==sample) $fatal(1,"stream result");
  @(negedge clk);
 end
 cmd_valid=0;
 @(posedge clk);#1;
 @(negedge clk);rsp_ready=0;
 // Reset during an operation or pending response must discard it.
 @(negedge clk);cmd_valid=1;cmd_payload_function_id=0;
 @(posedge clk);#1;
 @(negedge clk);reset=1;cmd_valid=0;
 @(posedge clk);#1;if(rsp_valid || cmd_ready) $fatal(1,"reset");
 @(negedge clk);reset=0;
 repeat(LATENCY+2) begin @(posedge clk);#1;if(rsp_valid) $fatal(1,"stale response");end
 check(1,32'habcdef01,0,32'habcdef01);
 $display("PASS");$finish;
end
initial begin #100000;$fatal(1,"timeout");end
endmodule
""".replace("LATENCY", str(latency)).replace("CALLS", "\n".join(calls))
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
        check=True,
        capture_output=True,
    )
    result = subprocess.run(["vvp", str(tmp_path / "sim")], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_native_yosys_frontend(tmp_path):
    yosys = shutil.which("yosys")
    if yosys is None:
        pytest.skip("requires Yosys")
    index, manifest = fixture(tmp_path, [tree()])
    generate(index, manifest, tmp_path / "out", pipeline_config=config(tmp_path))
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


def test_reproducible_cli(tmp_path):
    import os
    import sys

    index, manifest = fixture(tmp_path, [tree()])
    cfg = config(tmp_path)
    for seed in (1, 42):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "isaac_toolkit.generate.hardware.cfu",
                "--index",
                str(index),
                "--manifest",
                str(manifest),
                "--output",
                str(tmp_path / str(seed)),
                "--pipeline-config",
                str(cfg),
            ],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            check=True,
        )
    for filename in ("cfu.sv", "cfu_rtl.json"):
        assert (tmp_path / "1" / filename).read_bytes() == (tmp_path / "42" / filename).read_bytes()
