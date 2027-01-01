import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd

from isaac_toolkit.frontend.instr_trace import etiss


class TestEtissPayloads(unittest.TestCase):
    def test_decode(self):
        for operands in (True, False):
            for repeats in (1, 3):
                frame = pd.DataFrame({
                    "pc": [hex(i * 4) for i in range(repeats * 3)],
                    "rest": [" add # 01010101 [rd=1]", " add # 01010101 [rd=2]",
                             " sub # 0x00ff [rd=3 | imm=-2]"] * repeats,
                })
                ref = etiss.process_etiss_trace_df(frame.copy(), operands)
                result = etiss.process_repeated_etiss_trace_df(frame.copy(), operands)
                pd.testing.assert_frame_equal(ref, result)
                if operands and repeats > 1:
                    result.at[0, "operands"]["rd"] = 99
                    self.assertEqual(result.at[3, "operands"]["rd"], 1)

    def test_default_and_override(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            path.touch()
            for env, decoder, workers in [({}, etiss.process_repeated_etiss_trace_df, 4),
                                          ({"ISAAC_ETISS_REUSE_PAYLOADS": "0"}, etiss.process_etiss_trace_df, None)]:
                with patch.dict(etiss.os.environ, env, clear=True), patch.object(
                    etiss, "parse_instr_trace", side_effect=RuntimeError("captured")
                ) as parse:
                    with self.assertRaisesRegex(RuntimeError, "captured"):
                        etiss.load_instr_trace(None, path)
                    self.assertIs(parse.call_args.args[1], decoder)
                    self.assertEqual(parse.call_args.kwargs["num_workers"], workers)
