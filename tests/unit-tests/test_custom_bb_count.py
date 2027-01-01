import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC
from isaac_toolkit.analysis.static.llvm_bbs import count_instructions, custom_encodings


class TestCustomBBCount(unittest.TestCase):
    def test_exact_custom_instruction_only(self):
        decoder = Cs(CS_ARCH_RISCV, CS_MODE_RISCV32 | CS_MODE_RISCVC)
        # Compressed nop, custom39, ret.
        code = bytes.fromhex("0100 0b668686 67800000")
        with TemporaryDirectory() as tmp:
            dump = Path(tmp) / "dump"
            dump.write_text(" 1000110: 8686660b  custom39 a2, a2, s0, 0x3\n")
            words = custom_encodings(dump)
        start = 0x100010e
        self.assertEqual(count_instructions(decoder, code, start, words), 3)
        self.assertIsNone(count_instructions(decoder, code, start, {}))
        self.assertIsNone(count_instructions(decoder, code, start + 2, words))
        self.assertIsNone(count_instructions(decoder, code[:5], start, words))
        self.assertIsNone(count_instructions(decoder, code[:5] + b"\x80", start, words))
