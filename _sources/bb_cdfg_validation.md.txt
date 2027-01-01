# Checking ELF basic blocks against Memgraph CDFGs

`isaac_toolkit.backend.memgraph.annotate_bb_weights` validates counts before
copying profile weights onto the CDFG. The demo's CDFG script already invokes
this command after graph generation, so the check runs automatically.

The validator joins the ELF-derived `llvm_bbs_new` table to `BB` records in the
requested Memgraph session using function name and BB name. It counts `INSTR`
nodes directly, including nodes without DFG edges. Synthetic `input`, `constant`,
and `label` operand nodes are excluded. The node lookup also matches the graph's
module and compiler stage. This is a consistency check for a CDFG stage close
to assembly; equal counts do not prove that instruction semantics match.

The default permitted difference in either direction is:

```
abs(graph_nodes - elf_instructions) <= 5 + 0.10 * elf_instructions
```

For example, a 100-instruction ELF block permits 85 through 115 graph nodes.
An empty graph for a nonempty ELF block fails validation if the block is
selected or the selection is missing or empty. Otherwise the validator warns,
records `empty_graph`, and skips weight annotation for that block.
Duplicate ELF identities
or multiple graph blocks sharing a function/BB identity also fail, rather than
combining modules or compiler stages into a misleading count.

Every run records a `bb_cdfg_validation` table artifact containing both counts,
the difference and allowance, status, selected-block flag, graph modules and
stages. Validation covers cold blocks as well as executed blocks. Missing
selected blocks on either side fail. ELF blocks outside the exported compilation
units are recorded as `not_exported`; other graph blocks missing from the ELF
are recorded as `missing_elf` and produce a coverage warning, since earlier
compiler stages can contain blocks eliminated before linking.

By default, a count mismatch in a selected block stops the stage **before any
weight writes**. Count mismatches in unselected blocks produce a warning and
remain in the report with `severe=False`. Later compiler passes can move
instructions between blocks. If the selection is missing or empty, count
mismatches in any block stop the stage.
The CLI saves the diagnostic artifact in the session even on this failure.
Inspect the ELF, compiler stage, and database session label before proceeding.
The usual artifact replacement rules apply: rerun with `--force` to replace a
previous validation report.

For early compiler stages, `--warn-selected-count-mismatches` lets selected
blocks with nonempty graphs retain their ELF profile weights when counts
differ. The report keeps `status=mismatch` and sets `severe=False`. Missing,
empty or ambiguous selected blocks still fail. With no choices, count checks
remain strict.

The optional legacy switch `--skip-out-of-range-bbs` is available for older compilers. A selected ELF
block above the largest fixed ID in its imported function can be created
after export. If the same function and compilation have another usable
selected block, validation records `outside_stage` and the compilation ID.
Annotation and candidate queries skip that block. The original choices
and their profile weights are preserved. Missing IDs within the range
and missing functions still fail validation.

To change the tolerance or explicitly continue after logging mismatches:

```sh
python -m isaac_toolkit.backend.memgraph.annotate_bb_weights \
    --session /path/to/session --label my-cdfg-session --force \
    --absolute-tolerance 3 --relative-tolerance 0.20 --mismatch-action warn
```

The Python `annotate_bb_weights` function accepts the corresponding
`absolute_tolerance`, `relative_tolerance`, and `mismatch_action` arguments.
Warning mode annotates comparable blocks, including count mismatches, but skips
missing or ambiguous identities. A session with no comparable blocks is never
silently accepted: error mode stops and warning mode logs it.

## Fixed IDs and import receipts

Validation and annotation use the numeric ELF/CDFG `bb_id`. The CDFG's MIR name
may differ after block creation or renumbering and is retained only for diagnosis.
Each match is scoped to one module, function, stage and verified import. Ambiguous
identities cannot be waived with `--mismatch-action warn`; that option only
relaxes instruction-count validation.

CDFG generation records `cdfg_imports` receipts with ELF/compiler/command/source
and dependency hashes plus a graph signature. Inputs or graphs that changed,
missing receipts, old decoder tables, missing blocks and clone identities are
rejected. Re-run BB analysis, trace mapping, choices and CDFG generation after
updating the compiler/toolkit. Use `--stage` on annotation if several stages are
present. Later-created blocks are not guessed from neighboring numbers.

## Stage-32 instruction provenance

The demo enables `--track-provenance` on stage-32 imports. Use the ISAAC
LLVM build with `ENABLE_CDFG_PASS=ON`. Rebuild Clang and rerun the import if
the compiler does not recognize `-cdfg-provenance-file`. Set
`CDFG_TRACK_PROVENANCE=0` for the older demo behavior that skips eligible
out-of-range IDs. Other stages keep their existing behavior.

LLVM writes one JSON record per function under `sess/misc/cdfg-<compilation>.jsonl`.
The corresponding `cdfg_imports` row records the path and includes its digest
among the verified dependencies. Each record contains CFG changes, critical
edge splits, instruction movements and copies, and the final machine blocks
at assembly emission. Origin IDs are local to the function and compilation.
An origin of zero denotes an instruction without a tracked source.

For a missing selection the importer checks the original graph inventory,
final fixed ID, instruction count and RISC-V opcode sequence against the
linked ELF. It creates a separate query graph under the final ID only from
compatible operations in that block. It never unions the entire predecessor
and successor. The original CDFGs remain available for independent queries.
The derived BB has `projected=true` and a diagnostic name of the form
`%projected.92`. Query it using its fixed ID, for example `--basic-block %bb.92`.

An edge requires the original SSA operand and the same reaching definition
in the final physical registers. A changed definition, register clobber or
unproven input leaves an external operand. No edge traverses a PHI or joins
operations on mutually exclusive paths. Unknown, changed or repeated origins
are excluded from the projection. Unalignable blocks fail closed. This
mechanism recovers operations that end up in the same final machine block.
It does not speculate across branches that still separate final blocks.

Each recovered operation receives the final block's execution frequency and
its ELF weight divided by the full ELF instruction count. Unmapped positions
receive no credit. Inspect `origin_blocks` and zero-based `final_positions`
in `bb_cdfg_validation` and `OriginContext` and `InstructionOrigins` in candidate
indexes. In the huffbench example, positions 1 and 2 in fixed block 92
come from blocks 71 and 83. They form a single SLTIU-to-ADD path and
account for two fifths of block 92's measured weight.

## Linked object ownership

The symbol map identifies the object selected by the linker. The toolkit
matches its path against compiler `-o` outputs, including archive members
such as `beebsc.c.obj`. A unique match supplies the translation unit used
by selection, import, validation and queries. Older selections containing
only a filename are resolved against the compile database during import.
Ambiguous basenames require an unambiguous linked object.

For weak functions defined in several translation units, only the linked
copy receives ELF weights. The validation report lists `linked_source` and
`excluded_sources`. If all imported copies are excluded, an unselected
block is recorded as `not_linked`. A selected block without its linked copy
still fails. Without linker evidence, duplicate identities remain ambiguous.

If an MLIF temporary run directory has expired, imports with absolute
source paths can use the corresponding directory under the archived
`run/mlif` tree alongside the session. Receipts record both the original
directory and the replay directory.
