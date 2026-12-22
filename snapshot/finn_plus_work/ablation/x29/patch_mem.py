"""Weight memory model: which memstreams end up in distributed RAM, in the estimates and in the generated wrapper."""
import re, sys
R = sys.argv[1] + "/"


def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)


edit("src/finn/custom_op/fpgadataflow/memstream.py", [(
'''class MemStreamOp(HWCustomOp, ABC):
''',
'''def memstream_in_lutram(fpgapart: str, ram_style: str, depth: float, width: int) -> bool:
    """Return whether a memstream of ``depth`` words of ``width`` bits is distributed RAM.

    "auto" leaves the choice to synthesis. On UltraScale+ it follows the depth and the
    width: in out-of-context runs of memstream (U55C, Vivado 2022.2, 22 depths of 12 to 477
    words, 9 to 3073 bits wide) no memory below 28 words was put into block RAM, however
    wide, and from there on a memory was as soon as ``depth**2 * width`` reached 2**20 for a
    power of two and about 1.5 * 2**20 otherwise. This rule has the result of all runs but
    those of 29 x 1921 bits and reproduces the weight memories of the placed designs it was
    checked against. Other families are taken as block RAM, as before.
    """
    if ram_style != "auto":
        return ram_style == "distributed"
    if is_versal(fpgapart) or fpgapart[2] == "7":
        return False
    power_of_two = float(depth).is_integer() and int(depth) & (int(depth) - 1) == 0
    return depth < 28 or depth * depth * width < (1.0 if power_of_two else 1.45) * 2**20


class MemStreamOp(HWCustomOp, ABC):
'''), (
'''        cascade_height = cast("int", self.get_nodeattr("ram_cascade_height"))
        if cascade_height < 0:
            # a pumped memory holds twice the words at half the width
            words = sets * depth * (2 if pumped_memory else 1)
            cascade_height = memstream_cascade_height(fpgapart, ram_style, words)
''',
'''        # a pumped memory holds twice the words at half the width
        words = sets * depth * (2 if pumped_memory else 1)
        bits = -(-width // 2) if pumped_memory else width
        if ram_style == "auto" and memstream_in_lutram(fpgapart, ram_style, words, bits):
            # what synthesis would choose as well, but memstream.sv rounds the depth of a
            # distributed RAM up to a power of two: 24 words of 961 bits take 3384 LUTs,
            # 32 words 1939
            ram_style = "distributed"
        cascade_height = cast("int", self.get_nodeattr("ram_cascade_height"))
        if cascade_height < 0:
            cascade_height = memstream_cascade_height(fpgapart, ram_style, words)
''')])

edit("src/finn/custom_op/fpgadataflow/matrixvectoractivation.py", [(
'''from finn.custom_op.fpgadataflow.memstream import MemStreamOp
''',
'''from finn.custom_op.fpgadataflow.memstream import MemStreamOp, memstream_in_lutram
'''), (
'''    def uram_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
        """Estimate the number of URAMs used for weight storage."""
''',
'''    def _weights_in_lutram(self, fpgapart: str) -> bool:
        """Return whether the weights are held in a memstream of distributed RAM, by request
        or, with ``ram_style`` "auto", by the choice of synthesis."""
        return self.mem_mode == "internal_decoupled" and memstream_in_lutram(
            fpgapart, self.ram_style, *self._weight_memory_shape()
        )

    def uram_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
        """Estimate the number of URAMs used for weight storage."""
'''), (
'''    def bram_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
''',
'''    def bram_estimation(self, fpgapart: str) -> int:
'''), (
'''            (mmode == "internal_decoupled" and mstyle in ["distributed", "ultra"])
            or (mmode == "internal_embedded" and self.calc_wmem() <= 128)
''',
'''            (mmode == "internal_decoupled" and mstyle == "ultra")
            or self._weights_in_lutram(fpgapart)
            or (mmode == "internal_embedded" and self.calc_wmem() <= 128)
''')])

edit("src/finn/custom_op/fpgadataflow/hls/matrixvectoractivation_hls.py", [(
'''    def lut_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
''', '''    def lut_estimation(self, fpgapart: str) -> int:
'''), (
'''        mmode = self.mem_mode
        mstyle = self.ram_style
        if (mmode == "internal_decoupled" and mstyle == "distributed") or (
            mmode == "internal_embedded" and self.calc_wmem() <= 128
        ):
            c2 =''',
'''        if self._weights_in_lutram(fpgapart) or (
            self.mem_mode == "internal_embedded" and self.calc_wmem() <= 128
        ):
            c2 =''')])

edit("src/finn/custom_op/fpgadataflow/rtl/matrixvectoractivation_rtl.py", [(
'''    def _lut_estimation_sfcsr(self) -> int:
''', '''    def _lut_estimation_sfcsr(self, fpgapart: str) -> int:
'''), (
'''        if self.ram_style == "distributed":
            weight_luts = self.get_instream_width(1)''',
'''        if self._weights_in_lutram(fpgapart):
            weight_luts = self.get_instream_width(1)'''), (
'''            return self._lut_estimation_sfcsr()
''', '''            return self._lut_estimation_sfcsr(fpgapart)
'''), (
'''    def lut_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
''', '''    def lut_estimation(self, fpgapart: str) -> int:
'''), (
'''        mmode = self.get_nodeattr("mem_mode")
        mstyle = self.get_nodeattr("ram_style")
        if (mmode == "internal_decoupled" and mstyle == "distributed") or (
            mmode == "internal_embedded" and self.calc_wmem() <= 128
        ):
''',
'''        if self._weights_in_lutram(fpgapart) or (
            self.mem_mode == "internal_embedded" and self.calc_wmem() <= 128
        ):
'''), (
'''        * **weight memory** -- with `internal_decoupled` + `distributed`, or a
          small `internal_embedded` array, the weights live in LUTRAM.''',
'''        * **weight memory** -- with `internal_decoupled` + `distributed`, with
          `auto` for a shallow memory, or in a small `internal_embedded` array,
          the weights live in LUTRAM.''')])

s = open(R + "finn-rtllib/memstream/hdl/memstream.sv").read()
old = "data_t  Mem[SETS*DEPTH];"
assert s.count(old) == 2
s = s.replace(old, "data_t  Mem[MEM_DEPTH];")
old = "	typedef logic [ADDR_WIDTH-1:0]  addr_t;\n"
assert s.count(old) == 1
s = s.replace(old, old + '''
	// Synthesis splits a distributed RAM whose depth is not a power of two into smaller
	// primitives and a mux: 24 words take more LUTs than 32. Up to 128 words round up.
	localparam int unsigned  MEM_DEPTH =
		(RAM_STYLE == "distributed") && (SETS*DEPTH <= 128)? 2**ADDR_WIDTH : SETS*DEPTH;
''')
open(R + "finn-rtllib/memstream/hdl/memstream.sv", "w").write(s)
print("ok")
