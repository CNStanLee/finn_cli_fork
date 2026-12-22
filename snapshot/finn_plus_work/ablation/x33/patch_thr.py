import sys
R = sys.argv[1] + "/"
P = "src/finn/custom_op/fpgadataflow/rtl/thresholding_rtl.py"


def edit(path, pairs):
    s = open(R + path).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old)
        s = s.replace(old, new)
    open(R + path, "w").write(s)


edit(P, [(
'''    def _get_memory_estimate_details(
        self,
    ) -> tuple[dict[str, int], dict[str, float], dict[str, int]]:
        """Return resource count, used bits and allocated capacity by memory type.

        Returns:
''',
'''    def _get_memory_estimate_details(
        self, fpgapart: str | None = None
    ) -> tuple[dict[str, int], dict[str, float], dict[str, int]]:
        """Return resource count, used bits and allocated capacity by memory type.

        Without depth triggers synthesis chooses the memories. On UltraScale+ it puts those of
        at least :data:`THRESHOLD_BRAM_MIN_BITS` into block RAM: the units of a placed
        ResNet-18 and of six JSC classifiers have the RAMB18s of this rule, apart from
        thresholds that are the same for all channels, which need no memory. Without a part
        the smallest waste decides, as on Versal.

        Args:
            fpgapart: Target FPGA part.

        Returns:
'''), (
'''        for mem_cfg in self.get_pe_mem_geometries():
            (width, depth) = mem_cfg
            primitives = mem_primitives_versal
''',
'''        by_size = (
            fpgapart is not None
            and not is_versal(fpgapart)
            and depth_trigger_bram == depth_trigger_uram == 0
        )
        for mem_cfg in self.get_pe_mem_geometries():
            (width, depth) = mem_cfg
            if by_size:
                if width * depth >= THRESHOLD_BRAM_MIN_BITS:
                    # the widest SDP aspect ratio of a RAMB18 with this depth
                    ratio = next((w for d, w in RAMB18_ASPECT_RATIOS if depth <= d), None)
                    count = (
                        math.ceil(width / ratio) if ratio else width * math.ceil(depth / 16384)
                    )
                    res_type, size = "BRAM", 18 * 1024
                else:
                    count, res_type, size = width * math.ceil(depth / 64), "LUTRAM", 64
                res_dict[res_type] = res_dict.get(res_type, 0) + pe * count
                used_bits[res_type] = used_bits.get(res_type, 0) + pe * width * depth
                capacity_bits[res_type] = capacity_bits.get(res_type, 0) + pe * count * size
                continue
            primitives = mem_primitives_versal
'''), (
'''    def get_memory_estimate(self) -> dict[str, int]:
        """Return the memory estimate for this node."""
        res_dict, _, _ = self._get_memory_estimate_details()
        return res_dict

    def bram_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
        """Return the number of BRAMs required for this node."""
        return self.get_memory_estimate().get("BRAM", 0)

    def uram_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
        """Return the number of URAMs required for this node."""
        return self.get_memory_estimate().get("URAM", 0)

    def lut_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
        """Return the number of LUTs required for this node."""
        return self.get_memory_estimate().get("LUTRAM", 0)

    def bram_efficiency_estimation(self, fpgapart: str) -> float:  # noqa: ARG002
        """Return BRAM parameter storage efficiency for this node."""
        _, used_bits, capacity_bits = self._get_memory_estimate_details()
''',
'''    def get_memory_estimate(self, fpgapart: str | None = None) -> dict[str, int]:
        """Return the memory estimate for this node."""
        res_dict, _, _ = self._get_memory_estimate_details(fpgapart)
        return res_dict

    def bram_estimation(self, fpgapart: str) -> int:
        """Return the number of BRAMs required for this node."""
        return self.get_memory_estimate(fpgapart).get("BRAM", 0)

    def uram_estimation(self, fpgapart: str) -> int:
        """Return the number of URAMs required for this node."""
        return self.get_memory_estimate(fpgapart).get("URAM", 0)

    def lut_estimation(self, fpgapart: str) -> int:
        """Return the number of LUTs required for this node: its distributed RAM and a
        comparator per output bit and PE."""
        comparators = (
            self.pe
            * self.get_output_datatype().bitwidth()
            * self.get_input_datatype(1).bitwidth()
        )
        return int(self.get_memory_estimate(fpgapart).get("LUTRAM", 0) + comparators)

    def bram_efficiency_estimation(self, fpgapart: str) -> float:
        """Return BRAM parameter storage efficiency for this node."""
        _, used_bits, capacity_bits = self._get_memory_estimate_details(fpgapart)
'''), (
'''    def uram_efficiency_estimation(self, fpgapart: str) -> float:  # noqa: ARG002
        """Return URAM parameter storage efficiency for this node."""
''',
'''    def uram_efficiency_estimation(self, fpgapart: str) -> float:
        """Return URAM parameter storage efficiency for this node."""
'''), (
'''        # for narrow data types on Versal devices.
        _, used_bits, capacity_bits = self._get_memory_estimate_details()
''',
'''        # for narrow data types on Versal devices.
        _, used_bits, capacity_bits = self._get_memory_estimate_details(fpgapart)
''')])
print("ok")
