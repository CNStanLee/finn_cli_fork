# Sparse MVU on SF-CSR weights (`MVAU_rtl` with `weight_format=sfcsr`)

A pure-RTL implementation of the matrix-vector unit for **folded layers with
sparse constant weights**. A folded MVU spends one step on every `PE x SIMD`
block of its weight matrix, also on the blocks that only hold zeros, and
unstructured sparsity hardly ever produces such blocks. This core keeps the
`PE x SIMD` multipliers but only stores and processes the nonzero weights, so
that a layer takes fewer cycles per input vector at the same folding.

## Weight format

The weight memory holds the weights in SF-CSR form (synapse-folded compressed
sparse rows, see `src/finn/util/sfcsr.py`). The multiplier of row `pe` of a
group of `PE` rows and of lane `lane` of the `SIMD` inputs per input word is a
*slot*. A slot handles the nonzero weights of its row that lie in the columns
of its lane, each stored as its value and the index of the input word it is
multiplied with. One word of the weight memory is one *beat*:

```
[ last | idx of slot PE*SIMD-1 ... idx of slot 0 | val of slot PE*SIMD-1 ... val of slot 0 ]
```

A group of rows takes as many beats as its fullest slot has nonzero weights, at
least one. Slots that run out of weights earlier carry a weight of zero, and
`last` marks the final beat of a group. A matrix without zeros takes exactly
the `(MH/PE) * (MW/SIMD)` steps of the dense schedule.

### Regrouped rows (`sfcsr_regroup`)

A group of rows waits for its fullest row, so that the slots of its other rows
are padded: with rows of very different numbers of nonzero weights, as pruning
leaves them, most slots of most beats can be empty. A row group therefore does
not have to consist of the `PE` consecutive rows of one output word. With
`sfcsr_regroup` every row keeps its position `pe` but may be computed in
another row group: the rows of every position are sorted by the beats they
need, and row group `g` computes the `g`-th of each. Rows with many nonzero
weights then share a row group, which takes the fewest beats among all such
regroupings (`finn.util.sfcsr.sfcsr_row_groups`). The weight memory keeps its
format; the core gets the output word of every position of every row group as
a parameter and puts its results back into order.

### Short indices (`sfcsr_short_index`)

The index of a weight is as long as it takes to select one of the `MW/SIMD`
input words, which for a deeply folded layer is longer than the weight
itself: 9 bits next to a 3-bit weight for 4608 inputs at `SIMD=12`. If the
weights are spread evenly, most of these bits are not needed. The input words
of an input vector are cut into *windows* of `sfcsr_window` consecutive words,
every row group spends the same number of beats on each window in turn, and a
weight only stores the place of its input word in the window of its beat
(`clog2(sfcsr_window)` bits). The core counts the windows by itself.

This takes weights of which no slot has more nonzero weights in a window than
there are beats for it. N:M sparsity along the lanes guarantees it: keep N of
every M inputs among the inputs `l, l+S, l+2S, ...` of every output, for a
stride `S` that `SIMD` divides. Every slot then has exactly `N*S/SIMD`
weights in every window of `M*S/SIMD` input words, no slot is ever padded,
and an index takes `clog2(M*S/SIMD)` bits: 2 bits for 1:4 at `SIMD=S`.

Weights that have lost some of these N weights, as quantization leaves them,
still fit: their slots are padded, and a row group takes the beats of full
windows where it could do with a few less. With `sfcsr_short_index=1` a layer
therefore uses the window with which its beats take the fewest bits
(`finn.util.sfcsr.cheapest_sfcsr_window`), among the windows whose beats stay
within the input words per input vector, which bound the cycles anyway, or
within `sfcsr_max_beats`. A layer keeps its full indices if no window saves
bits, as for weights pruned without such a pattern.

When the sparse layers are folded for the cycles of a throughput target, the
number of bits is not the measure. A short window makes the weight memory
narrow and deep and a long one wide and shallow, and which of the two costs
less depends on the memory. Every folding is then judged with every window
that shortens the indices within those cycles (`finn.util.sfcsr.sfcsr_windows`)
and with full indices, and `sfcsr_short_index=2` keeps the cheapest in
`sfcsr_window`. Short indices never make a layer slower than its target, and
more cycles never make its estimate larger.

### Reordered inputs (`sfcsr_reorder`)

Lane N:M weights of stride `S` only keep every slot full for a `SIMD` that
divides `S`. A throughput target can call for more: weights pruned for
`SIMD=12` (36 bits of 3-bit weights per row) lose the pattern at `SIMD=36`,
where the inputs of a group no longer share a lane, so that the slots are
padded and the indices get long. With `sfcsr_reorder = [S, M]` and a `SIMD`
of `K*S` the core reorders the inputs before it stores them: every window of
`M` input words is cut into `K*M` blocks of `S` lanes, numbered in the order of
the inputs, and lane block `b` of input word `t` of the window gets block
`M*b + t` (`finn.util.sfcsr.lane_block_order`). The `M` inputs of a group then
reach one lane in the `M` input words of a window, the weights hold N:M at the
stride `SIMD`, and they are stored for the inputs in that order. The network
computes the same; the core adds a buffer of two windows and `M+1` cycles of
latency, not cycles per input vector.

With `sparse_mvau_reorder` (default on), `SpecializeSparseMVAU` finds the
stride and the groups that the weights of a layer hold (`finn.util.lane_nm.find_lane_nm`)
and judges every folding at a `SIMD` that is a multiple of the stride with the
inputs in their order and reordered, taking the cheaper.

## Architecture

* **Input reordering** (with `sfcsr_reorder` only, `mvu_sfcsr_reorder`). A
  window of input words is collected while the previous one, reordered, is
  put out word by word: one input word in and one out per cycle. Placed and
  routed alone for windows of 4 words of 36 3-bit lanes it takes 172 LUTs and
  870 FFs (xcu55c, 5 ns); the LUT estimate counts 0.4 per bit of a window
  (`SFCSR_LUT_PER_REORDER_BIT`).
* **Activation memories.** The `MW/SIMD` words of an input vector are stored
  in one small memory per lane, which the `PE` slots of that lane read at the
  index of their weight. A slot therefore selects among input words by a
  memory address and needs no multiplexer over the inputs. Every slot has its
  own read port: a lane has a copy of its memory for every eight slots, in
  distributed RAM, or in block RAM (one per slot) once the two banks hold
  more bits than half a RAMB18.
* **Two banks.** The memories hold two input vectors: the next one is received
  while the current one is processed. An input vector takes the larger of
  `MW/SIMD` and its number of beats in cycles.
* **Pipeline.** Memory read, multiplication, an adder tree over the lanes with
  one register per level, and the accumulation over the beats of a group. The
  pipeline is free-running; an output queue absorbs the results in flight when
  the consumer applies back-pressure (same scheme as `mvu_vvu_axi.sv`).
* **Output reordering** (with `sfcsr_regroup` only). Every position has a
  small memory for its results of an input vector, written at the output word
  of the row and read word by word once all row groups are done. It has a
  bank for every input vector that can be in flight (two if an input vector
  takes more cycles than the latency of the pipeline and its `MH/PE` output
  words together) and takes the place of the output queue. The outputs of an
  input vector leave the core as one burst after its last row group, which
  adds up to the cycles of an input vector to the latency, not to the
  cycles per input vector.

## When to use it

| Requirement | Attribute / condition |
|---|---|
| RTL backend | `preferred_impl_style: rtl` (the node has to qualify for `MVAU_rtl`) |
| Sparse weight format | `weight_format: sfcsr` |
| Weights in an on-chip memory | `mem_mode: internal_decoupled` |
| Standalone thresholds | `noActivation = 1` (`standalone_thresholds: true` in the build config) |
| Static integer weights | initializer present, `runtime_writeable_weights = 0`, no `BIPOLAR` weights (which are never zero), no `binaryXnorMode` |
| Integer or `BIPOLAR` activations | `BIPOLAR` activations are multiplied as -1 and +1 |
| No tiling, pumping, MLO | `TH = 1`, `pumpedCompute = pumpedMemory = 0`, not a loop body with per-iteration weights |

The core pays off for layers that are folded along the outputs (`PE < MH`) and
have few nonzero weights per slot. With `PE = MH` there is a single group of
rows, which the dense MVU finishes in `MW/SIMD` steps as well. It has its own
datapath, so the limits of the DSP-based RTL MVU on the weight and activation
types do not apply: `SpecializeSparseMVAU` also switches layers that were
specialized to `MVAU_hls`.

Layer selection is **opt-in**, in one of two ways:

* Build config option `enable_sparse_mvau: true`: `SpecializeSparseMVAU`
  switches every `MVAU_hls`/`MVAU_rtl` that meets the requirements above and
  gains at least `sparse_mvau_min_speedup` (default 2) with this core. The
  gain of a layer is the ratio of its *multiplier time*, the product of its
  `PE x SIMD` multipliers and its cycles per input vector, as a dense layer to
  that as a sparse one.
  * With a folding derived from `target_fps`
    (`step_target_fps_parallelization`), the layers with sparse weights are
    folded anew after `SetFolding`, with SIMD limited by `mvau_wwidth_max` as
    for the dense folding. Fewer multipliers do not always make a layer
    smaller: every weight is stored with the index of its input word, and
    every slot reads the input words from a memory. The resources of a layer
    are therefore estimated, its LUTs and memories as LUTs (a LUT holds 64
    bits as distributed RAM, a RAMB18 18 kbit) and its DSPs. Among the
    foldings that keep the layer within the cycles per frame the network
    achieved and gain `sparse_mvau_min_speedup`, the sparse variant gets the
    one with the lowest estimate, and it only replaces a layer that is
    estimated to need at least as much. The throughput of the network stays
    the same. The transformer flow
    (`finn.builder.custom_step_library.transformer_adhoc.step_set_folding`)
    does the same after its folding YAML has been applied: the sparse layers
    keep the `resType` the YAML gives the dense `MVAU_rtl` (`dsp` gives them
    DSP multipliers, `auto` or `lut` LUT multipliers).
  * A folding from `folding_config_file` (`step_apply_folding_config`) is
    never changed, nor is the folding of the model if neither a
    `folding_config_file` nor `target_fps` is given. The gain is then how many
    times faster a layer gets, whatever its resources, and the layers that
    were not switched still limit the throughput.
  * With `sparse_mvau_regroup` (default on), the rows of a layer are regrouped
    wherever that takes fewer beats, in both cases.
  * With `sparse_mvau_short_index` (default on), a layer stores its weights
    with short indices where its weights allow it and that is cheaper, or with
    a fixed folding where it takes fewer bits of weight memory.
  * With `sparse_mvau_reorder` (default on), a layer with lane N:M weights of a
    stride that its `SIMD` is a multiple of reorders its inputs where that is
    cheaper, or with a fixed folding where it takes fewer beats.
  * The weight memory is as deep as the layer has cycles per input vector. Up
    to `sparse_mvau_lutram_depth` words (default 64, the depth of a LUT) a layer
    requests distributed RAM (`ram_style`), unless it asks for a certain memory.
    Synthesis left to itself puts a wide memory into block RAM from 28 words on,
    at an eighth of its capacity for 64 words, and a layer folded for the
    lowest estimate then took twice the slots to avoid it. The estimates count
    the memory that is requested.
* Per layer: `weight_format="sfcsr"` on an `MVAU_rtl` in the folding config
  file, with `"sfcsr_regroup": 1` for regrouped rows:

```json
"MVAU_rtl_0": {
    "weight_format": "sfcsr",
    "mem_mode": "internal_decoupled",
    "resType": "lut",
    "SIMD": 8,
    "PE": 4
}
```

## Training weights for it (`finn.util.lane_nm`)

Unstructured pruning leaves some slots of a row group with more weights than
the others, and the fullest slot sets the beats. Weights pruned to lane N:M
give every slot the same number of weights: no slot is padded, the layer takes
`N/M` of the cycles of the dense layer at the same folding, or the same cycles
with `N/M` of its multipliers, and the indices get short. `finn.util.lane_nm`
makes and checks such weights, in the shape a training framework holds them
(linear `(out, in)`, convolution `(out, in, kh, kw)`, reordered to FINN's
input order by itself):

1. **Pick the stride** `S`, the largest `SIMD` the layer may get. The folding
   limits `SIMD` by `mvau_wwidth_max` (default 36 bits of weights per row), so
   `default_stride(cols, M, weight_bits)` gives the largest stride within it
   that splits the inputs of a lane into groups of `M`, e.g. 8 for 64 inputs,
   1:4 and 4-bit weights. Every `SIMD` that divides `S` keeps all slots full.
2. **Mask while training**, after every optimizer step, the layers that will be
   folded (layers the folding unrolls go to the distributed-arithmetic MVU,
   for which any zero helps):

   ```python
   from finn.util.lane_nm import apply_lane_nm_

   for x, y in loader:
       loss = criterion(model(x), y)
       optimizer.zero_grad()
       loss.backward()
       optimizer.step()
       for layer, stride in folded_layers:  # e.g. Brevitas QuantConv2d / QuantLinear
           apply_lane_nm_(layer.weight, n=1, m=4, stride=stride)
   ```

   `lane_nm_mask(weight, n, m, stride, score=None)` returns the mask alone
   (torch on the device of the weight, or numpy) and keeps the `N` weights of
   the largest `score` in every group, by default their magnitudes.
3. **Check before export**: `check_lane_nm(weight, n, m, stride)` returns
   `ok`, the most nonzeros in any group, the density, and the *fill* for every
   `SIMD` that divides the stride, the share of the slots that do work in the
   beats of the sparse core: 1.0 for lane N:M weights. Random pruning to 25 %
   gives about 0.4 (`PE=4`) to 0.55 (`PE=1`) for 64 inputs at `SIMD=8`, but
   0.8 to 0.9 for 4608 inputs at `SIMD=12`, where the slots even out over many
   input words: layers with many inputs save fewer cycles by the pattern than
   layers with few, but just as many index bits.
4. **Build** with `enable_sparse_mvau: true` and a `target_fps`: the flow folds
   the sparse layers for the throughput of the network with the fewest
   resources, with short indices and regrouped rows by default.
5. **Read the report**: with `estimate_reports` among the outputs, the build
   writes `report/lane_nm_report.json`, for every MVAU its size, `PE`, `SIMD`,
   `op_type`, `weight_format`, the density of its weights, the finest lane N:M
   `pattern` they satisfy at its `SIMD` (`null` if none) and the `fill` of the
   slots at its folding. The same report is `model.analysis(lane_nm_report)`
   (`finn.analysis.fpgadataflow.lane_nm_report`) on any model with MVAUs.

```yaml
# build.yaml
target_fps: 100000
enable_sparse_mvau: true      # sparse_mvau_short_index and sparse_mvau_regroup default to true
standalone_thresholds: true
generate_outputs: [estimate_reports, stitched_ip]
```

## Node attributes

| Attribute | Default | Meaning |
|---|---|---|
| `weight_format` | `dense` | `sfcsr` selects this core |
| `resType` | `auto` | multipliers in LUTs (`lut`), DSPs (`dsp`) or left to synthesis (`auto`) |
| `sfcsr_regroup` | 0 | 1: compute the rows in regrouped row groups, see above |
| `sfcsr_short_index` | 0 | 1: index the weights within windows of input words if that takes fewer bits of weight memory; 2: with the window given in `sfcsr_window` (0: full indices), as the folding for a throughput target sets it; see above |
| `sfcsr_max_beats` | 0 | with `sfcsr_short_index=1`: beats per input vector that a layer may take to shorten its indices, if more than its input words and than its beats with full indices |
| `sfcsr_reorder` | `[]` | `[S, M]`: reorder every window of `M` input words by blocks of `S` lanes, see above; `SIMD` has to be a multiple of `S` and `MW` of `SIMD*M` |
| `sfcsr_beats`, `sfcsr_window`, `sfcsr_folding` | – | written by `MVAU_rtl.prepare_sfcsr(model)` and by the code generator: beats per input vector, input words per window (0: indices among all input words), and the `[PE, SIMD]` they were found for (followed by a 1 with regrouped rows, by a 2 and `sfcsr_max_beats` with short indices, or by a 4 and the window if that is given, and by a 3 and `sfcsr_reorder` with reordered inputs) |

`get_exp_cycles` returns `max(MW/SIMD, sfcsr_beats)` per input vector and the
weight memory has `sfcsr_beats` words of `PE*SIMD*(weight bits + index bits) + 1`
bits. As long as the beats have not been counted for the current folding, both
use the steps of the dense schedule as an upper bound. The LUT estimate follows the structure of the
datapath, with a base and a share per LUT multiplier fitted to the sweep below
(`SFCSR_LUT_BASE`, `SFCSR_LUT_PER_MULTIPLIER` in `matrixvectoractivation_rtl.py`).

## Files

| File | Role |
|---|---|
| `mvu_sfcsr_axi.sv` | the core with its AXI-stream interfaces, and the input reordering `mvu_sfcsr_reorder` |
| `mvu_sfcsr_axi_wrapper.v` | per-node wrapper template (`$...$` placeholders) |
| `tb/mvu_sfcsr_axi_tb.sv` | self-checking testbench: random sparse matrices converted to SF-CSR, random valid/ready patterns on all streams, a mid-stream reset and a throughput check (`xvlog -sv ../mvu_sfcsr_axi.sv mvu_sfcsr_axi_tb.sv && xelab mvu_sfcsr_axi_tb -s sim && xsim sim -R`) |

Generated per node into `code_gen_dir_ipgen`: `<node>_wrapper.v` (rendered
template), `memblock.dat` (weight memory image, one beat per line) and
`<node>_memstream_wrapper.v` (the memstream that plays it back).

## Results (`ci/cfg/microbenchmark_sparse.yml`, xczu7ev, 5 ns, out-of-context synthesis of the stitched node)

LUT / FF / DSP / RAMB18 and fmax (MHz) of the sparse core against the DSP-based RTL
MVAU and the HLS MVAU with streamed weights on identical random weight matrices
with 90 % unstructured sparsity. The weights of all variants are in block RAM.
`cycles` are the cycles per frame of 64 input vectors, which the RTL simulation
confirms for every run that includes it.

| activations x weights | MW x MH | PE, SIMD | variant | cycles | LUT / FF / DSP / RAMB18 | fmax |
|---|---|---|---|---|---|---|
| UINT4 x INT4 | 64x64 | 4, 4 | sparse | 4160 | 862 / 1253 / 0 / 4 | 546 |
| | | | dense RTL | 16384 | 494 / 947 / 4 / 2 | 492 |
| | | | dense HLS | 16384 | 906 / 1310 / 0 / 2 | 280 |
| UINT4 x INT4 | 64x64 | 4, 8 | sparse | 2944 | 1432 / 1887 / 0 / 7 | 516 |
| | | | dense RTL | 8192 | 766 / 1377 / 8 / 4 | 523 |
| | | | dense HLS | 8192 | 1445 / 1679 / 0 / 4 | 272 |
| UINT4 x INT4 | 64x64 | 8, 8 | sparse | 1664 | 2784 / 3677 / 0 / 13 | 368 |
| | | | dense RTL | 4096 | 1407 / 2615 / 16 / 8 | 374 |
| | | | dense HLS | 4096 | 2546 / 2836 / 0 / 8 | 261 |
| UINT4 x INT4 | 256x64 | 8, 16 | sparse | 2560 | 5175 / 6628 / 0 / 29 | 291 |
| | | | dense RTL | 8192 | 2526 / 4344 / 32 / 15 | 390 |
| | | | dense HLS | 8192 | 4875 / 4839 / 0 / 15 | 229 |
| INT8 x INT8 | 64x64 | 4, 8 | sparse, `resType: lut` | 3072 | 3365 / 3127 / 0 / 10 | 293 |
| | | | sparse, `resType: dsp` | 3072 | 890 / 1587 / 44 / 10 | 245 |
| | | | dense RTL | 8192 | 1175 / 2122 / 16 / 8 | 453 |
| | | | dense HLS | 8192 | 4072 / 2938 / 0 / 8 | 226 |

At the same folding the sparse core takes 1.7 to 3.9 times fewer cycles than
the dense schedule for these matrices, the more the more input words there are
per row group. With LUT multipliers it needs about as many LUTs as the HLS MVAU
(0.8 to 1.1 times) and 1.7 to 2.9 times those of the DSP-based RTL MVAU, which
in turn needs the DSPs. Its weight memory is wider by the input word
indices, which costs block RAM even though it holds fewer words.

The datapath does not depend on the sparsity, only the beats do: the 64x64
matrix at PE=4, SIMD=8 takes 6528 / 4544 / 2944 cycles with 50 / 75 / 90 % zero
weights at 1433 LUTs each.

The cycles can be traded for multipliers, which the folding derived from
`target_fps` does: with 4 x 4 multipliers the sparse core reaches about the
throughput (4160 cycles) for which the dense MVAUs need 8 x 8 (4096 cycles),
at 0.6 times the LUTs of the RTL MVAU and none of its 16 DSPs, and at a third of
the LUTs of the HLS MVAU.

### Example networks

`enable_sparse_mvau` with a folding derived from `target_fps` on the example
networks of `src/finn/benchmarking/dut` (standalone thresholds, xczu7ev, 5 ns),
each against the build without the option at the same `target_fps`. Layers are
switched in two of the seven networks:

| network | zero weights of its MVAUs | layers switched | with the option |
|---|---|---|---|
| cybersecurity MLP w2a2 | 90.6 % | 2 of 4 | out-of-context synthesis: 2711 instead of 5305 LUTs, 3672 instead of 6382 FFs, 16 instead of 22 RAMB18s, 281 instead of 278 MHz; 133 cycles per frame in the RTL simulation of both |
| ResNet-18 w3a3 (CIFAR-100) | 66.4 % | 2 of 21, with 89 % and 83 % zero weights | estimates: 1645 instead of 1893 RAMB18s, 59537 instead of 58286 LUTs |
| tfc-w2a2, cnv-w2a2, MobileNet-v1 w4a4, KWS MLP w3a3, VGG10 w4a4 | 16 % to 62 % | none | the same as without |

Regrouping the rows accounts for a part of this: without it
(`sparse_mvau_regroup: false`) the cybersecurity MLP takes 3018 LUTs, 4574 FFs
and 21 RAMB18s, as its first layer then needs 96 instead of 60 multipliers
and wider words in its weight memory.

A layer has to be very sparse to get smaller. A weight of `W` bits is stored
with an index of `I` bits, so that the weight memory only shrinks if the slots
of all SF-CSR beats together hold less than `W / (W + I)` of the weights of
the matrix. The first layer of tfc-w2a2 (69 % zero weights of 2 bits) takes
509 instead of 1015 LUTs on the sparse core with the fewest multipliers, but
15 instead of 7 RAMB18s, and is therefore kept as it is.

### Folded, unrolled or left dense

The cybersecurity MLP (90.6 % zero weights) built for two throughput targets
with the options that choose how its four MVAUs are implemented (xczu7ev,
5 ns, out-of-context synthesis of the stitched IP, cycles per frame from its
RTL simulation; every build verified against the Python model node by node
and as a stitched IP). `H`: HLS MVAU, `S`: sparse RTL MVU, `Sr`: with regrouped
rows, `D`: distributed-arithmetic RTL MVU (`finn-rtllib/mvu_da`), each with
PE x SIMD.

| `target_fps` | options | MVAUs | LUT | FF | RAMB18 | fmax (MHz) | cycles per frame |
|---|---|---|---|---|---|---|---|
| 1 M | none | H8x40 H1x32 H1x32 H1x1 | 5305 | 6382 | 22 | 278 | 133 |
| | `enable_sparse_mvau`, `sparse_mvau_regroup: false` | S4x24 H1x32 S1x4 H1x1 | 3018 | 4574 | 21 | 301 | 133 |
| | `enable_sparse_mvau` | Sr4x15 H1x32 S1x4 H1x1 | 2711 | 3672 | 16 | 281 | 133 |
| | `enable_da_mvau`, `da_mvau_unroll` | H8x40 H1x32 D64x64 D1x64 | 5413 | 6654 | 20 | 251 | 133 |
| | all of them | Sr4x15 H1x32 S1x4 D1x64 | 2738 | 3834 | 16 | 304 | 133 |
| 5 M | none | H32x40 H4x32 H4x32 H1x2 | 16781 | 19078 | 72 | 246 | 37 |
| | `enable_sparse_mvau` | Sr16x25 H4x32 Sr4x8 H1x2 | 9927 | 15980 | 78 | 210 | 37 |
| | `enable_da_mvau`, `da_mvau_unroll`, or all of them | D64x600 D64x64 D64x64 D1x64 | 9100 | 8721 | 0 | 266 | 32 |

At the lower target the layers are smallest folded on the sparse core: an
adder graph of all nonzero weights of the first layer would take more than
its few multipliers and its weight memory. The two small layers that
`da_mvau_unroll` unrolls there lose a block RAM or some LUTs, but need wider
stream converters, which leaves no gain in LUTs. At the higher target a
folded layer needs many multipliers, and the adder graphs of the fully
unrolled layers take fewer LUTs than any folded variant, no block RAM and no
HLS run: built without verification under the same load, the network of the
last row takes 1524 s instead of the 2684 s of the dense one (2620 s with the
sparse core for two of its layers). With all options every layer gets the
variant with the lowest estimate.

## Verification

* `tests/util/test_sfcsr.py` (no Vivado): the format against plain-loop
  references, round trips and the packing of beats into words.
* `tests/fpgadataflow/test_mvau_sfcsr.py` (no Vivado): constraints, sizes,
  estimates and the generated files of the node.
* `tests/fpgadataflow/test_fpgadataflow_mvau.py::test_fpgadataflow_rtl_mvau_sfcsr`:
  node-by-node and stitched-IP rtlsim against the ONNX reference, and the
  measured cycles against the estimate;
  `test_fpgadataflow_rtl_mvau_sfcsr_short_index` does the same for weights
  with N:M sparsity along the lanes and short indices.
* `tests/fpgadataflow/test_specialize_sparse_mvau.py`: which layers the build
  option switches and how it folds them, and builds of a pruned network up to
  the estimate reports (no Vivado) and up to a verified stitched IP.
