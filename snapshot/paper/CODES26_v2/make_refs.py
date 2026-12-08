"""Write refs.tex: the reference list in the order of first citation in the section files.

The entries are those of the previous draft (same wording), plus the ones added in this revision.
Run after editing the sections:  python3 make_refs.py
"""
import re
from pathlib import Path

HERE = Path(__file__).parent
ORDER = ["sec1_intro.tex", "contrib_large.tex", "sec2_background.tex", "sec3_method.tex", "sec4_experiments.tex",
         "sec5_conclusion.tex"]

REFS = {
    "krizhevsky2017imagenet": r"A.~Krizhevsky, I.~Sutskever, and G.~E. Hinton, ``Imagenet classification with deep convolutional neural networks,'' \emph{Communications of the ACM}, vol.~60, no.~6, pp. 84--90, 2017.",
    "xia2011fpga": r"F.~Xia, Y.~Dou, G.~Lei, and Y.~Tan, ``{FPGA} accelerator for protein secondary structure prediction based on the gor algorithm,'' \emph{BMC bioinformatics}, vol.~12, no. Suppl 1, p.~S5, 2011.",
    "duarte2018fast": r"J.~Duarte, S.~Han, P.~Harris, S.~Jindariani, E.~Kreinar, B.~Kreis, J.~Ngadiuba, M.~Pierini, R.~Rivera, N.~Tran et~al., ``Fast inference of deep neural networks in {FPGAs} for particle physics,'' \emph{Journal of instrumentation}, vol.~13, no.~07, p. P07027, 2018.",
    "han2015deep": r"S.~Han, H.~Mao, and W.~J. Dally, ``Deep compression: Compressing deep neural networks with pruning, trained quantization and huffman coding,'' \emph{arXiv preprint arXiv:1510.00149}, 2015.",
    "zhang2020sparch": r"Z.~Zhang, H.~Wang, S.~Han, and W.~J. Dally, ``Sparch: Efficient architecture for sparse matrix multiplication,'' in \emph{2020 IEEE International Symposium on High Performance Computer Architecture (HPCA)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2020, pp. 261--274.",
    "zhang2021gamma": r"G.~Zhang, N.~Attaluri, J.~S. Emer, and D.~Sanchez, ``Gamma: Leveraging gustavson's algorithm to accelerate sparse matrix multiplication,'' in \emph{Proceedings of the 26th ACM International Conference on Architectural Support for Programming Languages and Operating Systems}, 2021, pp. 687--701.",
    "zhang2022asa": r"C.~Zhang, M.~Bremer, C.~Chan, J.~Shalf, and X.~Guo, ``{ASA}: Accelerating sparse accumulation in column-wise {SpGEMM},'' \emph{ACM Transactions on Architecture and Code Optimization (TACO)}, vol.~19, no.~4, pp. 1--24, 2022.",
    "munoz2023flexagon": r"F.~Mu{\~n}oz-Mart{\'\i}nez, R.~Garg, M.~Pellauer, J.~L. Abell{\'a}n, M.~E. Acacio, and T.~Krishna, ``Flexagon: A multi-dataflow sparse-sparse matrix multiplication accelerator for efficient {DNN} processing,'' in \emph{Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3}, 2023, pp. 252--265.",
    "luo2024sparm": r"S.~Luo, B.~Wang, Y.~Shi, X.~Zhang, Q.~Xue, and S.~Ma, ``Sparm: A sparse matrix multiplication accelerator supporting multiple dataflows,'' in \emph{2024 IEEE 35th International Conference on Application-specific Systems, Architectures and Processors (ASAP)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2024, pp. 122--130.",
    "weng2025amigolut": r"O.~Weng, M.~Andronic, D.~Zuberi, J.~Chen, C.~Geniesse, G.~A. Constantinides, N.~Tran, N.~J. Fraser, J.~M. Duarte, and R.~Kastner, ``Greater than the sum of its luts: Scaling up lut-based neural networks with amigolut,'' in \emph{Proceedings of the 2025 ACM/SIGDA International Symposium on Field Programmable Gate Arrays}, 2025, pp. 25--35.",
    "cassidy2025reducedlut": r"O.~Cassidy, M.~Andronic, S.~Coward, and G.~A. Constantinides, ``Reducedlut: Table decomposition with ``don't care'' conditions,'' in \emph{Proceedings of the 2025 ACM/SIGDA International Symposium on Field Programmable Gate Arrays}, 2025, pp. 36--42.",
    "andronic2025neuralutassemble": r"M.~Andronic and G.~A. Constantinides, ``Neuralut-assemble: Hardware-aware assembling of sub-neural networks for efficient lut inference,'' in \emph{2025 IEEE 33rd Annual International Symposium on Field-Programmable Custom Computing Machines (FCCM)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2025, pp. 208--216.",
    "lou2024polylutadd": r"B.~Lou, R.~Rademacher, D.~Boland, and P.~H. Leong, ``Polylut-add: Fpga-based lut inference with wide inputs,'' in \emph{2024 34th International Conference on Field-Programmable Logic and Applications (FPL)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2024, pp. 149--155.",
    "umuroglu2020logicnets": r"Y.~Umuroglu, Y.~Akhauri, N.~J. Fraser, and M.~Blott, ``{LogicNets}: Co-designed neural networks and circuits for extreme-throughput applications,'' in \emph{2020 30th International Conference on Field-Programmable Logic and Applications (FPL)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2020, pp. 291--297.",
    "dai2024kratos": r"X.~Dai, Y.~Chen, and M.~S. Abdelfattah, ``Kratos: An {FPGA} benchmark for unrolled {DNNs} with fine-grained sparsity and mixed precision,'' in \emph{2024 34th International Conference on Field-Programmable Logic and Applications (FPL)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2024, pp. 156--163.",
    "sun2025da4ml": r"C.~Sun, Z.~Que, V.~Loncar, W.~Luk, and M.~Spiropulu, ``da4ml: Distributed arithmetic for real-time neural networks on fpgas,'' \emph{ACM Transactions on Reconfigurable Technology and Systems}, 2025.",
    "lecun1989optimal": r"Y.~LeCun, J.~Denker, and S.~Solla, ``Optimal brain damage,'' \emph{Advances in neural information processing systems}, vol.~2, 1989.",
    "han2015learning": r"S.~Han, J.~Pool, J.~Tran, and W.~Dally, ``Learning both weights and connections for efficient neural network,'' \emph{Advances in neural information processing systems}, vol.~28, 2015.",
    "liu2024review": r"F.~Liu, H.~Li, W.~Hu, and Y.~He, ``Review of neural network model acceleration techniques based on {FPGA} platforms,'' \emph{Neurocomputing}, p. 128511, 2024.",
    "zhang2016energy": r"C.~Zhang, D.~Wu, J.~Sun, G.~Sun, G.~Luo, and J.~Cong, ``Energy-efficient {CNN} implementation on a deeply pipelined {FPGA} cluster,'' in \emph{Proceedings of the 2016 International Symposium on Low Power Electronics and Design}, 2016, pp. 326--331.",
    "liu2018frequency": r"Z.~Liu, J.~Xu, X.~Peng, and R.~Xiong, ``Frequency-domain dynamic pruning for convolutional neural networks,'' \emph{Advances in neural information processing systems}, vol.~31, 2018.",
    "parashar2017scnn": r"A.~Parashar, M.~Rhu, A.~Mukkara, A.~Puglielli, R.~Venkatesan, B.~Khailany, J.~Emer, S.~W. Keckler, and W.~J. Dally, ``{SCNN}: An accelerator for compressed-sparse convolutional neural networks,'' \emph{ACM SIGARCH computer architecture news}, vol.~45, no.~2, pp. 27--40, 2017.",
    "lu2019efficient": r"L.~Lu, J.~Xie, R.~Huang, J.~Zhang, W.~Lin, and Y.~Liang, ``An efficient hardware accelerator for sparse convolutional neural networks on {FPGAs},'' in \emph{2019 IEEE 27th Annual International Symposium on Field-Programmable Custom Computing Machines (FCCM)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2019, pp. 17--25.",
    "zhu2020efficient": r"C.~Zhu, K.~Huang, S.~Yang, Z.~Zhu, H.~Zhang, and H.~Shen, ``An efficient hardware accelerator for structured sparse convolutional neural networks on {FPGAs},'' \emph{IEEE Transactions on Very Large Scale Integration (VLSI) Systems}, vol.~28, no.~9, pp. 1953--1965, 2020.",
    "mao2024msca": r"Y.~Mao, Q.~Liu, and R.~C. Cheung, ``{MSCA}: A multi-grained sparse convolution accelerator for {DNN} training,'' in \emph{2024 IEEE 35th International Conference on Application-specific Systems, Architectures and Processors (ASAP)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2024, pp. 34--35.",
    "mao2023fpga": r"Y.~Mao and Q.~Liu, ``An {FPGA}-based mix-grained sparse training accelerator,'' in \emph{2023 International Conference on Field Programmable Technology (ICFPT)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2023, pp. 276--277.",
    "andronic2023polylut": r"M.~Andronic and G.~A. Constantinides, ``Polylut: learning piecewise polynomials for ultra-low latency fpga lut-based inference,'' \emph{arXiv preprint arXiv:2309.02334}, 2023.",
    "andronic2024neuralut": r"M.~Andronic and G.~A. Constantinides, ``Neuralut: Hiding neural network density in boolean synthesizable functions,'' in \emph{2024 34th International Conference on Field-Programmable Logic and Applications (FPL)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2024, pp. 140--148.",
    "umuroglu2017finn": r"Y.~Umuroglu, N.~J. Fraser, G.~Gambardella, M.~Blott, P.~Leong, M.~Jahre, and K.~Vissers, ``Finn: A framework for fast, scalable binarized neural network inference,'' in \emph{Proceedings of the 2017 ACM/SIGDA international symposium on field-programmable gate arrays}, 2017, pp. 65--74.",
    "blott2018finnr": r"M.~Blott, T.~B. Preu{\ss}er, N.~J. Fraser, G.~Gambardella, K.~O'brien, Y.~Umuroglu, M.~Leeser, and K.~Vissers, ``{FINN-R}: An end-to-end deep-learning framework for fast exploration of quantized neural networks,'' \emph{ACM Transactions on Reconfigurable Technology and Systems (TRETS)}, vol.~11, no.~3, pp. 1--23, 2018.",
    "kong2022spvit": r"Z.~Kong, P.~Dong, X.~Ma, X.~Meng, W.~Niu, M.~Sun, X.~Shen, G.~Yuan, B.~Ren, H.~Tang et~al., ``Spvit: Enabling faster vision transformers via latency-aware soft token pruning,'' in \emph{European conference on computer vision}.\hskip 1em plus 0.5em minus 0.4em\relax Springer, 2022, pp. 620--640.",
    "qu2023speed": r"Y.~Qu, Y.~Ma, and P.~Zhou, ``A speed-and energy-driven holistic training framework for sparse {CNN} accelerators,'' in \emph{2023 Design, Automation \& Test in Europe Conference \& Exhibition (DATE)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2023, pp. 1--6.",
    "ramhorst2023fpga": r"B.~Ramhorst, V.~Lon{\v{c}}ar, and G.~A. Constantinides, ``{FPGA} resource-aware structured pruning for real-time neural networks,'' in \emph{2023 International Conference on Field Programmable Technology (ICFPT)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2023, pp. 282--283.",
    "xie2025lutmul": r"Y.~Xie, Z.~Li, D.~Diaconu, S.~Handagala, M.~Leeser, and X.~Lin, ``Lutmul: Exceed conventional fpga roofline limit by lut-based efficient multiplication for neural network inference,'' in \emph{Proceedings of the 30th Asia and South Pacific Design Automation Conference}, 2025, pp. 713--719.",
    "coelho2021automatic": r"C.~N. Coelho~Jr, A.~Kuusela, S.~Li, H.~Zhuang, J.~Ngadiuba, T.~K. Aarrestad, V.~Loncar, M.~Pierini, A.~A. Pol, and S.~Summers, ``Automatic heterogeneous quantization of deep neural networks for low-latency inference on the edge for particle detectors,'' \emph{Nature Machine Intelligence}, vol.~3, no.~8, pp. 675--686, 2021.",
    "andronic2025polylut": r"M.~Andronic, J.~Li, and G.~A. Constantinides, ``Polylut: Ultra-low latency polynomial inference with hardware-aware structured pruning,'' \emph{IEEE Transactions on Computers}, 2025.",
    "acharya2023quantization": r"R.~Y. Acharya, L.~L. Jeune, N.~Mentens, F.~Ganji, and D.~Forte, ``Quantization-aware neural architectural search for intrusion detection,'' \emph{arXiv preprint arXiv:2311.04194}, 2023.",
    "yanamala2024empowering": r"R.~M.~R. Yanamala and M.~Pullakandam, ``Empowering edge devices: {FPGA}-based 16-bit fixed-point accelerator with {SVD} for {CNN} on 32-bit memory-limited systems,'' \emph{International Journal of Circuit Theory and Applications}, vol.~52, no.~9, pp. 4755--4782, 2024.",
    "tasci2025fpgaqnn": r"M.~Tasci, A.~Istanbullu, V.~Tumen, and S.~Kosunalp, ``{FPGA-QNN}: Quantized neural network hardware acceleration on {FPGAs},'' \emph{Applied Sciences}, vol.~15, no.~2, p. 688, 2025.",
    "wu2019high": r"D.~Wu, Y.~Zhang, X.~Jia, L.~Tian, T.~Li, L.~Sui, D.~Xie, and Y.~Shan, ``A high-performance cnn processor based on fpga for mobilenets,'' in \emph{2019 29th international conference on field programmable logic and applications (FPL)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2019, pp. 136--143.",
    "yu2020lightopu": r"Y.~Yu, T.~Zhao, K.~Wang, and L.~He, ``Light-opu: An fpga-based overlay processor for lightweight convolutional neural networks,'' in \emph{Proceedings of the 2020 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays}, 2020, pp. 122--132.",
    "yan2021fpga": r"S.~Yan, Z.~Liu, Y.~Wang, C.~Zeng, Q.~Liu, B.~Cheng, and R.~C. Cheung, ``An fpga-based mobilenet accelerator considering network structure characteristics,'' in \emph{2021 31st International Conference on Field-Programmable Logic and Applications (FPL)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2021, pp. 17--23.",
    "chang2021mix": r"S.-E. Chang, Y.~Li, M.~Sun, R.~Shi, H.~K.-H. So, X.~Qian, Y.~Wang, and X.~Lin, ``Mix and match: A novel fpga-centric deep neural network quantization framework,'' in \emph{2021 IEEE International Symposium on High-Performance Computer Architecture (HPCA)}.\hskip 1em plus 0.5em minus 0.4em\relax IEEE, 2021, pp. 208--220.",
    "sun2022filmqnn": r"M.~Sun, Z.~Li, A.~Lu, Y.~Li, S.-E. Chang, X.~Ma, X.~Lin, and Z.~Fang, ``Film-qnn: Efficient fpga acceleration of deep neural networks with intra-layer, mixed-precision quantization,'' in \emph{Proceedings of the 2022 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays}, 2022, pp. 134--145.",
    "liu2024efficient": r"Z.~Liu, Q.~Liu, S.~Yan, and R.~C. Cheung, ``An efficient {FPGA}-based depthwise separable convolutional neural network accelerator with hardware pruning,'' \emph{ACM Transactions on Reconfigurable Technology and Systems}, vol.~17, no.~1, pp. 1--20, 2024.",
    "xilinx2025finnexamples": r"Xilinx, ``finn-examples: Dataflow qnn inference accelerator examples on fpgas,'' https://github.com/Xilinx/finn-examples, 2025, accessed: 2025-11-18.",
    # ---- added in this revision
    "sun2024hgq": r"C.~Sun, T.~K. {\AA}rrestad, V.~Loncar, J.~Ngadiuba, and M.~Spiropulu, ``Gradient-based automatic mixed precision quantization for neural networks on-chip,'' \emph{arXiv preprint arXiv:2405.00645}, 2024. \draftnote{added in v2; check the entry}",
    "finnplus": r"``{FINN+}: Dataflow compiler for quantized neural network inference on {FPGAs},'' https://github.com/eki-project/finn-plus, 2026, accessed: 2026-12-04. \draftnote{added in v2; check the entry}",
    "khataei2025treelut": r"A.~Khataei and K.~Bazargan, ``{TreeLUT}: An efficient alternative to deep neural networks for inference acceleration using gradient boosted decision trees,'' \emph{arXiv preprint arXiv:2501.01511}, 2025. \draftnote{added in v2; check the entry}",
}

seen = []
for name in ORDER:
    f = HERE / name
    if not f.exists():
        continue
    text = re.sub(r"(?m)^\s*%.*$", "", f.read_text())
    for group in re.findall(r"\\cite\{([^}]*)\}", text):
        for key in (k.strip() for k in group.split(",")):
            assert key in REFS, f"{name}: unknown citation key {key}"
            if key not in seen:
                seen.append(key)
lines = [r"\begin{thebibliography}{" + "0" * len(str(len(seen))) + "}", r"\providecommand{\url}[1]{#1}", ""]
for key in seen:
    lines += [r"\bibitem{" + key + "}", REFS[key], ""]
lines.append(r"\end{thebibliography}")
(HERE / "refs.tex").write_text("\n".join(lines) + "\n")
unused = [k for k in REFS if k not in seen]
print(f"{len(seen)} references written; not cited: {unused}")
