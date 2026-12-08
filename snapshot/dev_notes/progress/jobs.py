"""Collect the jobs that are running for the paper experiments into jobs.json (progress page dataset `jobs`).

FINN builds: one directory per build with output/build_dataflow.log and, once finished, result.txt ("<exit> <seconds>").
Add a directory to BUILDS when a new build starts.   python3 jobs.py
"""
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).parent
BUILDS = [  # id, experiment, what, directory
    ("R18-dense", "X6a", "ResNet-18 稠密，U55C，约 500 FPS", "/mnt/data6/finn_plus_work/paper_builds/r18_dense"),
    ("R18-1of4", "X6a", "ResNet-18 通道向 1:4 加短索引，U55C，约 500 FPS", "/mnt/data6/finn_plus_work/paper_builds/r18_1of4"),
    ("R18-dense-rtl", "X6c", "ResNet-18 稠密，矩阵层强制 RTL MVU（对照），U55C，约 500 FPS", "/mnt/data6/finn_plus_work/paper_builds/r18_dense_rtl"),
    ("MNV1-dense", "X6b", "MobileNet-V1 稠密，U55C，约 500 FPS", "/mnt/data6/finn_plus_work/paper_builds/mnv1_dense"),
    ("MNV1-1of4", "X6b", "MobileNet-V1 通道向 1:4 加短索引，U55C，约 500 FPS", "/mnt/data6/finn_plus_work/paper_builds/mnv1_1of4"),
    ("R18-1of4-ft", "X6/X10", "ResNet-18 1:4 微调后的权重重建（与报告的精度同一个模型），U55C，约 500 FPS；磁盘写满让 4 个 OOC 子综合失败，失败后自动从拼接 IP 续跑", "/mnt/data6/finn_plus_work/paper_builds/r18_1of4_ft"),
    ("UNSW-1of4@1M", "X4", "UNSW-NB15 1:4（图上微调 90.89%），只开稀疏核，100 万 FPS，ZCU104", "/mnt/data6/finn_plus_work/accuracy/unsw/build_1of4"),
    ("UNSW-dense@10k", "X4", "UNSW-NB15 稠密，1 万 FPS（表 II 空行）", "/mnt/data6/finn_plus_work/accuracy/unsw/builds/dense@10000"),
    ("UNSW-dense@100k", "X4", "UNSW-NB15 稠密，10 万 FPS（表 II 空行）", "/mnt/data6/finn_plus_work/accuracy/unsw/builds/dense@100000"),
    ("UNSW-hybrid@100k", "X4", "UNSW-NB15 1:4，本工作的模式选择（N:M + DA），10 万 FPS（也代表 1 万档）", "/mnt/data6/finn_plus_work/accuracy/unsw/builds/hybrid@100000"),
    ("UNSW-hybrid@1M", "X4", "UNSW-NB15 1:4，本工作的模式选择（N:M + DA），100 万 FPS", "/mnt/data6/finn_plus_work/accuracy/unsw/builds/hybrid@1000000"),
    ("T-dense@10k", "X3/X4", "表 II 设计用时：UNSW 稠密 1 万 FPS，不验证（所有大构建都完成后逐个单独跑：和 Vivado 共用核时仿真极慢，12-07 的计时因此作废）", "/mnt/data6/finn_plus_work/ablation/timing/unsw-nm/dense@10000"),
    ("T-dense@100k", "X3/X4", "表 II 设计用时：UNSW 稠密 10 万 FPS，不验证", "/mnt/data6/finn_plus_work/ablation/timing/unsw-nm/dense@100000"),
    ("T-hybrid@100k", "X3/X4", "表 II 设计用时：UNSW 本工作 10 万 FPS，不验证", "/mnt/data6/finn_plus_work/ablation/timing/unsw-nm/hybrid@100000"),
    ("T-hybrid@1M", "X3/X4", "表 II 设计用时：UNSW 本工作 100 万 FPS，不验证", "/mnt/data6/finn_plus_work/ablation/timing/unsw-nm/hybrid@1000000"),
    ("T-dense@1M", "X3/X4", "表 II 设计用时：UNSW 稠密 100 万 FPS，不验证（原计时列表漏了这一行；在其余 4 个之后单独跑）", "/mnt/data6/finn_plus_work/ablation/timing/unsw-nm/dense@1000000"),
    ("RML-dense", "X7", "RadioML transformer 稠密，ZCU104，97.6k FPS（逐节点 RTL 仿真验证）", "/mnt/data6/finn_plus_work/pareto/rml/build_dense"),
    ("RML-1of4", "X7", "RadioML transformer 通道向 1:4 加短索引，ZCU104，97.6k FPS（新分支 feature/sparse-mvau-transformer）", "/mnt/data6/finn_plus_work/pareto/rml/build_1of4"),
    ("RML-1of4-ft", "X7", "RadioML 1:4 用微调后（66.76%，激活尺度冻结）的模型重建，97.6k FPS，导出和核对之后自动开始，核 6-12", "/mnt/data6/finn_plus_work/pareto/rml/build_1of4_ft"),
    ("RML-1of4-195k-ft", "X7", "RadioML 1:4 在 195k FPS 用微调后的权重（66.76%）重建，让表 VI 和表 V 用同一个模型；排在表 II 的 5 个计时构建之后（计时要单独跑），24G 上限、单进程、核 6-19", "/mnt/data6/finn_plus_work/pareto/rml/build_1of4_195k_ft"),
    ("RML-1of4-195k", "X7", "RadioML 1:4 在 195k FPS（表 VI：验证校正后的估计）。第 3 次成功（12-08 早上磁盘写满中断一次，08:24 注意力节点综合超 14G 内存上限失败一次，之后 24G 上限、单进程）：621/624 块 RAM、81% LUT、204 MHz、帧间隔 1,280 周期，已写进表 VI", "/mnt/data6/finn_plus_work/pareto/rml/build_1of4_195k"),
]
STEPS = 16
# share of the whole build per step (steps 1-13 are fast; hardware generation, stitching and synthesis dominate)
WEIGHT = {**{i: 10 / 13 for i in range(1, 14)}, 14: 45, 15: 15, 16: 30}


def done_share(step_no, frac):
    return round(sum(WEIGHT[i] for i in range(1, step_no)) + WEIGHT.get(step_no, 0) * frac)
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")

rows = []
now = datetime.now()
for jid, exp, what, d in BUILDS:
    d = Path(d)
    log = d / "output" / "build_dataflow.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    lines = text.splitlines()
    first = next((STAMP.match(l).group(1) for l in lines if STAMP.match(l)), None)
    steps = re.findall(r"^\[([^\]]+)\]INFO:Running step: (\S+) \[(\d+)/(\d+)\]", text, re.M)
    pct = re.findall(r"^\[([^\]]+)\]INFO:\[ (?:\[bold green\])?(\d+)%(?:\[/bold green\])? \] (\S+)", text, re.M)
    status, eta, detail = "运行中", "", ""
    if not log.exists() and not (d / "console.log").exists():
        status, detail = "排队", "还没开始"
    result = d / "result.txt"
    if result.exists():
        code, secs = result.read_text().split()[:2]
        status = "完成" if code == "0" else "失败"
        detail = f"用时 {int(secs) // 3600} 小时 {int(secs) % 3600 // 60} 分"
        first_try = d / "result_attempt1.txt"
        if first_try.exists():
            secs0 = int(first_try.read_text().split()[1])
            # attempt1_reason.txt: why the first run failed and what the second one redid
            why = d / "attempt1_reason.txt"
            reason = why.read_text().strip() if why.exists() else "跑到 OOC 综合失败，修复后只重跑综合"
            detail = (f"总用时 {(secs0 + int(secs)) / 3600:.1f} 小时：首次 {secs0 / 3600:.1f} 小时{reason} "
                      f"{int(secs) // 60} 分钟")
        ooc = d / "output" / "report" / "ooc_synth_and_timing.json"
        if ooc.exists() and code == "0":
            r = json.loads(ooc.read_text())
            detail += (f"。{r['LUT']:,} LUT，{r['BRAM']:,} BRAM36，{r['URAM']} URAM，{r['DSP']} DSP，"
                       f"{r['fmax_mhz']:.0f} MHz")
    step_name, step_no = (steps[-1][1], int(steps[-1][2])) if steps else ("尚未开始", 0)
    total_steps = int(steps[-1][3]) if steps else STEPS
    rerun = (d / "build_dataflow_attempt1.log").exists() and step_name == "step_out_of_context_synthesis"
    if rerun:  # only the OOC synthesis is run again; the earlier steps are in the first log
        step_no = total_steps = STEPS
    sub = ""
    def eq(no):  # the same step in the 16-step ResNet flow, whose shares WEIGHT holds
        if no >= total_steps - 2:  # hardware generation, stitched IP, OOC synthesis
            return no + STEPS - total_steps
        return 1 + (no - 1) * 13 // max(1, total_steps - 3)
    progress = done_share(eq(step_no), 0) if step_no else 0
    if pct and steps and pct[-1][0] >= steps[-1][0]:
        p = int(pct[-1][1])
        sub = f"{step_name} 内 {p}%（{pct[-1][2]}）"
        progress = done_share(eq(step_no), p / 100)
        t0 = datetime.strptime(steps[-1][0][:19], "%Y-%m-%d %H:%M:%S")
        if p >= 2 and status == "运行中":
            left = (now - t0) * (100 - p) / p
            eta = f"本步约 {left.total_seconds() / 3600:.1f} 小时后结束（按目前速度粗估）；之后还有拼接 IP 和布局布线"
    # FIFO sizing inside step_generate_hardware: simulation binaries, an initial simulation, then
    # every stream is shrunk by simulation unless its FIFO is small already
    fifo_t = re.search(r"^\[([^\]]+)\]INFO:IP generation for the current model done, starting FIFO sizing", text, re.M)
    mini = re.search(r"^\[([^\]]+)\]INFO:Minimizing layers", text, re.M)
    valid = re.search(r"^\[([^\]]+)\]INFO:Running final end-to-end validation", text, re.M)
    throttled = re.search(r"one frame per (\d+) cycles", text)
    if status == "运行中" and step_name == "step_generate_hardware" and fifo_t:
        streams = re.findall(r"^\[[^\]]+\]INFO:(?:\[ \d+% \] )?\[ ([\d.]+) / (\d+) \] (Simulation completed|Skipping)", text, re.M)
        passed = re.search(r"^\[([^\]]+)\]INFO:Final validation simulation passed", text, re.M)
        if passed:
            hours = (datetime.strptime(passed.group(1)[:19], "%Y-%m-%d %H:%M:%S")
                     - datetime.strptime(fifo_t.group(1)[:19], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600
            sub, eta, progress = (f"FIFO 定深完成（{hours:.1f} 小时），不限速最终验证通过；正在写回 FIFO 深度", 
                                  "之后拼接 IP 和 OOC 综合", done_share(14, 0.97))
        elif valid:
            sub, eta, progress = "FIFO 深度测定：最终验证仿真（不限速输入，检查吞吐）", "", done_share(14, 0.85)
        elif throttled and mini:
            sub, eta, progress = "FIFO 深度测定：限速初始仿真完成，取最高占用", "", done_share(14, 0.7)
        elif throttled:
            init_t = re.search(r"^\[([^\]]+)\]INFO:Running initial node-connected simulation", text, re.M)
            ran = (now - datetime.strptime(init_t.group(1)[:19], "%Y-%m-%d %H:%M:%S")).total_seconds() / 60 if init_t else 0
            sub, eta, progress = (f"FIFO 深度测定：限速初始仿真（每 {throttled.group(1)} 周期一帧），已跑 {ran:.0f} 分钟",
                                  "之后是一次不限速的最终验证仿真（稠密版两次合计约 1.1 小时），然后拼接 IP 和综合",
                                  done_share(14, 0.45))
        elif mini and streams:
            total = int(streams[-1][1]) + 1
            processed = int(float(streams[-1][0])) + 1
            sims = sum(1 for s in streams if s[2].startswith("Simulation"))
            t_min = datetime.strptime(mini.group(1)[:19], "%Y-%m-%d %H:%M:%S")
            per_sim = (now - t_min) / max(sims, 1)
            left = per_sim * (sims / processed) * (total - processed)
            sub = (f"FIFO 深度测定：逐条流缩小 FIFO，已处理 {processed}/{total} 条，其中 {sims} 条要仿真，"
                   f"每条约 {per_sim.total_seconds() / 60:.0f} 分钟")
            eta = (f"FIFO 测定约 {left.total_seconds() / 3600:.0f} 小时后结束（按已处理的 {processed} 条外推，粗估）；"
                   "之后还有拼接 IP 和综合、布局布线")
            progress = done_share(14, 0.5 + 0.5 * processed / total)
        elif mini or re.search(r"Running initial node-connected simulation", text):
            sub, eta, progress = "FIFO 深度测定：整网初始仿真", "", done_share(14, 0.45)
        else:
            # one "[ N% ] <node>" line per node whose simulation project is built
            n_total = re.search(r"Building simulation binaries for (\d+) layers", text)
            b_start = re.search(r"^\[([^\]]+)\]INFO:\[BuildSimulation\] Starting the build process", text, re.M)
            built = re.findall(r"^\[[^\]]+\]INFO:\[ \[bold green\]\d+%\[/bold green\] \] (\w+)$", text, re.M)
            sub, eta, progress = "FIFO 深度测定：生成逐层仿真程序", "", done_share(14, 0.05)
            if n_total and b_start and built:
                total, k = int(n_total.group(1)), len(built)
                t_b = datetime.strptime(b_start.group(1)[:19], "%Y-%m-%d %H:%M:%S")
                per = (now - t_b) / k
                sub = f"FIFO 深度测定：生成逐层仿真程序，{k}/{total} 个节点，每个约 {per.total_seconds() / 60:.1f} 分钟"
                eta = (f"这一阶段约 {(per * (total - k)).total_seconds() / 3600:.1f} 小时后结束；之后是两次整网仿真、"
                       "拼接 IP 和综合")
                progress = done_share(14, 0.05 + 0.4 * k / total)
    sized = re.search(r"^\[([^\]]+)\]INFO:FIFO sizing for the current model done", text, re.M)
    # resumed from a later step (resume_ooc.sh): the first log is kept as output/build_dataflow_attempt1.log
    resumed = (d / "output" / "build_dataflow_attempt1.log").exists()
    if status == "运行中" and ((fifo_t and sized) or resumed) and eq(step_no) > 14:
        what_now = {"step_create_stitched_ip": "正在拼接 IP（Vivado）",
                    "step_measure_rtlsim_performance": "正在做整网 RTL 仿真测性能",
                    "step_out_of_context_synthesis": "正在做 OOC 综合（Vivado）"}.get(step_name, "")
        if fifo_t and sized:
            hours = (datetime.strptime(sized.group(1)[:19], "%Y-%m-%d %H:%M:%S")
                     - datetime.strptime(fifo_t.group(1)[:19], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600
            sub = f"FIFO 定深已完成，用时 {hours:.1f} 小时，不限速最终验证通过；{what_now}"
        else:
            why = d / "attempt1_reason.txt"
            sub = ("首次" + why.read_text().strip() if why.exists() else "从拼接 IP 起续跑") + f"；{what_now}"
        stitch = sorted((p for p in (d / "FINN_TMP").glob("vivado_stitch_proj_*") if "_dummy_" not in p.name),
                        key=lambda p: p.stat().st_mtime)  # the per-node projects of the simulation build carry _dummy_
        if step_name == "step_create_stitched_ip" and stitch and (stitch[-1] / "vivado.log").exists():
            vlog = (stitch[-1] / "vivado.log").read_text(errors="replace")
            n_all = len(re.findall(r"^create_bd_cell", (stitch[-1] / "make_project.tcl").read_text(), re.M))
            n_done = len(re.findall(r"^# create_bd_cell", vlog, re.M))
            if n_all:
                sub += f"：块设计已放入 {n_done}/{n_all} 个模块"
                progress = done_share(15, 0.5 * n_done / n_all)
                t0 = datetime.strptime(steps[-1][0][:19], "%Y-%m-%d %H:%M:%S")
                if n_done >= 10:
                    left = (now - t0) * (n_all - n_done) / n_done
                    eta = (f"放完模块约需 {left.total_seconds() / 3600:.1f} 小时（按目前速度，模块越多越慢），"
                           "之后还要连线、生成和打包 IP，再做 OOC 综合")
        if eq(step_no) == 16 and stitch:
            # OOC synthesis: one out-of-context run per IP, then the top synth_1, then impl_1
            runs = stitch[-1] / "finn_vivado_stitch_proj.runs"
            ip_runs = [r for r in runs.glob("*_synth_1") if r.name != "synth_1"]
            ip_done = sum(1 for r in ip_runs if (r / "runme.log").exists()
                          and "Finished Writing Synthesis Report" in (r / "runme.log").read_text(errors="replace"))
            top = runs / "synth_1" / "runme.log"
            top_done = top.exists() and "Finished Writing Synthesis Report" in top.read_text(errors="replace")
            if (runs / "impl_1").exists():
                sub += "：顶层综合完成，正在布局布线"
                progress = done_share(16, 0.7)
            elif ip_runs:
                sub += f"：逐 IP 综合 {ip_done}/{len(ip_runs)}" + ("，顶层综合已完成" if top_done else "")
                progress = done_share(16, 0.5 * ip_done / len(ip_runs))
                if ip_done >= 10 and not top_done:
                    t0 = datetime.strptime(steps[-1][0][:19], "%Y-%m-%d %H:%M:%S")
                    left = (now - t0) * (len(ip_runs) - ip_done) / ip_done
                    eta = (f"逐 IP 综合约 {left.total_seconds() / 3600:.1f} 小时后结束（按目前速度）；"
                           "之后顶层综合和布局布线")
    if rerun:
        first_log = (d / "build_dataflow_attempt1.log").read_text(errors="replace")
        first = next((STAMP.match(l).group(1) for l in first_log.splitlines() if STAMP.match(l)), first)
        t = [re.search(rf"^\[([^\]]+)\]INFO:{k}", first_log, re.M) for k in
             ("IP generation for the current model done", "FIFO sizing for the current model done")]
        h = ((datetime.strptime(t[1].group(1)[:19], "%Y-%m-%d %H:%M:%S")
              - datetime.strptime(t[0].group(1)[:19], "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600) if all(t) else 0
        why = d / "attempt1_reason.txt"
        cause = (why.read_text().strip().split("，从拼接 IP")[0] if why.exists()
                 else "第一次 OOC 综合失败（FINN+ 的 fifo.sv 深于 2028 的 FIFO 综合不过，已修复）")
        sub = f"{cause}；FIFO 定深（{h:.1f} 小时）和拼接 IP 的结果保留，只重跑 OOC 综合"
        if status == "运行中":
            eta = "综合加布局布线，第一次跑到失败用了 2.6 小时（1 个任务）；这次 3 个任务并行"
    void = d / "void.txt"  # stopped or not usable: why
    if void.exists():
        status, eta, sub, progress = "作废", "", "", None
        detail = void.read_text().strip() + (f"（{detail}）" if detail else "")
    note = d / "note.txt"  # a remark on a running build
    if note.exists() and status == "运行中":
        sub = (sub + "。" if sub else "") + note.read_text().strip()
    if status != "运行中":
        progress = 100 if status == "完成" else progress
    rows.append(dict(id=jid, exp=exp, what=what, started=first or "", step=f"{step_no}/{total_steps} {step_name}", sub=sub,
                     progress=progress, eta=eta, status=status, detail=detail, kind="FINN 构建"))

# accuracy runs with console.log / result.txt (RadioML: rml_nm.py; MobileNet-V1: mnv1_eval.py)
ACC = [("RML-acc", "RadioML transformer：稠密和 1:4（不重训）在评测集上的精度", "/mnt/data6/finn_plus_work/accuracy/rml/eval"),
       ("RML-ft-1of4", "RadioML 1:4 微调 20 轮，峰值学习率 5e-4（第一轮：66.45%，但导出失败，见 ft3）", "/mnt/data6/finn_plus_work/accuracy/rml/ft_1of4"),
       ("RML-ft-dense", "RadioML 稠密同配方微调 20 轮（对照：掉到 67.27%，说明学习率太高）", "/mnt/data6/finn_plus_work/accuracy/rml/ft_dense"),
       ("RML-ft3-2e-4", "RadioML 1:4 微调 40 轮，学习率 2e-4，激活尺度冻结（避免取整平局），GPU", "/mnt/data6/finn_plus_work/accuracy/rml/ft3_1of4_lr2e-4"),
       ("RML-ft3-5e-4", "RadioML 1:4 微调 40 轮，学习率 5e-4，激活尺度冻结，GPU（选中，写进论文）", "/mnt/data6/finn_plus_work/accuracy/rml/ft3_1of4_lr5e-4"),
       ("RML-ft3-dense-5e-4", "RadioML 稠密对照（同配方：40 轮，学习率 5e-4，激活尺度冻结，蒸馏）", "/mnt/data6/finn_plus_work/accuracy/rml/ft3_dense_lr5e-4"),
       ("RML-ft3-2of4", "RadioML 2:4 微调（同配方，看 1:4 掉的 4.6 个点里有多少来自稀疏度）", "/mnt/data6/finn_plus_work/accuracy/rml/ft3_2of4_lr5e-4"),
       ("RML-ft3-2of8", "RadioML 2:8 微调（同配方；稀疏度与 1:4 相同、选法更灵活，看 1:4 约束本身的代价）", "/mnt/data6/finn_plus_work/accuracy/rml/ft3_2of8_lr5e-4"),
       ("IMNET-val", "ImageNet 验证集下载（等你在本机登录 Hugging Face 并同意 ImageNet 条款）", "/mnt/data6/datasets/imagenet")]
for jid, what, d in ACC:
    d = Path(d)
    log, res = d / "console.log", d / "result.txt"
    if jid == "IMNET-val":
        f = d / "fetch.log"
        txt = f.read_text() if f.exists() else ""
        status = "完成" if "VERIFIED" in txt else ("运行中" if "token found" in txt else "等你登录")
        rows.append(dict(id=jid, exp="X10", what=what, started="", step="", sub=txt.strip().splitlines()[-1] if txt.strip() else "",
                         progress=None, eta="", status=status, detail="", kind="数据"))
        continue
    if not log.exists():
        status, detail, sub = "排队", "", ""
    else:
        lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip() and "Warning" not in l]
        sub = lines[-1][:200] if lines else ""
        if res.exists():
            code = res.read_text().split()[0]
            status = "完成" if code == "0" else "失败"
        else:
            status = "运行中"
        ep = [l for l in lines if l.startswith("epoch ")]
        detail = "；".join([l for l in lines if l.startswith("fine-tuned")] + ep[-1:]
                          + [l for l in lines if l.startswith(("dense ", "1:4 before", "none before"))])[:400]
    rows.append(dict(id=jid, exp="X10", what=what, started="", step="", sub=sub, progress=None, eta="", status=status,
                     detail=detail, kind="精度"))

# training jobs started from the hgq directory (shown while their processes run)
ps = subprocess.run(["ps", "-eo", "etimes,args"], capture_output=True, text=True).stdout
for line in ps.splitlines():
    m = re.match(r"\s*(\d+) python (train_hgq2\.py|train\.py) (\S+)", line)
    if m:
        rows.append(dict(id=m.group(3), exp="", what=f"训练 {m.group(3)}（{m.group(2)}）", started="", step="", sub="",
                         progress=None, eta="", status="运行中", detail=f"已运行 {int(m.group(1)) // 60} 分钟", kind="训练"))

(OUT / "jobs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
print(json.dumps(rows, ensure_ascii=False, indent=1))
