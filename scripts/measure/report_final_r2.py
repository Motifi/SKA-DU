"""Build the submission memo from the same measured operating points as the PDFs."""
import json

import pandas as pd

from cf_mimo.evaluation.final_r2 import OUT, PREV, GRID
from cf_mimo.paths import PROJECT_ROOT


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|:---|" + "---:|" * (len(headers) - 1)]
    for row in rows:
        assert len(row) == len(headers)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def wsr(r):
    return f"{r.mean_wsr:.2f} ± {r.std_wsr:.2f}"


def ms(x):
    return "—" if pd.isna(x) else f"{x:.3f}"


def get(df, key, b=0, k=30):
    x = df[(df.method == key) & (df.budget == b) & (df.K == k)]
    assert len(x) == 1, (key, b, k)
    return x.iloc[0]


def make():
    d = read("summary")
    panel = read("samples")
    prec = read("precision")
    curves = read("training_audit")
    audit = read("replay_audit")
    fig8 = read("fig8/summary")
    lat = read("timing/latency_samples")
    decision = json.loads((OUT / "selection.json").read_text())
    choice = decision["L_best"]
    best = f"L{choice}"
    gr = "G-R-WMMSE"
    result = get(d, best)
    full, gat = get(d, "ska"), get(d, "gat")
    reference = get(d, gr, 100)
    seq = get(d, "WMMSE", 100)
    assert choice == 10 and decision["both_nondominated"] and d.latency_run_id.dropna().nunique() == 1
    assert len(lat) == 1680 and lat.run_id.nunique() == 1
    order = [("WMMSE", 100), (gr, 100), (best, 0), ("ska", 0), ("deepfp", 0),
             ("deepfp_large", 0), ("gat", 0), ("rzf", 0), ("mrt", 0)]
    rows = [get(d, k, n) for k, n in order + [("WMMSE", 5), (gr, 10)]]
    base = "compare/results/tcom_final_r2"
    def link(text, file):
        return f"[{text}]({base}/{file})"
    chunks = []
    add = chunks.append
    add("# SKA-DU · IEEE TCOM 定稿实验 R2")
    add(f"""**Fig. 3 选用 SKA-DU (L={choice})。** K=30 时，L=10 比 L=8 多 {decision["delta"]:.4f} bps/Hz，两者都在实测前沿。L=10 取得 **{wsr(result)} bps/Hz**，CPU / CUDA 分别为 **{ms(result.cpu_mean_ms)} / {ms(result.cuda_mean_ms)} ms**。相对 100 次 AP 向量化 G-R-WMMSE，WSR 均值差为 {result.mean_wsr-reference.mean_wsr:+.2f} bps/Hz，CPU 耗时比为 {reference.cpu_mean_ms/result.cpu_mean_ms:.2f}×（基线耗时除以模型耗时）。100 次串行 WMMSE 的均值仍高 {seq.mean_wsr-result.mean_wsr:.2f} bps/Hz。

**参数匹配比较用 L=4。** 此时 SKA-DU 比 Bipartite-GAT 高 {full.mean_wsr-gat.mean_wsr:.2f} bps/Hz，代价是单线程 CPU 增加 {full.cpu_mean_ms-gat.cpu_mean_ms:.2f} ms。L=10 有 {result.active_params/full.active_params:.1f} 倍于 L=4 的有效参数。论文中应分别陈述深度收益与同参数预算结果。

{link("全部 CSV 与校验和", "tcom_final_r2_csv.zip")} · {link("七张矢量图合集", "tcom_final_r2_figures.zip")} · {link("74,000 条逐样本记录", "samples.csv")} · {link("检查点及输入来源", "provenance.csv")} · {link("计时协议", "timing/protocol.json")}""")
    add("## 1　Table II · K=30")
    add("WSR 单位为 bps/Hz，展示 1,000 个 realization 的均值 ± 样本标准差（分母 999）。CPU 和 CUDA 为 batch=1 的 20 次算术平均，单位为 ms/sample。有效参数只统计前向路径，注册参数另存于 CSV。迭代算法没有可训练参数。串行 WMMSE 沿用 CPU 测试范围，CUDA 栏留空。")
    add(table(["方法", "WSR", "CPU", "CUDA", "有效参数", "相对 WMMSE-100"],
              [(r.algorithm, wsr(r), ms(r.cpu_mean_ms), ms(r.cuda_mean_ms), f"{r.active_params:,}",
                f"{r.pct_of_WMMSE100:.2f}%") for r in rows]))
    add(f"""{link("Table II", "table_II.csv")} · {link("带延迟分位数的完整汇总", "summary.csv")} · {link("全部 1,680 次计时", "timing/latency_samples.csv")}

主表和 Fig. 4 中 G-R-WMMSE 的每个延迟都取自同一次 **grwmmse_parallel_vectorized** 的 complex128 运行。历史逐 AP Python 循环时间仅保留在[上一轮审计](experiment_supplement_summary.md)中。旧 GNN-Direct、RZF + GNN-Res 仍保留在[前一批结果](compare/results/tcom_supplement_20261208/table_II.csv)，本轮用 Bipartite-GAT 替代。""")
    add("## 2　五个负载的主结果 · Fig. 3")
    add(table(["方法"] + [f"K={k}" for k in range(10, 51, 10)],
              [[get(d, key, n).algorithm] + [wsr(get(d, key, n, k)) for k in range(10, 51, 10)]
               for key, n in order]))
    add(f"""[Fig. 3](plots/compare_wsr.pdf) 只绘制 WMMSE-100、G-R-WMMSE-100、SKA-DU (L={choice})、DeepFP-CF、Bipartite-GAT 和 Fast RZF。{link("六条曲线", "compare_wsr.csv")} · {link("全 K 主表", "all_k.csv")}。四个新增负载独立训练，没有跨 K 微调。历史行均来自已核验的同一批逐样本文件，未混用旧版 G-R-WMMSE 均值。""")
    add("""L=10 在 K=10、20、30、40、50 相对 100 次 G-R-WMMSE 的均值差依次为 +4.52、+1.55、+1.72、+1.81、+2.54 bps/Hz。相对 100 次串行 WMMSE，仅 K=10 领先（+7.11），其余四档低 6.43 至 11.38 bps/Hz。有限步求解器没有全局最优保证。Bipartite-GAT 在 K=10、50 高于 DeepFP-CF，在 K=20、30、40 低于它。K=40 的差值只有 −0.074 bps/Hz。Fig. 3 保留原坐标，右侧数值为 K=50 的均值。""")
    add("## 3　深度、验证与 Pareto 前沿 · Fig. 4")
    depth = read("depth")
    add(table(["层数 L", "WSR", "CPU", "CUDA", "有效参数", "最佳验证步", "非支配"],
              [(r.layers_or_iters, wsr(r), ms(r.cpu_mean_ms), ms(r.cuda_mean_ms), f"{r.active_params:,}",
                int(r.best_step), "是" if r.nondominated else "否") for r in depth.itertuples()]))
    add(f"""共比较 27 个操作点。若某点的延迟不高、WSR 不低，且至少一项严格更好，则它支配另一个点。所有六个 SKA-DU 深度均为非支配点。图中折线连接同一系列的实测点，线上两点之间没有额外实验。[Fig. 4](plots/pareto_wsr_latency_K30_v14_cpu20.pdf) · {link("前沿及完整散点", "pareto.csv")} · {link("深度表", "depth.csv")} · {link("选择记录", "selection.json")}

固定规则为两点都非支配且差值 ≥1.5 时取 L=10，否则选 L=8。按指定规则使用了 K=30 测试 WSR 选择 Fig. 3 的代表深度，故 K=30 同时参与展示选择，不能将其描述为与层数选择完全独立的盲测。各训练作业的检查点仅按固定验证集选择。""")
    deep = curves[(curves.K == 30) & curves.method.isin(["L8", "L10"])].sort_values("best_val")
    add(table(["深度", "验证 5000", "验证 6000", "末 1000 步变化", "最佳验证值", "裁剪前范数中位数 / 最大值", "裁剪率"],
              [(r.method, f"{r.val_5000:.4f}", f"{r.val_6000:.4f}", f"{r.change_last_1000:+.4f}",
                f"{r.best_val:.4f}", f"{r.grad_median:.2f} / {r.grad_max:.2f}", f"{r.grad_clip_pct:.1f}%")
               for r in deep.itertuples()]))
    add(f"""两条验证曲线在末段趋于平缓。L=10 的最高验证值出现在第 5,800 步，仍按协议训练到第 6,000 步。两个深度的 12,000 次梯度范数全部有限，最后 1,000 步中位数低于前 1,000 步。阈值 1.0 的裁剪在两条训练中始终生效，未观察到持续发散，不能据此推断关闭裁剪也会稳定。{link("原始验证曲线 PDF", "figures/validation_depth_K30.pdf")} · {link("31 个检查点 × 2", "validation_depth.csv")} · {link("11 个作业的训练审计", "training_audit.csv")} · {link("全训练曲线", "training_curves.csv")}""")
    add("## 4　AP 并行、计时与精度核验")
    add(f"""Intel Core i5-13600KF，NVIDIA GeForce RTX 5070 Ti，PyTorch 2.9.1+cu130。同一进程内 OMP、MKL、Torch intra-op 与 inter-op 均为 1。标识为 {decision['run_id']}。样本 0 预热一次，依次计时 0–19（前两个拓扑的全部衰落）。输入预驻留，perf_counter_ns 计时，CUDA 在调用前后同步。包含初始化、构图、迭代或前向及最终掩码和投影，排除关联、信道生成、数据传输、I/O 与 WSR 计分。这里报告单样本墙钟时间，显卡上的小批量时延不能外推为吞吐量。L=1 的 CUDA 均值为 {ms(get(d,'L1').cuda_mean_ms)} ms，中位数为 {ms(get(d,'L1').cuda_p50_ms)} ms，保留了全部样本。

两个求解器都使用相同的物理信道、用户权重、功率约束与停止阈值 10⁻⁶。G-R-WMMSE 使用同步旧迭代值处理所有 AP，β₀=0.7，βₜ₊₁=βₜ(1−0.1βₜ)。AP-par. 表示张量向量化，并不假定 50 个物理处理器。WMMSE 保留顺序 AP 更新。""")
    itrows = []
    for n in GRID:
        a, b = get(d, "WMMSE", n), get(d, gr, n)
        itrows.append((n, wsr(a), ms(a.cpu_mean_ms), wsr(b), ms(b.cpu_mean_ms), ms(b.cuda_mean_ms),
                       f"{a.cpu_mean_ms/b.cpu_mean_ms:.2f}×"))
    add(table(["迭代", "WMMSE WSR", "串行 CPU", "G-R WSR", "向量化 CPU", "向量化 CUDA", "同预算 CPU 耗时比"], itrows))
    p = prec[prec.budget == 100].iloc[0]
    add(f"""向量化 complex128 在 8 档共 8,000 个样本上，与上一轮独立迭代终点的最大绝对 WSR 差为 {prec.complex128_max_abs_delta.max():.3g} bps/Hz。100 次迭代时，complex64 与 complex128 在 CPU 上分别为 {p.complex64_cpu_ms:.3f} 和 {p.complex128_cpu_ms:.3f} ms，在 CUDA 上分别为 {p.complex64_cuda_ms:.3f} 和 {p.complex128_cuda_ms:.3f} ms。单精度从 RZF 初始化到特征分解和二分均使用对应精度，最终统一以双精度计分。1,000 个样本的单精度 WSR 均值为 {p.complex64_mean:.6f}，平均绝对误差 {p.complex64_mae:.6f}，最大 {p.complex64_max_abs_delta:.6f}。本次未见 100 次单精度有时延优势。{link("逐预算精度对照", "precision.csv")} · {link("配对明细", "precision_samples.csv")}""")
    add("## 5　单变量消融 · K=30，L=4，C=24")
    add(table(["配置", "WSR", "相对 Full", "CPU", "CUDA", "有效参数"],
              [(r.algorithm, wsr(r), f"{r.delta_vs_full:+.3f}", ms(r.cpu_mean_ms),
                ms(r.cuda_mean_ms), f"{r.active_params:,}") for r in read("ablation").itertuples()]))
    add(f"""复用上批每项独立重训 6,000 步的最佳验证权重，本轮统一重测时延。每次只设 Δln a=0、Δb=0、跳过 U/W 神经修正、固定 τ=1 或 λ_ds=0 中的一项。共享输出头仍执行时按完整前向模块计数。曲率调制与学习阻尼的移除对均值影响最大。U/W 修正和深监督的差值较小，单训练种子不足以确认其稳定收益。{link("消融 CSV", "ablation.csv")}""")
    add("## 6　固定检查点切换图预算 · K=30，L=4")
    graph = read("graph")
    add(table(["C", "平均边数/UE", "边密度", "WSR", "CPU", "CUDA"],
              [(int(r.C), f"{r.edges_per_ue:.3f}", f"{r.edge_density_pct:.3f}%", wsr(r),
                ms(r.cpu_mean_ms), ms(r.cuda_mean_ms)) for r in graph.itertuples()]))
    add(f"唯一的 C=24 计时原值为 CPU {full.cpu_mean_ms:.6f} ms、CUDA {full.cuda_mean_ms:.6f} ms。所有表格均据此四舍五入。")
    add(f"""七档均使用同一个 C=24 训练的 L=4 检查点，SHA-256 为 {full.checkpoint_sha256}。C 是每个候选分支的 Top-C 预算，最终图为信道功率、有效干扰两支候选与服务边的并集。C=0 只保留服务边，C=50 为稠密图。全部预算只切换消息传递图，波束支持集保持不变。C=24 与主表使用同一行，CPU 和 CUDA 均未单独重计。C=16 相比 C=24 节省 {100*(1-get(d,'C16').cpu_mean_ms/full.cpu_mean_ms):.1f}% CPU 时间，WSR 少 {full.mean_wsr-get(d,'C16').mean_wsr:.2f} bps/Hz。CUDA 时延未随边数单调变化。{link("图预算 CSV", "graph.csv")}""")

    add("## 7　多拓扑跨信道泛化 · K=30，Fig. 8")
    add(r"""原先只使用一幅拓扑的百分比已全部替换。每个坐标均使用 100 幅热点拓扑 × 10 个衰落。分子为原始 SKA-DU (L=4) 和 DeepFP-CF，分母为同一变换信道上的 100 次 AP 向量化 G-R-WMMSE（complex128）。百分比为两组逐样本 WSR **均值之比**乘 100。名义支持集固定，逐点按变换后的信道重算权重。

令 \(h^0\) 为单条名义 AP–UE 链路，\(\ell_n=\|h^0\|_2 e^{-j\pi n\sin\theta}/\sqrt N\)，\(n=0,\dots,N-1\)。\(\theta\) 由 CPU 私有生成器 12345 按全部 1,000 个样本一次排序生成，扫描时复用同一组方向。三组变换为

\[
 h_{\rm Ray}=\sqrt{\eta_{\rm Ray}}h^0,\qquad
 h_{\rm Ric}=\frac{h^0+\sqrt{\kappa}\ell}{\sqrt{1+\kappa}},\qquad
 h_{\rm LoS}=h^0+\gamma_{\rm LoS}\ell .
\]

Rayleigh 和 Rician 从 0.5 到 9.5，LoS 从 0 到 4，步长均为 0.5。47 个坐标中 \(\eta_{\rm Ray}=1\) 与 \(\gamma_{\rm LoS}=0\) 完全相同，复用同一组新计算的名义值，其余各自求解。共 46 组不同输入。""")
    def channels(df):
        return table(["变换", "值", "G-R WSR", "SKA-DU WSR", "相对值", "DeepFP-CF WSR", "相对值"],
                     [({"rayleigh": "η_Ray", "rician": "κ", "los": "γ_LoS"}[r.sweep], f"{r.x:.1f}",
                       f"{r.gr100_mean:.2f} ± {r.gr100_std:.2f}", f"{r.ska_mean:.2f} ± {r.ska_std:.2f}",
                       f"{r.ska_pct:.2f}%", f"{r.deepfp_mean:.2f} ± {r.deepfp_std:.2f}",
                       f"{r.deepfp_pct:.2f}%") for r in df.itertuples()])
    add(channels(fig8[((fig8.sweep == "rayleigh") & (fig8.x == 1)) | fig8.x.eq(9.5)
                      | ((fig8.sweep == "los") & (fig8.x == 4))]))
    add(f"""三个极端点中，LoS 强度 4.0 的相对 WSR 最低。Rayleigh 方差增大时，分母的增幅高于两个学习方法，因此相对曲线下降的同时绝对 WSR 可以增加。三个模型的名义点与统一主表逐样本最大差小于 5×10⁻¹² bps/Hz。[Fig. 8](plots/channel_generalization_percent.pdf) · {link("47 点均值、样本标准差和百分比", "fig8/summary.csv")} · {link("47,000 条配对记录", "fig8/samples.csv")} · {link("逐点输入摘要", "fig8/input_digests.csv")}""")
    add("<details>\n<summary>展开全部 47 个坐标的统计值</summary>\n\n" + channels(fig8) + "\n\n</details>")
    add("## 8　Bipartite-GAT 的设计与公平性")
    add(r"""自建数据驱动对照参考了 [Duan、Guo 与 Yang 在 IEEE TWC 的 Graph Transformer 预编码研究](https://ieeexplore.ieee.org/abstract/document/11220250)中用注意力表达多用户干扰的思想，以及 [IEEE TWC 的多载波二部图边表示研究](https://ieeexplore.ieee.org/abstract/document/11685925/)中在边上建模数字波束的思路。此处是面向本任务的独立设计，未声称复现这些论文的模型或其性能。

- 四层参数独立。初值为 SKA-DU 的 Fast RZF，图为同一静态 C=24 候选图。边输入含 RMS 归一化信道、当前波束的实虚部、服务掩码、用户权重和幅度信息。AP 和 UE 两端分别对四个头按邻接边做 softmax 加权求和，保留跨层节点状态。分段最大值仅用于 softmax 数值稳定。
- 另设带符号的复数点积注意力。将图内信道展平并按用户归一化得到 \(Q\)，用当前波束形成 \(Q^H V\)。学习门控值向量与去掉对角线的分数做求和。该分支显式包含 \(K\times K\) 交互，计算量不宜只按稀疏边数估计。
- 解码器可独立预测每根天线的实虚部残差，同时学习组合当前波束、整条链路的归一化信道方向及注意力上下文。未使用逐天线固定相位乘子。各层施加相同服务掩码和每 AP 功率投影。除共享初值外，前向不含矩阵求解、MMSE 解析迭代、KKT 子问题或显式 WSR 梯度。
- 581,344 个有效参数，相对 L=4 的 568,632 个偏差 +2.24%。无监督负 WSR、深监督、优化器、训练流和验证选点均沿用同一协议。旧方法的相位旋转本身是可逆坐标变换。本次同时改变多项设计，无法把提升单独归因于移除相位旋转或替换最大池化。""")
    old = pd.read_csv(PREV / "table_II.csv")
    add(f"""K=30 相比旧 GNN-Direct 与 RZF + GNN-Res，Bipartite-GAT 分别提高 {gat.mean_wsr-get(old,'direct').mean_wsr:.2f} 和 {gat.mean_wsr-get(old,'residual').mean_wsr:.2f} bps/Hz。DeepFP-CF-Large 与 L=4 参数接近，均值仍低 {full.mean_wsr-get(d,'deepfp_large').mean_wsr:.2f} bps/Hz。这个结果可排除简单的参数规模解释，但不足以单独证明收益完全来自某个 KKT 模块。""")
    add("## 9　固定协议和独立审计")
    add(r"""每个 K 取 \(M=50,N=4\)，每 AP 上限 0.2 W。区域 650 m × 650 m，3 个热点，二维距离 \(d=\max(1\,\mathrm m,d_{\rm 2D})\)，路径损耗 \(38+35\log_{10}(d/1\,\mathrm m)\) dB，阴影标准差 8 dB。固定噪声 \(6.3\times10^{-14}\) W（约 −102 dBm）。每个用户按瞬时信道增益选 8 个 AP，再按每 AP 最多 4 名用户裁剪，不回填。各方法共用支持集和实值用户权重。测试拓扑种子 42–141，衰落起始种子为对应拓扑种子加 10,000，随后连续生成 10 个样本。

由 \(H/\sqrt{\sigma^2}\) 的用户信道能量开方后加 \(10^{-6}\)，取倒数并按用户均值归一化得到 \(\alpha_k\)。计分使用未缩放信道，\(g_{ki}=\sum_m h_{mk}^H v_{mi}\)，\(\mathrm{WSR}=\sum_k\alpha_k\log_2(1+|g_{kk}|^2/(\sum_{i\ne k}|g_{ki}|^2+\sigma^2+10^{-20}))\)。同一拓扑内的衰落共享位置，样本标准差描述分布离散度，不是 1,000 个独立拓扑的标准误。

本轮新训练 11 个作业，每个 6,000 步，batch 64，seed 42，AdamW，初始学习率 0.0003，weight decay 0.0001，梯度范数上限 1。第 2,000、3,800、5,000 步对应初始学习率的 0.4、0.15、0.05 倍。每个缓冲区 200 幅拓扑 × 40 衰落，复用 10 个 epoch。深监督系数 0.3，按中间层索引线性加权。验证集 100 幅拓扑 × 3 衰落，记录第 1 步及每 200 步。以验证最优 best.pt 测试，latest.pt 保留最终状态。既有 L=1、2、4、6、DeepFP 系列和消融模型仅读取原权重。""")
    add(f"""11 个新作业共 {int(curves.n_grad.sum()):,} 步，验证张量哈希和训练采样流与各 K 上轮记录一致，训练与验证、测试拓扑种子交集为空。74 个配置共 {len(panel):,} 行，最大 AP 功率 {panel.max_power.max():.8f} W，掩码外最大幅度 {panel.leakage.abs().max():g}。高于 0.2 W 的末位来自浮点舍入。对 11 个新模型和 3 个新增图预算的 {int(audit.n.sum()):,} 条样本重新载入权重并独立用 NumPy complex128 累加相干链路。逐样本重放最大差 {audit.max_replay_delta.max():.3g}，独立计分最大差 {audit.numpy128_max_abs_delta.max():.5g} bps/Hz。{link("复算审计", "replay_audit.csv")} · {link("复算明细", "replay_samples.csv")}。

K=10 的 L=10 物理计分均值为 126.797930，独立双精度复算为 126.797171 bps/Hz，排序未变。GAT 的 GPU 重放存在约 0.001 bps/Hz 量级的最大单样本差异。其裁剪前梯度有较大尖峰，五个负载中的最大范数为 {curves[curves.method == 'gat'].grad_max.max():,.1f}，所有记录均有限，五个负载最后 1,000 步的中位数均低于各自的前 1,000 步。保留原有裁剪和训练预算。

每个设置只有一个训练种子。延迟来自一次 20 样本实验，单次差值不宜解释为跨平台性能保证。""")
    add("## 10　图件、归档来源与复现")
    add(f"""七张图均为单页矢量 PDF。Times New Roman 与 STIX 数学字体，PDF 字体类型设置 42。共享样式见 [tcom_r2.py](src/cf_mimo/viz/tcom_r2.py)。{link("逐图字体、画布和位图检查", "figure_audit.csv")} · {link("历史图输入与变换记录", "history/history_sources.json")}。

| 图 | 定稿 PDF | 数值与版本说明 |
|:---|:---|:---|
| 3 | [全 K WSR](plots/compare_wsr.pdf) | R2 六条曲线，SKA-DU 仅 L={choice} |
| 4 | [WSR–CPU 时延](plots/pareto_wsr_latency_K30_v14_cpu20.pdf) | R2 共 27 点，CPU 单线程，对数横轴 |
| 5 | [K=10 用户速率 CDF](plots/per_user_rate_cdf_K10.pdf) | 历史 4 种算法各 10,000 个用户速率，经验 CDF，无平滑 |
| 6 | [K=30 收敛](plots/convergence_v2_K30.pdf) | 历史四组日志，保留 EMA 0.45 和 PCHIP 展示，真实首个记录为第 1 步，横轴留白至 −180 与 6,180 |
| 7 | [跨 K 泛化](plots/diff_user_compare.pdf) | 历史 K=50 训练结果与逐 K 重训的 L=4 比较，圆环及内点分别为 7.5 和 4.5 pt |
| 8 | [跨信道泛化](plots/channel_generalization_percent.pdf) | R2 全量 100×10，L=4 |
| 9 | [干扰 CSI 丢失](plots/robustness_combined_abs.pdf) | baseline_v3 的 R3 更新扫参，横轴为随机与定向丢失比例 |

Fig. 5、6、7、9 只沿用历史 CSV。Fig. 9 采用更新过 G-R-WMMSE 的 baseline_v3，较早的 paper_final 归档仍保留。Fig. 6 展示历史训练轨迹，L=8/10 的收敛核验使用未平滑验证点。旧图与定稿图的对应关系见 {link("前后对照清单", "figure_audit.csv")}。""")
    add("原图备份供逐图核对" + "　" + " · ".join(
        link(f"Fig. {r.figure} 原图", "before/" + r.output.replace(chr(92), "/").split("/")[-1])
        for r in read("figure_audit").itertuples() if isinstance(r.before, str)))
    add("""在仓库根目录运行以下 PowerShell 命令。保留上一轮归档和原始 checkpoint。队列自动跳过已完成作业，发现残缺训练目录会停止，避免误覆盖。计时有残缺时应先将残缺目录单独归档，然后整批重测。已完成数值实验后，设置环境变量并执行最后六条 Python 命令即可重建表图。""")
    add("~~~powershell\n" + r"""$env:PYTHONPATH=(Resolve-Path .\src).Path
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONUTF8='1'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
& $py scripts/train/run_r2_queue.py
& $py scripts/evaluate/r2_channels.py collate
& $py scripts/measure/r2_tables.py
& $py scripts/measure/audit_final_r2.py
& $py scripts/plot/plot_final_r2.py
& $py scripts/plot/plot_r2_history.py --output compare/results/tcom_final_r2/history
& $py scripts/measure/publish_final_r2.py""" + "\n~~~")
    add("""原始启动时先分别运行 train_supplement.py 的 L8、L10（--K 30 --root runs/tcom_final_r2），同时运行 r2_channels.py gr --workers 5，随后计算 gr64、learned 与 collate。run_r2_queue.py --wait-for-depth 接续检查点评测、单次计时、选层与余下负载。冷启动时不加等待选项即可按相同输入顺序串行完成全部数值任务。""")
    target = PROJECT_ROOT / "experiment_final_r2_summary.md"
    target.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    make()
