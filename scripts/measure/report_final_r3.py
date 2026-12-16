"""Build the paper-ready R3 report directly from audited numerical tables."""
import pandas as pd

from cf_mimo.evaluation.final_r3 import OUT, LABEL, KS, MAIN, TRANSFER, selected, TRAIN
from cf_mimo.paths import PROJECT_ROOT

BASE = OUT.relative_to(PROJECT_ROOT).as_posix()


def data(path):
    return pd.read_csv(OUT / (path + ".csv"))


def tab(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(header), line(["---"] + ["---:"] * (len(header)-1)),
                      *(line(row) for row in rows)])


def ms(x):
    return "—" if pd.isna(x) else f"{x:.3f}"


def w(r, digits=2):
    return f"{r.mean_wsr:.{digits}f} ± {r.std_wsr:.{digits}f}"


def link(label, path):
    return f"[{label}]({BASE}/{path})"


def loads(d, names):
    p = d.set_index(["algorithm", "K"])
    return tab(["方法"] + [f"K={k}" for k in KS],
               [[name] + [w(p.loc[(name, k)]) for k in KS] for name in names])


def metrics(d, kind):
    common = ["WSR (bps/Hz)", "CPU (ms)", "CUDA (ms)", "有效参数"]
    def vals(r):
        return [w(r), ms(r.cpu_mean_ms), ms(r.cuda_mean_ms), f"{r.active_params:,.0f}"]
    if kind == 2:
        return tab(["方法", "层数或迭代上限", *common, "相对 WMMSE (100 iters)", "CPU 加速比"],
                   [[r.algorithm, int(r.layers_or_iters) or "—", *vals(r), f"{r.pct_of_WMMSE100:.2f}%",
                     f"{r.cpu_speedup_vs_WMMSE100:.2f}×"] for r in d.itertuples()])
    if kind == 3:
        return tab(["SKA-DU (L=4)", *common, "相对完整模型的 WSR 差"],
                   [[r.component, *vals(r), f"{r.delta_vs_full:+.3f}"] for r in d.itertuples()])
    return tab(["每分支预算 C", "每 UE 边数", "并集边密度", *common],
               [[int(r.C), f"{r.edges_per_ue:.4f}", f"{r.edge_density_pct:.4f}%", *vals(r)]
                for r in d.itertuples()])


def make():
    tag = selected()
    ii, iii, iv = [data("table_" + t) for t in ("II", "III", "IV")]
    fig3 = data("compare_wsr")
    p = fig3.set_index(["algorithm", "K"])
    pareto = data("pareto")
    pilots = data("deepfp_audit").set_index("trial")
    checks = data("independent_audit")
    curves = data("deepfp_curves")
    journal = curves[curves.trial == "journal"].set_index("step")
    grad = pd.read_csv(TRAIN / "journal/run_1/M50_K30/gradient_norm.csv")
    norms = grad[grad.step > 1200].pre_clip_l2
    assert len(norms) == 4800 and norms.notna().all()
    q, pct = data("fig5/quintiles"), data("fig5/percentiles")
    f7, f8, f9 = [data(f"fig{i}/summary") for i in (7, 8, 9)]
    mask, hist, witness = [data("fig9/" + x) for x in ("mask_audit", "solver_history", "deepfp_witness")]
    assert len(pilots) == 3 and pilots.loc[tag, "selected"]
    l, g, b = LABEL["L10"], LABEL["GR100"], LABEL["gat"]
    names = {"original": "原适配版", "aligned": "对齐初始化与调度", "journal": "原文步长与混合训练"}
    gta = p.loc[(b, 30)].mean_wsr
    best = pilots.loc[tag]
    deltas = [p.loc[(l, k)].mean_wsr - p.loc[(g, k)].mean_wsr for k in KS]
    lead = "、".join(f"{v:+.3f}" for v in deltas)
    gain = best.mean_wsr - gta
    out = []
    add = out.append
    add("# SKA-DU · IEEE TCOM 定稿实验 R3")
    add(f"**主结果。** SKA-DU (L=10) 在 K=30 取得 {w(p.loc[(l,30)])} bps/Hz。"
        f"相对 G-R-WMMSE (100 iters)，K=10、20、30、40、50 的均值差依次为 {lead} bps/Hz。"
        "相对 WMMSE (100 iters)，仅 K=10 的均值更高。五个负载分别训练，跨负载结果单列于 Fig. 7。")
    add(f"**DeepFP 定稿选择。** 采用{names[tag]}，K=30 的测试 WSR 为 {w(best)} bps/Hz，"
        f"相对 Bipartite-GAT 差值为 {gain:+.3f} bps/Hz。正文应说明这是面向联合发送、固定关联和每 AP 功率约束的适配实现。"
        "选型依据是验证集 WSR，未设置相对其他方法的目标名次。")
    add(" · ".join([link("七张矢量 PDF", "tcom_final_r3_figures.zip"), link("数值、原始样本与校验清单", "tcom_final_r3_csv.zip"),
                    link("检查点及输入指纹", "provenance.csv"), link("PDF 检查", "figure_audit.csv")]))
    add("## 1　DeepFP 忠实度与选择")
    add("对照 Zhu 等人的 [TCOM 期刊论文](https://doi.org/10.1109/TCOMM.2026.3653777)、"
        "[公开全文](https://arxiv.org/pdf/2601.02822)的式 (9)–(10)、(18)、(24)–(31) 和算法 3，"
        "以及[作者模型源码](https://github.com/zhujhz/DeepFP/blob/master/FP_unfolding/FastFP_net.py)"
        "与[训练说明](https://github.com/zhujhz/DeepFP#training)。仓库旧注释指向早期会议版，因而不能仅根据注释判断是否复现了期刊版。")
    add(r"""在噪声归一化域内，令 $G_{ij}=\sum_m h_{mi}^{H}v_{mj}$，$U_i=1+\sum_j|G_{ij}|^2$，
$F_i=U_i-|G_{ii}|^2$，$Y_i=G_{ii}/U_i$，$1+\Gamma_i=U_i/F_i$。
令 $a_i=\alpha_i(1+\Gamma_i)|Y_i|^2$，$c_i=\alpha_i(1+\Gamma_i)Y_i$。联合发送的 QT 更新方向为

$$D_{mk}=h_{mk}c_k-\sum_i h_{mi}a_iG_{ik},\qquad V^+=\Pi_{\mathcal V}(V+t\odot D).$$

两条实现均保留这个一阶方向。单 AP 时可化为原文的 $\Lambda-LV$。复数自动微分验证了掩码内方向与 WSR 梯度的比例。NHB 给出 FastFP 的保守曲率界。期刊 DeepFP 放宽该界，用逐用户网络替代最大特征值计算。动量 FastFP 是文中单列的比较方法，DeepFP 主算法没有需要补加的动量项。""")
    add(r"""[本地模型](src/cf_mimo/models/deepfp_cf/DeepFP_CF.py) 计算 $L_m=\sum_i a_i h_{mi}h_{mi}^{H}$，取 $\ell_m=\max\{10^{-6},\lambda_{\max}(L_m)\}$。
步长为 $t_{mk}=\operatorname{softplus}(\log(e-1)+\Re f_\tau[v_{mk},D_{mk}/\ell_m])/\ell_m$。它保留了每 AP 特征值和正乘数约束，无法沿用期刊版完全移除特征值计算的复杂度论断。
[期刊结构试验](src/cf_mimo/models/deepfp_journal.py) 则将 $[v_{mk},D_{mk}]$ 直接输入无共享层间权重的复数网络，按作者代码使用实部输出作为方向乘数。复激活遵循论文式 (25)，实部和虚部分别做 ReLU。作者公开代码当前只对实部做 ReLU。两者在此处有区别。标准宽度 64，四个复线性映射沿用公开代码的尺寸。""")
    add("[旧训练入口](scripts/train/train_deepfp_cf.py)及检查点确认，原适配版默认用恒模 MRT 起点、AdamW 零权重衰减、梯度裁剪 5 和固定 0.001，全程仅优化末层负 WSR。"
        "仓库没有能证明这些默认值优于其他选择的对照记录。原文采用独立复高斯起点并缩放至功率限额，先拟合 FastFP 再优化 WSR，初始学习率 0.005 后衰减，原文 batch 为 200。三组 K=30 试验都保留本项目的 8 层、6000 步、batch 64、种子 42、300 条验证信道和原测试集。")
    add("对齐组仅联合改用与 SKA-DU 一致的 Fast RZF 和 0.0003 初始学习率，第 2000、3800、5000 步后分别为基准的 0.4、0.15、0.05 倍。"
        "期刊结构组采用独立复高斯起点，按作者示例的 2∶8 阶段比例缩放到 1200 步 MSE 加 4800 步每用户负 WSR。"
        "前两段各 600 步，学习率为 0.005、0.001，随后 8 段从 0.0001 等比衰减到 0.00001。"
        "仅为第一训练缓冲区的 8000 个信道生成 40 步 FastFP 标签，师生共用同一初值。教师对联合信道使用全局曲率矩阵的最大特征值，通过较小的用户维 Gram 矩阵计算。"
        "测试按样本号固定独立起点，未从多次起点挑选较优值。上述是相同预算下的两项组合对照，无法单独归因于学习率、步长、初始化或监督方式。")
    add("两组新增试验均保留本项目 complex64 神经网络和末层权重、偏置 0.01 的初始化，作者公开代码的复线性层使用 complex128。"
        "这些设置与每 AP 掩码、网络宽度、教师场景及训练预算一同限定了本次忠实度验证的范围。")
    add(tab(["DeepFP 配方", "最佳步", "验证峰值", "验证峰值差", "末步验证", "测试 WSR", "较 Bipartite-GAT"],
            [[names[idx], int(r.step), f"{r.validation:.4f}", f"{r.gain:+.4f}", f"{r.last_val:.4f}",
              w(r, 4), f"{r.mean_wsr-gta:+.4f}"] for idx, r in pilots.iterrows()]))
    add("将 1.5 bps/Hz 的推广门槛应用于相同的验证集。每个配方按最佳验证 WSR 固定权重，选型先写入文件，随后计算测试结果。"
        + ("两项新配方均未跨过门槛，保留已验证的 DeepFP 和 DeepFP-Large。旧版存在上述适配差异，不能称作对期刊原版的逐项复刻。"
           if tag == "original" else "选中配方推广至余下负载和 K=30 的 DeepFP-Large，新的推理延迟按 R2 计时边界独立测量。")
        + " 实验仅覆盖一个训练种子，不能据此声称原论文方法的性能上限。")
    add(f"期刊结构组在第 5000 至 6000 步的验证均值仍上升 {journal.loc[6000,'val_wsr']-journal.loc[5000,'val_wsr']:.4f} bps/Hz，峰值出现在最后一步。"
        f"无监督阶段有 {int((norms > 5).sum())} / 4800 步触发梯度裁剪，裁剪前范数中位数为 {norms.median():.2f}，最大为 {norms.max():,.2f}。"
        "所有记录均有限，但不宜声称其充分收敛或在无裁剪条件下稳定。")
    add(" · ".join([link("决策记录", "decision.json"), link("对照表", "deepfp_audit.csv"),
                    link("完整验证曲线", "deepfp_curves.csv"), link("训练种子", "deepfp_train_seeds.csv")]))
    add("## 2　Table II　K=30 性能与时延")
    add(metrics(ii, 2))
    add("有效参数按前向参与的实标量计数，复参数计两项。CPU 加速比以 WMMSE (100 iters) 延迟为分子。破折号表示该项未测或不适用。"
        "串行 WMMSE 未做 CUDA 计时。G-R-WMMSE 各预算均采用 AP 向量化 complex128 的 grwmmse_parallel_vectorized。"
        "附在表底的初始化参考只用于解释展开起点。模型容量比较应使用 SKA-DU (L=4) 与 DeepFP-Large 或 Bipartite-GAT。")
    add(link("Table II 全精度数据", "table_II.csv") + " · " + link("24 个精度与时延点", "pareto.csv")
        + " · " + link("逐次 CPU 与 CUDA 计时", "latency_samples.csv"))
    add("## 3　Fig. 3 与 Fig. 4　主结果和深度权衡")
    add(loads(fig3, [LABEL[k] for k in MAIN]))
    add("Fig. 3 放大框只显示 K=30、40、50 的 SKA-DU (L=10) 与 G-R-WMMSE (100 iters)，采用原始纵坐标。右侧标注保留两位小数。"
        "Fig. 4 横轴采用单线程 CPU 对数时延，两种迭代算法按 1、2、3、5、10、20、50、100 次上限配对，所有离散点均来自实测。")
    depths = pareto[pareto.algorithm.str.startswith("SKA-DU")]
    add(tab(["方法", "WSR", "CPU (ms)", "CUDA (ms)", "有效参数", "非支配点"],
            [[r.algorithm, w(r), ms(r.cpu_mean_ms), ms(r.cuda_mean_ms), f"{r.active_params:,.0f}",
              "是" if r.nondominated else "否"] for r in depths.itertuples()]))
    add("代表深度沿用 R2 预设的阈值规则。K=30 测试分数参与过深度选择，因此该负载对深度选择并非独立盲测。"
        "各训练任务的检查点仍仅用验证集确定。"
        + " " + link("五负载 CSV", "compare_wsr.csv") + " · " + link("逐样本 WSR", "main/samples.csv"))
    add("## 4　Fig. 5　用户谱效与 Section IV-C")
    add("每条 K=10 曲线纳入 1000 × 10 个未加权用户速率，保留零速率。经验 CDF 右连续，百分位数用线性插值。单位均为 bps/Hz。")
    add(tab(["方法", "观测数", "5th", "10th", "50th"],
            [[r.algorithm, r.n, f"{r.p05:.6f}", f"{r.p10:.6f}", f"{r.p50:.6f}"] for r in pct.itertuples()]))
    e = data("fig5/audit_K10").set_index("algorithm")
    add("SKA-DU (L=10) 的第 10 百分位和中位数在五种方法中最高，第 5 百分位低于 WMMSE (100 iters)。"
        f"用每用户速率重建 WSR 后，Bipartite-GAT 与 R2 的最大逐样本差为 {e.loc[b,'max_wsr_error']:.6g} bps/Hz，"
        "其余四个方法均小于 10⁻¹² bps/Hz。"
        + " " + link("逐方法重建误差", "fig5/audit_K10.csv"))
    add("K=30 在每个 realization 内按全信道能量由高至低分组，等价于按用户权重升序稳定排序，每组 6 人。"
        "保留率等于同一组内两种方法的未加权平均速率之比，每组共 6000 个观测。")
    add(tab(["能量组", "观测数", "WMMSE (100 iters)", "SKA-DU (L=10)", "保留率"],
            [[f"Q{r.quintile}", r.n, f"{r.wmmse_mean:.6f}", f"{r.ska_mean:.6f}", f"{r.retention_pct:.6f}%"]
             for r in q.itertuples()]))
    add("**Section IV-C 可用数字。** 按信道能量从强到弱，五组保留率分别为 " +
        "、".join(f"{v:.2f}%" for v in q.retention_pct) + "。最弱组保留率最高，中间组最低。"
        "这是组均值结果，并不保证每个弱用户都受益。"
        + " " + link("K=10 用户速率", "fig5/rates_K10.csv") + " · " + link("K=30 用户分组", "fig5/rates_K30.csv"))
    add("## 5　Fig. 6 与 Fig. 7　收敛和跨负载迁移")
    add("Fig. 6 沿用 R2 的四条历史收敛曲线。实测记录从第 1 步开始，EMA 系数为 0.45，PCHIP 用于显示。"
        "主线为 SKA-DU (L=4)，该图展示历史架构消融，不能从曲线上读取 Table II 的测试 WSR 或本轮试验的验证峰值。"
        + " " + link("原始记录与绘图采样", "convergence_v2_K30.csv"))
    add(loads(f7, list(TRANSFER.values())))
    d7 = f7.set_index(["algorithm", "K"])
    gaps = [d7.loc[(TRANSFER["fixed"], k)].mean_wsr - d7.loc[(TRANSFER["L10"], k)].mean_wsr for k in KS]
    add("迁移模型固定 K=50 检查点，不更新参数，各负载重新生成对应的输入、关联和权重。WMMSE 直接在各负载求解。"
        "SKA-DU (L=10) 在五个负载上的迁移均值减去本负载专训均值依次为 " +
        "、".join(f"{v:+.3f}" for v in gaps) + " bps/Hz。K=10 的迁移损失最大，K=40 的两项结果接近。"
        "K=50 与本负载专训是同一个实验，保留完全相同的数值。"
        + " " + link("Fig. 7 汇总", "fig7/summary.csv") + " · " + link("逐样本结果", "fig7/samples.csv"))
    add("## 6　Fig. 8　跨信道泛化")
    add(r"""K=30 的每个坐标都使用 100 拓扑 × 10 衰落。令 $\ell_n=\|h_0\|_2 e^{-j\pi n\sin\theta}/\sqrt{N}$，$n=0,\ldots,N-1$。到达角由独立 CPU 随机流 12345 在全量张量上一次生成。三种信道为

$$h_{\rm Ray}=\sqrt{\eta_{\rm Ray}}h_0,\qquad h_{\rm Ric}=\frac{h_0+\sqrt{\kappa}\ell}{\sqrt{1+\kappa}},\qquad h_{\rm LoS}=h_0+\gamma_{\rm LoS}\ell.$$

各点保留名义支持集并重新计算权重。相对 WSR 是同一坐标下模型均值除以 G-R-WMMSE (100 iters) 均值再乘 100。47 个坐标共用 46 份不同输入，Rayleigh 1 与 LoS 0 相同。逐点验证 R2 分母文件哈希、信道、关联、权重和样本顺序。""")
    def f8rows(points):
        d = f8.set_index(["sweep", "x", "algorithm"])
        for sweep, x in points:
            title = {"rayleigh": "Rayleigh", "rician": "Rician", "los": "LoS"}[sweep]
            row = [f"{title} {x:.1f}", w(d.loc[(sweep, x, g)], 4)]
            for method in (l, "DeepFP", b):
                r = d.loc[(sweep, x, method)]
                row.append(w(r, 4) + f" ({r.pct:.6f}%)")
            yield row
    header = ["坐标", g, l, "DeepFP", b]
    add(tab(header, f8rows([("rayleigh", 9.5), ("rician", 9.5), ("los", 4.)])))
    add("三个极端点上，SKA-DU (L=10) 的平均 WSR 均高于两种学习基线，低于同点的 G-R-WMMSE (100 iters)。"
        "名义环境下五个负载的平均优势不能外推到所有信道分布。")
    add("<details>\n<summary>展开 47 个坐标的 WSR、样本标准差和相对百分比</summary>\n\n" +
        tab(header, f8rows(f8[["sweep", "x"]].drop_duplicates().itertuples(index=False, name=None))) + "\n\n</details>")
    add(" · ".join([link("Fig. 8 全精度数据", "fig8/summary.csv"), link("逐样本结果", "fig8/samples.csv"),
                    link("输入核验", "fig8/inputs.csv")]))
    add("## 7　Fig. 9　CSI 缺失鲁棒性")
    add("按历史的 1000 个 K=30 信道，横轴均为 0% 到 100%，间隔 10 个百分点。"
        "随机实验只对真实关联集之外的 AP–UE 链路独立做 Bernoulli 丢弃，四根天线一起置零。"
        "CUDA 随机流从 10141 开始，按丢失率升序在整批信道上独立抽取各档掩码。"
        "**定向实验按系数删除。** 每个样本按幅度排序全部 6000 个复 CSI 系数，置零最弱的 round(6000ρ) 个，包含服务系数。"
        "这与按整条 AP–UE 链路的能量排序有实质区别。")
    add("先用受损 CSI 重建关联和设计权重，再用真实信道和真实权重评分。历史缩放域噪声为 1。"
        "学习模型使用 complex64，迭代基线使用 complex128，沿用原来的关联和平局处理。"
        f"两种精度与实现的丢弃掩码共差 {int(mask.coefficient_mask_disagreements.sum()):,} 个系数，"
        f"估计支持集共差 {int(mask.support_disagreements.sum()):,} 个位置。"
        f"复算迭代均值与历史最大差为 {hist.mean_delta.abs().max():.3g} bps/Hz，"
        f"原 DeepFP 随机面板逐档误差的最大 95 分位为 {witness[witness.panel=='random'].p95.max():.3g} bps/Hz。"
        "全缺失时，确定性平局规则与网络偏置仍可能产生非零波束，该端点不能解释为恢复了真实 CSI。")
    methods = [g, LABEL["WMMSE5"], l, "DeepFP", b]
    def f9rows(points):
        d = f9.set_index(["panel", "x_percent", "algorithm"])
        for panel, x in points:
            yield [("随机" if panel == "random" else "定向") + f" {x}%"] + [w(d.loc[(panel, x, m)], 4) for m in methods]
    add(tab(["缺失比例", *methods], f9rows([("random", 100), ("targeted", 40), ("targeted", 70), ("targeted", 80)])))
    paired = data("fig9/paired").set_index(["panel", "x_percent"])
    at20 = paired.loc[("random", 20)]
    at80 = paired.loc[("targeted", 80)]
    add("**交叉点。** 随机丢弃 20%–90% 时，Bipartite-GAT 的样本均值高于 SKA-DU (L=10)，100% 时排序再次反转。"
        f"按 SKA-DU (L=10) 减 Bipartite-GAT 计算，随机 20% 的差值为 {at20.ska_minus_gat:+.3f}，"
        f"定向 80% 为 {at80.ska_minus_gat:+.3f} bps/Hz。"
        f"先在各拓扑内平均 10 个配对差值，再在 100 个拓扑间估算的标准误分别为 {at20.paired_topology_se:.3f}、{at80.paired_topology_se:.3f} bps/Hz。"
        "这两个小差值不足以支持稳定领先的判断。" + " " + link("配对诊断", "fig9/paired.csv"))
    add("<details>\n<summary>展开两种缺失机制的全 22 档结果</summary>\n\n" +
        tab(["缺失比例", *methods], f9rows(f9[["panel", "x_percent"]].drop_duplicates().itertuples(index=False, name=None))) + "\n\n</details>")
    add(" · ".join([link("Fig. 9 全精度数据", "fig9/summary.csv"), link("逐样本数据", "fig9/samples.csv"),
                    link("掩码核对", "fig9/mask_audit.csv"), link("历史迭代值核对", "fig9/solver_history.csv")]))
    add("## 8　Table III 与 Table IV　固定 SKA-DU (L=4) 的消融")
    add("**Table III　单变量重训。** 逐项保留 R2 的模型、6000 步训练、1000 条评测和计时数据。差值为对应行减去完整模型。")
    add(metrics(iii, 3))
    add("**Table IV　固定权重切换图预算。** 两个候选分支分别取 C 个 AP，再与服务边取并集，因此最终边数可大于 C。C=0 只含服务边。")
    add(metrics(iv, 4))
    add("C=24 和两表完整模型复用同一条前向测量。所有数值列均已逐项对照 R2。 " +
        link("Table III", "table_III.csv") + " · " + link("Table IV", "table_IV.csv"))
    add("## 9　复现与审计")
    add("M=50，N=4，每 AP 功率上限 0.2 W，650 × 650 m²，3 个热点。二维距离下限 1 m，路径损耗为 "
        r"$38+35\log_{10}(d/1\,\mathrm{m})$ dB，固定噪声功率为 $6.3\times10^{-14}$ W（约 −102 dBm）。"
        "按瞬时能量为每个 UE 选择最多 8 个 AP，每 AP 最多 4 个 UE，截断后不补选。每个样本按归一化信道能量平方根的倒数加权，分母加 10⁻⁶，权重归一至均值 1。"
        "测试拓扑种子 42–141，各自加 10000 后连续生成 10 次衰落。WSR 统一报告 1000 个 realization 的均值与样本标准差（ddof=1），不代表 1000 个独立拓扑或多训练种子的离散度。")
    add("CPU 为 i5-13600KF，GPU 为 RTX 5070 Ti，PyTorch 2.9.1+cu130。计时使用 batch 1、单线程、预热一次和前 20 个样本，CUDA 计时前后同步。"
        "计入初始化、模型内部建图和最终投影，排除关联预处理、传输、打分与文件读写。"
        "未换权重的结果沿用 R2 同一计时批次，避免系统负载变化引入额外差异。")
    add(f"独立复查覆盖 {len(checks)} 个预测，含名义信道、跨负载与三个跨信道极值。"
        f"复跑与保存分数的最大绝对差为 {checks.abs_replay.max():.6g} bps/Hz，"
        f"NumPy complex128 按相干叠加独立重算的最大绝对差为 {checks.abs_numpy.max():.6g} bps/Hz。"
        f"复查中最高单 AP 功率为 {checks.max_power.max():.9f} W，支持集外最大幅度为 {checks.leakage.max():.3g}。"
        "浮点差异包含 GPU 聚合顺序及复杂信道下的消减误差。"
        + " " + link("独立核算明细", "independent_audit.csv"))
    add("以下命令从仓库根目录执行。使用已有 R2 和 R3 权重时直接从 decision 步骤开始。前两条训练命令仅用于在全新目录重建两项试验，避免覆盖现有检查点。")
    commands = r"""$env:PYTHONPATH=(Resolve-Path .\src).Path
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$py=(Resolve-Path .\.venv\Scripts\python.exe).Path
# 仅首次训练
& $py scripts/train/train_deepfp_cf.py --run_dir runs/tcom_final_r3/aligned/run_1 --K_list 30 --cf_init_mode rzf --lr 0.0003 --lr_decay_steps 2000 3800 5000 --lr_decay_scales 0.4 0.15 0.05
& $py scripts/train/train_r3_deepfp.py --K 30
# 原始权重已存在时从这里开始
& $py scripts/evaluate/r3_loads.py decision
& $py scripts/evaluate/r3_loads.py networks
& $py scripts/evaluate/r3_loads.py deepfp
& $py scripts/evaluate/r3_loads.py collate
& $py scripts/evaluate/r3_channels.py inputs
& $py scripts/evaluate/r3_channels.py networks"""
    if tag != "original":
        commands += "\n& $py scripts/evaluate/r3_channels.py deepfp"
    commands += r"""
& $py scripts/evaluate/r3_channels.py collate
foreach ($part in 'networks','solvers','deepfp','collate') { & $py scripts/evaluate/r3_robustness.py --part $part }
& $py scripts/measure/r3_tables.py
& $py scripts/measure/audit_final_r3.py
& $py scripts/plot/plot_final_r3.py
& $py -m unittest discover -s tests -v
& $py scripts/measure/publish_final_r3.py"""
    add("~~~powershell\n" + commands + "\n~~~")
    fig = data("figure_audit")
    add(tab(["图", "R2 归档", "R3 定稿", "页数", "位图数"],
            [[f"Fig. {r.figure}", link("上一版", "before/"+r.filename),
              link("本版", "figures/"+r.filename), r.pages, r.images] for r in fig.itertuples()]))
    add("所有 PDF 都是单页矢量图，采用嵌入的 Times New Roman 及适用的 STIX 数学字体。数据包保留 SHA-256 校验清单。")
    body = "\n\n".join(out) + "\n"
    assert "DeepFP-CF" not in body
    (PROJECT_ROOT / "experiment_final_r3_summary.md").write_text(body, encoding="utf-8")
