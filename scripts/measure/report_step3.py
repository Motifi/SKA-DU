"""Render validated, source-linked Step 3 results as Markdown."""
from pathlib import Path
import re
import pandas as pd
from cf_mimo.evaluation.step3 import (
    OUT, S2, CORE, C, KS, LEVELS, PROJECT_ROOT, read, read_json, store, sha,
)

LABEL = {"L4":"SKA-DGU L=4", "L5":"SKA-DGU L=5", "ska30":"SKA-DGU L=10",
         "ft":"SKA-DGU L=10 微调", "gr100":"G-R-WMMSE-100", "wmmse5":"WMMSE-5",
         "wmmse100":"WMMSE-100", "pmmse":"集中式 P-MMSE", "rzf":"全局掩码 RZF",
         "gat":"Bipartite-GAT", "deepfp":"DeepFP", "deepfp_large":"DeepFP-Large",
         "deepfp_deep":"DeepFP-Deep", "l4_sparse":"L=4 重训 C=8", "l4_dense":"L=4 重训 C=100"}


def tbl(name):
    return read(OUT/f"tables/{name}.csv")


def point(row):
    return f"{row.mean_wsr:.2f} ± {row.std_wsr:.2f}"


def timecell(row, d):
    return (f"{row[d+'_mean_ms']:.2f} ± {row[d+'_std_ms']:.2f}"
            f" ({row[d+'_median_ms']:.2f})")


def interval(r):
    return f"{r.delta:+.2f} [{r.ci95_low:+.2f}, {r.ci95_high:+.2f}]"


def label(key):
    if key.startswith("ska"):
        return f"L=10 源 K={key[3:5]}，C={100 if key.endswith('dense') else C}"
    if key in ("deepfp", "gat"):
        return LABEL[key]+" 源 K=50"
    return LABEL[key]


def build():
    blocks = []
    add = blocks.append
    def table(header, rows):
        def fmt(r):
            assert len(r) == len(header)
            return "| "+" | ".join(map(str, r))+" |"
        blocks.append("\n".join([fmt(header), fmt(["---"]+["---:"]*(len(header)-1)),
                                 *(fmt(r) for r in rows)]))

    def figure(name, caption):
        add(f"[{caption} · PDF](figures/{name}.pdf) · [PNG](figures/{name}.png)")

    a = tbl("3a_load").set_index(["K","key"])
    times = tbl("3a_latency").set_index("key")
    b = tbl("3b_estimation").set_index(["scenario","key"])
    c = tbl("3c_network").set_index("key")
    pairs = tbl("3c_sparsity").set_index("key")
    cluster = tbl("3c_cluster").set_index(["scenario","key"])
    d = tbl("3d_throughput")
    eager = d[~d.compiled].set_index(["key","batch"])
    deep = tbl("3d_depth").set_index("key")
    train = tbl("training")
    contrasts = read(OUT/"contrasts.csv").set_index(["scenario","key","reference"])
    audit = read(OUT/"3b/nmse_audit.csv")
    ctx = read_json(OUT/"timing/finished.json")
    pilot = read_json(OUT/"3d/choice.json")
    summary = read(OUT/"3d/pilot.csv")
    compile_info = read_json(OUT/"timing/compile.json")
    src = read_json(OUT/"source_config.json")
    m100 = read_json(OUT/"inputs/K60.json")
    policy = read_json(OUT/"3a/policy.json")
    sparse = pairs.loc["l4_sparse"]
    sk, fp = deep.loc["ska30"], deep.loc["deepfp_deep"]
    m = contrasts.loc[("M100","ska50","gr100")]
    gap = 100*(fp.cpu_mean_ms/sk.cpu_mean_ms-1)
    add("# TCOM 审稿补充实验 · Step 3")
    add(f"默认架构为 SKA-DGU，无神经 F_U/F_W，闭式 MMSE 锚点与逐 AP KKT 保留。双准则预算 C_h = C_eff = {C}。"
        "图中 SKA-DU 沿用仓库的图例名称。所有 WSR 单位为 bit/s/Hz，± 为样本标准差。")
    add("## 建议写入正文的结果")
    add(f"- **线性基线**　K=30 时 P-MMSE 得到 {times.loc['pmmse'].mean_wsr:.2f}，"
        f"L=10 得到 {sk.mean_wsr:.2f}。两者的求解开销不同，见 3A。\n"
        f"- **连续 CSI 误差**　微调从 −20 dB 起改善本次测试，在 −10 dB 提升 "
        f"{contrasts.loc[('nmse-10','ft','ska30')].delta:.2f}。完美 CSI 下降 "
        f"{-contrasts.loc[('nmse0','ft','ska30')].delta:.2f}。建议保留原权重作为完美 CSI 主模型。\n"
        f"- **大规模网络**　K=50 权重零样本迁移至 M=100，相对 G-R-WMMSE 的配对差为 {interval(m)}。"
        f"L=4 匹配重训保留稠密图 {sparse.wsr_pct:.2f}% 的 WSR，CPU 提速 "
        f"{sparse.cpu_factor:.2f} 倍，GPU 单样本延迟增加 {-sparse.gpu_drop_pct:.2f}%。\n"
        f"- **吞吐与深度**　L=10 在 B=64 时为 {eager.loc[('ska30',64)].ms_rb:.3f} ms/RB。"
        f"DeepFP 选定 {pilot['depth']} 层，最终 CPU 相对 L=10 的偏差为 {gap:+.2f}%，"
        f"SKA-DGU 的 WSR 差为 {interval(contrasts.loc[('deep','ska30','deepfp_deep')])}。")
    add(f"**统计限制**　原 1,000 个样本的逐实现 NMSE 比值均值相对目标偏高 "
        f"{audit.raw_relative_pct.min():.2f}%–{audit.raw_relative_pct.max():.2f}%，五档均未满足 2% 门槛。"
        "3B 横轴标为标称 NMSE。独立检验和原面板统计分列。所有模型仅一个训练种子。")
    add("## 共同测试协议")
    add(f"从 [Step 2 锁定配置](../step2_main_and_ablation/selected_config.json) 读取权重，"
        f"原始路径见 [source_config.json](source_config.json)。M=50，N=4，K∈{{10,20,30,40,50}}，"
        "每档 100 拓扑 × 10 衰落，H、S、α 的 SHA-256 与 Step 2 一致。拓扑种子从 42 起，衰落流种子为拓扑种子加 10,000。"
        "S 先为每个 UE 取最强 8 个 AP，再令每个 AP 最多保留 4 个 UE。每 AP 上限 0.2。"
        "全部评估核查掩码外泄漏和逐 AP 功率。")
    add(f"最终延迟仅用独立进程 PID {ctx['pid']} 的结果，固定逻辑 CPU {CORE}，性能等级 {ctx['efficiency_class']}。"
        f"GPU 为 {ctx['gpu']}，PyTorch {ctx['torch']}。OMP、MKL、PyTorch intra/inter 均为 1。"
        "除 3D 批处理外，B=1。预热 1 次后对相同前 20 个实现计时，GPU 每次前后同步。"
        "输入 H/σ、S、α 常驻设备，计入波束初始化、干扰图、求解与投影，排除数据生成、主机传输和外部评分。"
        "神经模型用 complex64，线性和迭代基线用 complex128。G-R-WMMSE 使用仓库批量并行实现，"
        "最大 100 次，收敛容差 10⁻⁶。与旧单样本实现的延迟不混用。延迟单元格为均值 ± 标准差（中位数），单位 ms。")
    add("差值后的方括号为配对 95% 区间。以拓扑为单位对差值均值做 10,000 次百分位 bootstrap，"
        "同一拓扑的十次衰落一起抽取，种子 42。区间描述测试拓扑波动，未校正多重比较，也不覆盖重训练方差。"
        "详见 [配对统计](contrasts.csv) 和 [计时核对](timing/checks.csv)。")
    add("## 3A　集中式非迭代基线")
    add("P-MMSE 采用 [Björnson 与 Sanguinetti 式 (22)–(24)](https://arxiv.org/pdf/1908.03119) 的局部耦合用户集。"
        "对 k 仅堆叠服务 AP 的天线，保留与 k 至少共享一个 AP 的用户列组成 X。"
        "噪声归一化后取虚拟上行功率 p = M P_max / K，方向为 (X Xᴴ + I/p)⁻¹ x_k，按服务集嵌回。"
        "全局 RZF 在所有 AP 上计算 H(HᴴH + I/p)⁻¹ 再掩码。两者都只用给定观测，未引入额外误差协方差。")
    val = policy["validation"]
    add(f"对掩码后的非零列单位化，乘 √q_k，其中 q_k = M P_max r_k / Σᵢrᵢ，"
        f"等功率取 r=1，加权取 r=α。再对每个 AP 乘 min(1, √P_max / ‖V_m‖_F)。无服务用户保持零。"
        f"在独立 300 样本验证集上，等功率与加权的 P-MMSE 分别为 {val['pmmse_equal']:.2f}、"
        f"{val['pmmse_weighted']:.2f}，RZF 分别为 {val['rzf_equal']:.2f}、{val['rzf_weighted']:.2f}。"
        "后续固定使用加权方案。")
    table(["K","P-MMSE 等功率","P-MMSE 加权","RZF 等功率","RZF 加权","L=10"],
          [[k]+[point(a.loc[(k,key)]) for key in ("pmmse_equal","pmmse_weighted","rzf_equal","rzf_weighted","SKA-DGU")]
           for k in KS])
    table(["K=30","WSR","CPU","GPU"],
          [[LABEL[key],point(r),timecell(r,"cpu"),timecell(r,"cuda")] for key,r in times.iterrows()])
    add("神经网络精度复用 Step 2 同一测试集。K=50 时全局掩码 RZF 的加权得分高于 P-MMSE。")
    figure("3a_load","用户负载与预编码")
    add("## 3B　连续估计误差与混合微调")
    add("令 η = 10^(NMSE_dB/10)，ĥ = (1−η)h + √[η(1−η)β] e。"
        "e 独立服从 CN(0,I)，固定种子 3100042，各档复用同一创新。β 为生成 H 的实际路径增益，含阴影。"
        "给定 β，ĥ 与误差联合复高斯，交叉协方差为 [(1−η)η−η(1−η)]βI = 0，"
        "所以 E[h∣ĥ,β] = ĥ，再取条件期望得 E[h∣ĥ] = ĥ。"
        "生成 Ŝ 和 α̂ 只用 Ĥ。各算法只见观测量，输出波束在真实 H、α 下评分。")
    add("微调从 Step 2 的 L=10、K=30 权重开始，样本独立均匀抽取 −20、−15、−10 dB。"
        "采用 AdamW，固定学习率 10⁻⁴，batch=64，2,000 步。末层及权重 0.3 的深度监督都在真实信道上计算。"
        "同一 300 个验证样本按每个拓扑三档各一次选择权重。")
    table(["方法","完美","−25 dB","−20 dB","−15 dB","−10 dB","−5 dB"],
          [[LABEL[k]]+[point(b.loc[(f"nmse{db}",k)]) for db in LEVELS]
           for k in ("ska30","ft","gr100","wmmse5","deepfp","gat","pmmse")])
    table(["微调相对原权重"]+["完美" if not db else str(db) for db in LEVELS],
          [["Δ WSR 与 95% 区间"]+[interval(contrasts.loc[(f"nmse{db}","ft","ska30")]) for db in LEVELS]])
    add("零样本 SKA-DGU 在 −10 和 −5 dB 落后 GAT，微调后在上述两点均领先。"
        "微调在完美 CSI 与 −25 dB 有代价，适用范围应随估计质量说明。")
    add("### 标称误差与实测偏差")
    table(["dB","η","逐实现均值","偏差 %","能量总比","原始相关度","除以 √β 后均值","标准化相关度","重复采样比值","重复采样相关度"],
          [[int(r.db), f"{r.eta:.6f}", f"{r.raw:.6f}", f"{r.raw_relative_pct:+.2f}",
            f"{r.aggregate:.6f}", f"{r.raw_corr:.5f}", f"{r.normalized:.6f}", f"{r.normalized_corr:.5f}",
            f"{r.repeated_ratio:.6f}", f"{r.repeated_corr:.5f}"] for r in audit.itertuples()])
    add("逐实现统计为 mean(‖H−Ĥ‖²/‖H‖²)，能量总比为 Σ‖H−Ĥ‖²/Σ‖H‖²，"
        "相关度为堆叠样本后归一化复内积的模。固定 H 和 β 后，逐实现比值对创新的条件期望为 "
        "η² + η(1−η) N Σβ / ‖H‖²。少数高增益链路和随机分母使该均值偏离 η。"
        "保留原始 H 与独立 e，未筛种、校准或缩放噪声。")
    add("单元测试在 1,000 个独立、方差有界的样本上断言五档相对偏差 <2%、相关度 <0.005。"
        "另外保留实际 1,000 组 β，各重采 128 次独立信道和创新，先组内累加能量再对比值求均值，"
        f"最大相对偏差 {100*(audit.repeated_ratio/audit.eta-1).abs().max():.3f}%，"
        f"最大相关度 {audit.repeated_corr.max():.5f}。两项检验均通过。"
        "这些补充采样只做分布验证，未参与 WSR 评分。详见 [诊断](3b/nmse_audit.csv)。")
    figure("3b_estimation","连续估计误差")
    add("## 3C　M=100 与慢变分簇")
    add(f"920 × 920 m²，100 AP，N=4，60 UE，6 个热点，标准差 50 m，热点比例 0.8。"
        f"20 个拓扑各 10 衰落。新场景采用严格间距检查，最小 AP 间距 {min(m100['minimum_spacing']):.3f} m。"
        f"原生成器的近邻检查范围过小，旧 M=50 样本最小间距为 {min(read_json(OUT/'inputs/K30.json')['minimum_spacing']):.2f} m，保留原测试集以满足哈希约束。"
        "DeepFP 和 GAT 采用原 K=50 权重。L=10 的两个稠密对照只在推理时改变图预算。")
    table(["M=100，K=60","WSR","服务 AP/UE","边/UE","密度 %","CPU","GPU"],
          [[label(key),point(r),f"{r.serving_per_ue:.2f}",f"{r.edges_per_ue:.2f}",f"{r.density_pct:.2f}",
            timecell(r,"cpu"),timecell(r,"cuda")] for key,r in c.iterrows()])
    add("边统计有不同含义。SKA-DGU 与 GAT 统计实际消息边，P-MMSE 统计当前 UE 的服务子阵，"
        "G-R-WMMSE 与 DeepFP 统计密集信道耦合。后三者没有等价的神经消息图。"
        "所有方法的物理非零支持都限制在服务集。")
    table(["C=8 相对 C=100","WSR 保留 %","Δ WSR 与 95% 区间","降密度 %","CPU 降时 %","GPU 降时 %","CPU 倍数","GPU 倍数"],
          [[label(key),f"{r.wsr_pct:.2f}",interval(contrasts.loc[("M100",key,r.reference)]),
            f"{r.density_drop_pct:.2f}",f"{r.cpu_drop_pct:.2f}",f"{r.gpu_drop_pct:.2f}",
            f"{r.cpu_factor:.2f}×",f"{r.gpu_factor:.2f}×"] for key,r in pairs.iterrows()])
    small = b.loc[("nmse0","ska30")]
    big = c.loc["ska30"]
    add(f"相同 K=30 权重在 M=50/K=30 与 M=100/K=60 的实际边数为 {small.edges_per_ue:.2f} 和 "
        f"{big.edges_per_ue:.2f}，密度从 {small.density_pct:.2f}% 变为 {big.density_pct:.2f}%。"
        f"服务预算为 8，每个分支预算为 {C}，故每用户并集至多 {8+2*C} 条边，"
        f"密度上界为 {8+2*C}/M。该结论仅针对图密度，端到端耗时还包括稠密物理运算和初始化。")
    add("两组 L=10 的稠密对照均沿用按 C=8 训练的权重。L=4 各自重训后，"
        "稀疏图在全部 20 个拓扑上的平均 WSR 都低于稠密图。损失很小，但具有一致方向。"
        "表中倍数为稠密耗时除以稀疏耗时，降时为 1 减稀疏与稠密耗时之比。"
        "本机三组稀疏图的 CPU 优势都很明显，GPU 单样本则均略慢。")
    add("匹配重训用同一初始化哈希、同一 400 张新训练地图及逐步一致的阴影与衰落抽样。"
        "batch=32，AdamW，3,000 步，初始学习率 3×10⁻⁴，在第 1,000、1,900、2,500 步后分别变为初值的 "
        "0.4、0.15、0.05，深度监督权重 0.3。新训练地图缓存由稀疏模型首次构建，耗时包含在该模型墙钟时间内。")
    figure("3c_scale","大规模网络稀疏与稠密对照")
    add("### 分簇与权重")
    add("保持瞬时信道用于波束求解。仅改 S 时按 β 排序并沿用双侧容量限制。"
        "同时改 α 时取 1/(√(N Σ_m β_mk/σ²) + 10⁻⁶)，再按用户均值归一化。"
        "原采样器对每次衰落重抽阴影。含阴影 β 表示该实现的局部平均增益。"
        "另用路径损耗乘阴影增益期望构造固定 β，同一拓扑十次衰落共用，单独检验真正跨衰落固定的分簇。")
    keys = ("ska30","wmmse100","gr100","deepfp","gat","pmmse")
    for sc, name in (("beta","含阴影 β"),("geometry","固定 β")):
        add(f"#### {name}")
        rows = []
        for key in keys:
            i, s, w = [cluster.loc[(p,key)] for p in ("instant",sc,sc+"_both")]
            rows.append([LABEL[key],point(i),point(s),point(w), f"{w.mean_instant:.2f} ± {w.std_instant:.2f}",
                         f"{s.retention_fixed_alpha_pct:.2f} / {w.retention_fixed_alpha_pct:.2f}"])
        table(["方法","瞬时基准","仅 S","S、α 同改（新 α 评分）","同改后用原 α 复算","原 α 保留 %（仅 S / 同改）"], rows)
    add("新 α 评分改变了目标函数，横向损失以原 α 复算列为准。"
        f"L=10 仅按含阴影 β 分簇的保留率为 {cluster.loc[('beta','ska30')].retention_fixed_alpha_pct:.2f}%，"
        f"改用固定 β 时为 {cluster.loc[('geometry','ska30')].retention_fixed_alpha_pct:.2f}%。")
    figure("3c_clusters","原始权重下的分簇影响")
    add("## 3D　GPU 批处理与延迟匹配")
    add("每个批次打包独立标准信道，模拟并行调度的多个 RB。按测试顺序连续取样，耗尽后从头循环。"
        "下表每格为总均值 ms / 折合 ms·RB⁻¹。RB 成本按总时间除以批大小计算。"
        "这些结果描述求解吞吐，未计入物理 OFDM 链路、调度、排队或数据搬移。")
    keys = ("L4","L5","ska30","deepfp","deepfp_large","gat","gr100","pmmse")
    rows = []
    for key in keys:
        vals = [eager.loc[(key,batch)] for batch in (1,16,32,64)]
        rows.append([LABEL[key]]+[f"{v.mean_ms:.2f} / {v.ms_rb:.3f}" for v in vals]+
                    [f"{vals[-1].speedup_per_rb:.2f}×",f"{vals[-1].rb_per_second:.1f}"])
    table(["GPU","B=1","B=16","B=32","B=64","64 对 1 吞吐倍数","B=64 RB/s"],rows)
    if not compile_info["enabled"]:
        add("本机 CUDA Inductor 检查未通过，跳过可选 torch.compile 测试。"
            f"检测返回 {compile_info['reason']}。详见 [编译检查](timing/compile.json)。")
    else:
        add("可选编译结果见 [吞吐表](tables/3d_throughput.csv) 与 [编译记录](timing/compile.json)。")
    figure("3d_batch","GPU 资源块批处理")
    add("### DeepFP 深度公平性")
    p = summary[(summary.key=="deepfp") & summary.depth.eq(pilot["depth"])].iloc[0]
    add(f"独立预选固定在同一逻辑 CPU {CORE}，对未训练的 9–20 层候选正反各扫一遍，"
        f"每遍每层预热后 20 次，按平均 CPU 延迟与 L=10 的绝对差最小选层。"
        f"目标实测 {pilot['reference']:.2f} ms，选定 {pilot['depth']} 层，预选 {p['mean']:.2f} ms。"
        "只训练这个新增深度。完全沿用 DeepFP K=30 训练参数，MRT 初始化，隐藏宽度 64，"
        "AdamW 权重衰减 0，学习率 10⁻³，梯度裁剪 5，6,000 步，batch=64。"
        "最终报告值全部来自训练后的统一复测。")
    table(["模型","WSR","实参数","MFLOPs","MMACs","CPU","GPU"],
          [[LABEL[key],point(r),f"{int(r.params):,}",f"{r.flops/1e6:.2f}",f"{r.macs/1e6:.2f}",
            timecell(r,"cpu"),timecell(r,"cuda")] for key,r in deep.iterrows()])
    add(f"最终 DeepFP-Deep 与 SKA-DGU L=10 的 CPU 差为 {fp.cpu_mean_ms-sk.cpu_mean_ms:+.2f} ms "
        f"({gap:+.2f}%)。此处只匹配 CPU 延迟。SKA-DGU 的实参数更多，单样本 GPU 延迟高于 DeepFP-Deep，"
        "推理 FLOPs 较少。计数沿用 Step 2 的实数等价口径，20 个实际推理图取均值，"
        "复数 MAC 计 4 个实 MAC，另计求解与标量运算，排除索引及内存移动。"
        "详见 [计数口径](3d/convention.json)、[预选耗时](3d/pilot.csv) 和 [批量统计](tables/3d_throughput.csv)。")
    add("## 训练、复现与文件")
    rows = []
    for r in train.itertuples():
        rows.append([LABEL[r.key],r.steps,int(r.best_step),f"{int(r.params):,}",f"{r.minutes:.2f}",
                     f"[best.pt]({r.checkpoint})"])
    table(["新增任务","步数","入选步","实参数","墙钟 min","权重"], rows)
    add("初始种子 42。微调与匹配训练的训练拓扑从 42000000 起，衰落流与估计流按 4200000、5100000 加步号设置。"
        "训练与验证独立，验证拓扑从 1000000 起。原始样本、信道和权重哈希、实际选中权重、逐次计时与分析脚本见下列目录。")
    add("- [输入及哈希](inputs/) · [旧文件哈希](protected.json) · [训练配置与日志](runs/) · [训练汇总](tables/training.csv)\n"
        "- [线性基线](3a/) · [误差样本](3b/samples/) · [迁移与分簇样本](3c/samples/) · [深度与成本](3d/)\n"
        "- [计时明细](timing/samples.csv) · [计时统计](timing/summary.csv) · [统计表](tables/) · [单元测试](logs/unittest.log)\n"
        "- [命令与配置](reproduction.json) · [完整性清单](manifest.json)")
    return "\n\n".join(blocks)+"\n"



def main():
    report = build()
    commands = [
        "scripts/evaluate/prepare_step3.py",
        "scripts/evaluate/step3_linear.py",
        "scripts/evaluate/step3_scenarios.py zero",
        "scripts/evaluate/step3_nmse_audit.py",
        "scripts/train/train_step3.py ft",
        "scripts/evaluate/step3_scenarios.py ft",
        "scripts/evaluate/step3_scenarios.py large",
        "scripts/train/train_step3.py matched",
        "scripts/evaluate/step3_scenarios.py matched",
        "scripts/evaluate/step3_scenarios.py slow",
        "scripts/measure/calibrate_step3.py",
        "scripts/train/train_step3_deep.py",
        "-m scripts.evaluate.step3_deep",
        "-m scripts.measure.measure_step3",
        "scripts/evaluate/step3_contrasts.py",
        "scripts/measure/tables_step3.py",
        "scripts/plot/plot_step3.py",
        "-m unittest discover -s tests -v",
        "scripts/measure/report_step3.py",
    ]
    store("reproduction.json", dict(commands=["python "+cmd for cmd in commands], seed=42, C_STAR=C,
        cwd="repository root", environment=dict(PYTHONPATH="src", OMP_NUM_THREADS=1, MKL_NUM_THREADS=1,
        PYTHONUTF8=1, PYTHONDONTWRITEBYTECODE=1, TEMP="step3_tcom_strengthening/temp"),
        core=CORE, source="source_config.json", input_seeds="inputs/K*.json",
        training="tables/training.csv", keys=["ft", "l4_sparse", "l4_dense", "deepfp_deep"]))
    protected = read_json(OUT/"protected.json")
    changed = [p for p, h in protected.items() if not (PROJECT_ROOT/p).exists() or sha(PROJECT_ROOT/p)!=h]
    if changed:
        raise ValueError(changed[:5])
    for rel in re.findall(r"\]\(([^)]+)\)", report):
        if rel != "manifest.json" and not rel.startswith("https://"):
            assert (OUT/rel).exists(), rel
    path = OUT/"report.md"
    if path.exists():
        assert path.read_text(encoding="utf-8") == report
    else:
        with path.open("x", encoding="utf-8") as fp:
            fp.write(report)
    inputs = ["src/cf_mimo/physics/channel.py","src/cf_mimo/physics/topology.py",
              "src/cf_mimo/physics/estimation.py","src/cf_mimo/evaluation/step3.py",
              "src/cf_mimo/solvers/centralized.py","tests/test_step3.py",
              "scripts/measure/cost_step2.py","scripts/evaluate/imperfect_csi_wmmse_baselines.py",
              "scripts/train/train_deepfp_cf.py"]
    inputs += [str(p.relative_to(PROJECT_ROOT).as_posix()) for p in (PROJECT_ROOT/"scripts").glob("*/*step3*.py")]
    files = {p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob("*"))
             if p.is_file() and "temp" not in p.relative_to(OUT).parts
             and p.name!="manifest.json" and p.suffix!=".log"}
    store("manifest.json", dict(complete=True, C_STAR=C, protected=len(protected), changes=changed,
          raw_nmse_2pct_pass=bool(read(OUT/"3b/nmse_audit.csv").raw_ok.all()),
          compiled=read_json(OUT/"timing/compile.json")["enabled"],
          code={name:sha(PROJECT_ROOT/name) for name in inputs}, hashes=files))
    print("Verified", len(protected), "protected files and", len(files), "new files")


if __name__ == "__main__":
    main()
