"""Generate the Step 2 Markdown comparison from the verified Step 2 tables."""
import pandas as pd
from cf_mimo.evaluation.step2 import (
    OUT, LOCK, SKA, KS, GRID, ARMS, DEPTHS, read, read_json, name,
)
from cf_mimo.evaluation.final_r3 import LABEL

LABELS = {"WMMSE100":"WMMSE-100","WMMSE5":"WMMSE-5","GR100":"G-R-WMMSE-100",
          "GR10":"G-R-WMMSE-10","gat":"Bipartite-GAT","deepfp":"DeepFP",
          "deepfp_large":"DeepFP-Large","rzf":"Fast RZF",SKA:"SKA-DGU L=10",
          "ska":"原论文 L=4","L10":"原论文 L=10","arm1":"Direct-UW + MLP-V",
          "arm2":"MMSE-UW + MLP-V"}
ARMLABEL = {"full":"Full", "no_curvature":"去曲率调制", "no_damping":"固定 τ = 1",
            "no_gradient":"去线性项残差", "no_ds":"去深度监督", "with_uw":"加回神经 U/W"}
PANELS = {"rayleigh":"Rayleigh 尺度 η", "rician":"Rician 因子 κ", "los":"LoS 强度 γ",
          "random":"随机非服务链路缺失", "targeted":"最弱系数缺失"}


def label(k):
    return LABELS.get(k, "SKA-DGU L="+k.split("_")[0][1:])


def table(header, rows):
    def line(cells):
        if len(cells)!=len(header):
            raise ValueError(cells)
        return "| " + " | ".join(map(str,cells)) + " |"
    return "\n".join([line(header),line([":---"]+["---:"]*(len(header)-1)),*map(line,rows)])


def data(name):
    return read(OUT/(name+".csv"))


def rate(r):
    return f"{r.mean_wsr:.3f} ± {r.std_wsr:.3f}"


def lat(r,d):
    avg = r[d+"_mean_ms"]
    if pd.isna(avg):
        return "—"
    return f"{avg:.2f} ± {r[d+'_std_ms']:.2f} ({r[d+'_median_ms']:.2f})"


def compare(r):
    return f"{r.delta:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]"


def picture(i):
    return f"![Fig. {i}](fig{i}/figure.png)"


def build():
    cfg = read_json(LOCK)
    if not cfg["complete"]:
        raise ValueError("Incomplete Step 2")
    res = []
    w = res.append
    allrows = data("all_methods").set_index("key")
    comparisons = data("comparison").set_index(["key","reference"])
    df = data("table_II")
    ab = data("table_III")
    spec = read_json(OUT/"timing/protocol.json")
    w("# Step 2　SKA-DGU 主曲线与核心消融")
    w("[锁定配置与权重索引](selected_config.json) · [结构化汇总](summary.json) · [全部方法](all_methods.csv) · [配对差值](comparison.csv)")
    w(f"**C_STAR = {cfg['C_STAR']}**。Step 1 的双准则 C = 8 在 L = 4、10 分别保留同深度稠密图 WSR 的 {cfg['retention_pct']['L4']:.3f}%、{cfg['retention_pct']['L10']:.3f}%。按首项规则锁定 C_h = C_eff = 8。主模型采用闭式 MMSE U/W 和逐 AP KKT V 头。复用 Step 1 的 K = 30 四层及十层权重，新训 15 个模型，均完成 6,000 步。")
    best = comparisons.loc[("L10_K30","L10")]
    w(f"**主要取舍**　L=10 相对原论文平均 WSR 变化 {best.delta:+.3f} bps/Hz，保留 {100*best.mean_wsr/allrows.loc['L10'].mean_wsr:.2f}%。CPU 和 GPU 延迟降幅分别为 {best.cpu_reduction_pct:.2f}% 和 {best.cuda_reduction_pct:.2f}%。L=5 在参数量少于 DeepFP-Large 与 GAT 的同时，WSR 分别高出 {comparisons.loc[('L5_K30','deepfp_large')].delta:.3f} 和 {comparisons.loc[('L5_K30','gat')].delta:.3f} bps/Hz。")
    w("## 与原论文的同机配对比较")
    w("新旧两版均使用本次同一进程的实测延迟。下面的延迟降幅取正值表示更快，WSR 差值为新版减原版，方括号为拓扑配对 95% 区间。变化同时包含移除 U/W 和 C 从 24 缩到 8，两者的单因素效应见 Table III 与 Step 1。")
    rows=[]
    for l,old in ((4,"ska"),(10,"L10")):
        key=f"L{l}_K30"
        r=comparisons.loc[(key,old)]
        b=allrows.loc[old]
        rows.append([l,f"{b.mean_wsr:.3f} → {r.mean_wsr:.3f}",compare(r),
                     f"{int(b.params):,} → {int(r.params):,}",f"{100*(1-r.params/b.params):.2f}%",
                     f"{b.cpu_mean_ms:.2f} → {r.cpu_mean_ms:.2f} ({r.cpu_reduction_pct:+.2f}%)",
                     f"{b.cuda_mean_ms:.2f} → {r.cuda_mean_ms:.2f} ({r.cuda_reduction_pct:+.2f}%)"])
    w(table(["L","WSR","Δ WSR [95% CI]","有效实参数","参数降幅","CPU ms (降幅)","GPU ms (降幅)"],rows))
    w("## Table II　主表与参数匹配")
    w("K = 30，主表和消融表 WSR 均为 1,000 个样本的均值 ± 样本标准差，单位 bps/Hz。CPU 和 GPU 以 ms 表示 20 次测量的均值 ± 样本标准差，括号内为中位数。MFLOPs / MMACs 均按单样本计算。WMMSE 仅测 CPU。")
    rows=[]
    for _,r in df.iterrows():
        rows.append([label(r.key),rate(r),f"{r.retention_wmmse_pct:.2f}%",f"{int(r.effective_params):,}",
                     f"{r.flops/1e6:.2f} / {r.macs/1e6:.2f}",lat(r,"cpu"),lat(r,"cuda"),
                     "—" if pd.isna(r.minutes) else f"{r.minutes:.2f}"])
    w(table(["方法","WSR","相对 WMMSE-100","有效实参数","MFLOPs / MMACs","CPU","GPU","训练 min"],rows))
    w("[主表 CSV](table_II.csv) · [统一计时原始记录](timing/samples.csv) · [计算量拆分](cost/summary.csv)")
    w("相对 G-R-WMMSE-100，十层主模型的 WSR 高 0.588 bps/Hz，CPU 和 GPU 延迟分别低 89.74% 和 95.59%。相对 WMMSE-100，十层主模型保留 94.25% 的 WSR。五层在 CPU 上比两种参数匹配基线都快，在 GPU 上比两种基线都慢。")
    w(table(["参数匹配","参数差","Δ WSR [95% CI]","CPU 降幅","GPU 降幅"],
            [[f"L={l} 对 {label(key)}",f"{int(r.delta_params):+,}",compare(r),
              f"{r.cpu_reduction_pct:+.2f}%",f"{r.cuda_reduction_pct:+.2f}%"]
             for l in (4,5) for key in ("deepfp_large","gat") for r in [comparisons.loc[(f"L{l}_K30",key)]]]))
    w("## Table III　组件单变量消融")
    w("每行相对同层数 Full 取差。各层独立，初始 V 头逐字节核验，共享训练采样流。曲率、阻尼、线性项分别钳制为 Δ ln a = 0、τ = 1、Δb = 0，保留其余物理特征与系数。去深度监督只把 λ_ds 设为 0。反向消融仅恢复神经 U/W，旧 V 头仍卸载。")
    rows=[]
    for _,r in ab.iterrows():
        rows.append([int(r.depth),ARMLABEL[r.arm],rate(r),compare(r) if r.arm!="full" else "参照",
                     f"{int(r.effective_params):,} / {int(r.params):,}",lat(r,"cpu"),lat(r,"cuda"),f"{r.minutes:.2f}"])
    w(table(["L","变体","WSR","Δ WSR [95% CI]","有效 / 注册","CPU","GPU","训练 min"],rows))
    w("为保持初始化与前向单变量对照，输出层维度固定。有效参数扣除不影响输出的固定行及偏置，曲率和阻尼各减 516，线性项减 4,128。原论文按整个活跃模块统计时可取本表注册数。实际计算量包含被钳制前的原解码器运算。[消融明细](table_III.csv) · [初始 V 头校验值](v_initialization.json)")
    for _,r in ab[ab.arm.isin(["with_uw","no_ds"])].iterrows():
        ref=allrows.loc[r.reference]
        w(f"- L={int(r.depth)} {ARMLABEL[r.arm]}后 WSR 变化 {r.delta:+.3f}，CPU 变化 {r.cpu_mean_ms-ref.cpu_mean_ms:+.2f} ms，GPU 变化 {r.cuda_mean_ms-ref.cuda_mean_ms:+.2f} ms。")
    w("在本种子下，四层和十层的去深度监督模型都优于对应 Full。十层去深度监督在第 6,000 步的验证 WSR 为 205.444，Full 为 205.022。本实验没有证据表明 λ_ds = 0.3 能改善最终精度。为保持预先锁定的协议，主表和迁移测试仍使用原 Full 权重。")
    w("## Fig. 3　各负载分别训练")
    m=data("fig3/summary").set_index(["K","key"])
    per=data("fig3/paper_deltas")
    training=data("fig3/training").set_index("K")
    rows=[]
    for k in KS:
        r=m.loc[(k,SKA)]
        orig=per[(per.K==k)&(per["mode"]=="per_K")].iloc[0]
        rows.append([k,rate(r),f"{orig.paper_mean:.3f}",compare(orig),
                    *[f"{m.loc[(k,key)].mean_wsr:.3f}" for key in ("WMMSE100","GR100","deepfp","gat")],
                    f"{training.loc[k].minutes:.2f}"])
    w(table(["K","L=10 WSR","原文 L=10","Δ WSR [95% CI]","WMMSE-100","G-R-100","DeepFP","GAT","训练 min"],rows))
    w("新版逐负载训练的平均 WSR 均低于原论文模型，差距为 0.756–1.134 bps/Hz。K=10 时新版均值高于 WMMSE-100，K=20 至 50 时低于 WMMSE-100。")
    w("K=30 复用 Step 1，表中时间沿用原训练记录。各负载 L=10 均为 1,058,670 个有效实参数。[全部均值和标准差](fig3/summary.csv) · [逐样本](fig3/samples.csv) · [权重与用时](fig3/training.csv)")
    w(picture(3))
    w("## Fig. 4　深度与迭代次数")
    rows=[]
    for i,n in enumerate(GRID):
        it=[allrows.loc[f"{key}{n}"] for key in ("WMMSE","GR")]
        front=["—","—"] if i>=len(DEPTHS) else [DEPTHS[i],f"{allrows.loc[f'L{DEPTHS[i]}_K30'].mean_wsr:.3f} / {allrows.loc[f'L{DEPTHS[i]}_K30'].cpu_mean_ms:.2f}"]
        rows.append([*front,n,*[f"{r.mean_wsr:.3f} / {r.cpu_mean_ms:.2f}" for r in it]])
    w("各列独立按深度或迭代数递增，单元格为 WSR / CPU ms。额外补测原 Fig. 4 的两条求解器迭代曲线。[完整数据](fig4/pareto.csv)")
    w(table(["L","SKA-DGU","迭代数","WMMSE","G-R-WMMSE"],rows))
    w(picture(4))
    w("## Fig. 5　双负载逐用户速率 CDF")
    stats=pd.concat([data(f"fig5/percentiles_K{k}") for k in (10,30)])
    w("保留零速率，计算未加权 R_k 的经验 CDF。每个模型在 K=10、30 分别对应 10,000、30,000 个用户观测。使用 α 加权回算 WSR，并与原始逐样本 WSR 核对。")
    w(table(["K","方法","P5","P10","中位数","平均速率"],
            [[r.K,label(r.key),f"{r.p05:.3f}",f"{r.p10:.3f}",f"{r.p50:.3f}",f"{r.mean:.3f}"] for r in stats.itertuples()]))
    q=data("fig5/quintiles").set_index(["quintile","key"])
    w("K=30 时，在每个样本内按用户的信道总能量从强到弱分为五组。每组 6,000 个用户观测，保留率为组内平均速率之比。")
    w(table(["组别","WMMSE-100 均值","SKA-DGU 均值","SKA-DGU 保留率","G-R-100","DeepFP","GAT"],
            [[i,f"{q.loc[(i,SKA)].wmmse_mean:.3f}",f"{q.loc[(i,SKA)]['mean']:.3f}",
             *[f"{q.loc[(i,key)].retention_pct:.2f}%" for key in (SKA,"GR100","deepfp","gat")]] for i in range(1,6)]))
    w("[K=10 逐用户](fig5/rates_K10.csv) · [K=30 逐用户](fig5/rates_K30.csv) · [五分位](fig5/quintiles.csv) · [K=10 回算](fig5/audit_K10.csv) · [K=30 回算](fig5/audit_K30.csv)")
    w("在 K=30 时，SKA-DGU 的 P10 为 0.910，高于 WMMSE-100 的 0.015，但其中位数较低。最弱信道组的均值保留率为 97.69%，最低保留率出现在第三组（89.12%）。信道能量分组与按实际速率选取尾部对应不同人群。")
    w(picture(5))
    w("## Fig. 6　验证轨迹")
    traces=data("fig6/validation")
    rows=[]
    for key in ("L4_K30","deepfp","arm2","arm1","L10_K30","L10_K30_no_ds"):
        g=traces[traces.key==key].set_index("step")
        rows.append(["L=10 去深度监督" if key.endswith("no_ds") else label(key),
                     *[f"{g.loc[s].val_wsr:.3f}" for s in (1,200,1000,2000,4000,6000)],
                     f"{g.val_wsr.max():.3f} ({g.val_wsr.idxmax()})"])
    w(table(["方法","1","200","1,000","2,000","4,000","6,000","最高值 (步)"],rows))
    w("原仓库 convergence_k30 的三个对照与当前验证张量完全相同，raw 值与 R3 一致。采用第 1 步及每 200 步的实测值。DeepFP 的原训练学习率为 0.001，两个 MLP-V 对照为 0.0003。只对齐验证集和步数。[16 条完整验证轨迹](fig6/validation.csv)")
    w(picture(6))
    w("## Fig. 7　固定权重的双向负载泛化")
    x=data("fig7/summary").set_index(["K","train_K","key"])
    rows=[]
    for k in KS:
        y=x.loc[(k,30,SKA)]
        old=per[(per.K==k)&(per["mode"]=="K50_transfer")].iloc[0]
        rows.append([k,f"{m.loc[(k,SKA)].mean_wsr:.3f}",rate(x.loc[(k,50,SKA)]),f"{old.delta:+.3f}",
                     rate(y),f"{y.mean_wsr-m.loc[(k,SKA)].mean_wsr:+.3f}",rate(x.loc[(k,30,"deepfp")]),rate(x.loc[(k,30,"gat")])])
    w(table(["测试 K","逐 K 训练","SKA 训 50","对原文训 50 Δ","SKA 训 30","对逐 K Δ","DeepFP 训 30","GAT 训 30"],rows))
    w("对角线复用同负载结果。K=30 的模型在 40、50 上无需微调。图左的 DeepFP、GAT 训 50 曲线沿用 R3 记录。[迁移汇总](fig7/summary.csv) · [逐样本及权重哈希](fig7/samples.csv)")
    w("K=30 权重上推至 40、50 时，分别保留逐负载训练结果的 99.77%、99.42%。下推至 10 时损失 11.048 bps/Hz。K=50 权重下推至 10、20 时比原论文同方向迁移高 4.281、1.956，但在 30、40 时分别低 0.581、0.915。")
    w(picture(7))
    for i in (8,9):
        w("## Fig. 8　跨信道分布偏移" if i==8 else "## Fig. 9　缺失 CSI")
        w(("沿用原图的服务关系和变换后的权重。按坐标核验信道、服务掩码、用户权重 SHA-256。相对值以该坐标 G-R-WMMSE-100 均值为分母。" if i==8 else
           "真信道按原协议缩放，在受损信道上重建服务关系和权重，在真信道上评分。随机缺失只作用于非服务链路，定向缺失按全体复系数从弱到强删除，包含服务边。原档保存了真信道摘要与压缩掩码，逐位核验删除及关联掩码，并重建估计信道核对 SHA-256。零缺失点使用原 Fig. 9 的缩放和分批口径。"))
        d=data(f"fig{i}/comparison")
        if i==8:
            w("相对原文，三个分布的 47 点均有损失，Rician 的平均差距最小。LoS 强度 γ=4 时新版为 207.609，原文为 211.332，同为无 U/W 的 C=24 为 211.332。该点的主要差距出现在缩减预算之后。")
        else:
            w("相对原文，随机缺失 20%–50% 时新版略高。最弱系数缺失 90% 是本次 69 个坐标中损失最大的一点，新版 106.092，原文 112.037，Step 0 为 112.339。若部署侧经常出现严重 CSI 缺失，需单独考虑该损失。")
        w(table(["曲线","点数","平均 Δ WSR","最差 Δ WSR (坐标)","最佳 Δ WSR","新版均值更高的点数"],
                [[PANELS[k],len(g),f"{g.delta.mean():+.3f}",f"{g.delta.min():+.3f} ({g.loc[g.delta.idxmin()].x:g})",
                  f"{g.delta.max():+.3f}",int((g.delta>0).sum())] for k,g in d.groupby("panel",sort=False)]))
        w(f"Δ WSR 以原论文十层模型为参照。下方另列同样关闭 U/W 时，分别用 C=8 与 Step 0 的 C=24 重训所得的差值。两个模型在同一输入上配对。[逐坐标数据](fig{i}/comparison.csv) · [逐样本数据](fig{i}/samples.csv) · [对照 Step 0](fig{i}/step0_paired.csv) · [输入哈希](fig{i}/inputs.csv)")
        w(table(["曲线","相对 C=24 平均差","最差差值 (坐标)","最佳差值 (坐标)"],
                [[PANELS[k],f"{g.delta_vs_step0.mean():+.3f}",f"{g.delta_vs_step0.min():+.3f} ({g.loc[g.delta_vs_step0.idxmin()].x:g})",
                  f"{g.delta_vs_step0.max():+.3f} ({g.loc[g.delta_vs_step0.idxmax()].x:g})"] for k,g in d.groupby("panel",sort=False)]))
        w(picture(i))
        w("<details>\n<summary>展开全部坐标与对照</summary>\n")
        w(table(["曲线","横坐标","新版 WSR","原文 L=10","Δ WSR [95% CI]","G-R-100","DeepFP","GAT",
                "相对 G-R-100" if i==8 else "WMMSE-5"],
                [[PANELS[r.panel],f"{r.x:g}",rate(r),f"{r.full_mean:.3f}",compare(r),
                  *[f"{r[LABEL[k]]:.3f}" for k in ("GR100","deepfp","gat")],
                  f"{r.pct:.2f}%" if i==8 else f"{r[LABEL['WMMSE5']]:.3f}"] for _,r in d.iterrows()]))
        w("</details>")
    w("## 复现与限制")
    if "precision_sha256" in spec:
        w(f"- **计时核验**　全部 39 种配置共 1,400 次测量，均来自一次进程的原始记录。K=30 最大 WSR 偏差为 0.001116。附加 K=10 的 CPU 样本 9 在初次汇总时触发了 0.01 的数值检查，原始偏差为 0.012251。独立复现了 CPU 单样本、GPU 单样本和 GPU 批量的原始得分，20 个样本的边掩码全部一致。改用 complex128 直接累加非目标用户干扰复核后，最大差异为 0.000450。汇总从同一进程保存的 70 份原始 CSV 恢复，没有替换任何计时或主评估得分。[逐项数值复核](timing/{spec['run_id']}/precision_K10.csv) · [原测速源码](timing/measured_source.py)")
    w(f"- 严格使用同一独立测速进程，PID {spec['pid']}，Windows P-core 逻辑处理器 {spec['logical_cpu']}，进程亲和掩码 {spec['process_mask']}。{spec['cpu']}，{spec['gpu']}，PyTorch {spec['torch']}。OMP、MKL、PyTorch 算子内及算子间线程数均为 1。每个方法每个设备 batch=1，以样本 0 预热一次，再测样本 0–19。GPU 每次计时前后同步。初始化、构图、前向、掩码及投影均计入，排除生成、关联、传输、外部打分和读写。WMMSE 采用 AP 串行实现，G-R 采用并行向量化实现，均为 complex128。[测速协议](timing/protocol.json) · [统计](timing/summary.csv)")
    w("- 理论运算量按同 20 个输入的实际算子形状及迭代路径估算。MAC 只计矩阵与线性收缩，复数 MAC 折算 4 个实 MAC，1 个实 MAC 计 2 FLOPs。总 FLOPs 另含标量、激活、归一化及求解。复数 LU 近似为 8n³/3 + 8n²r，Hermitian 谱分解按 8n³/3 估算，求向量另加 8n³。该项随库实现而变，另附排除该项的结果。索引、比较、Top-k、访存及 Python 控制开销不计。[完整约定](cost/protocol.json) · [逐样本运算量](cost/samples.csv)")
    w("- M=50，N=4，D=128，seed=42，AdamW，batch=64，初始 lr=0.0003，λ_ds=0.3，训练 6,000 步。所有新模型保留随机流和初始权重核对记录。按固定 100 × 3 验证集最佳 WSR 选择权重。离线训练最多两项并行，墙钟时间含训练、验证和保存，会受同时运行的任务影响。原存档方法直接复用精度，未重训。")
    w("- 测试集为同一套 100 拓扑 × 10 衰落，拓扑种子 42–141，衰落种子为拓扑种子加 10,000。差值区间基于 100 个配对拓扑均值的双侧 t 区间。仅有一个训练种子，且 Step 1 用同一测试集选择过 C。本次比较不能代替独立盲测、多种子检验或整条曲线的同时置信带。")
    w("- 已复核 1,574 个历史文件的 SHA-256，覆盖 Step 0、Step 1 和本次使用的论文存档。K=30 的逐用户 G-R-WMMSE 速率取自原始求解器文件，DeepFP 和 GAT 缺少逐用户记录，使用原 checkpoint 恢复。基线 WSR 均取自存档。全套单元测试 141 项通过，0 跳过。[测试记录](logs/unit_tests.log)")
    w("- 在仓库根目录激活虚拟环境并将 PYTHONPATH 设为当前 src，运行 `python scripts/train/run_step2.py`，随后运行 `python scripts/plot/plot_step2.py` 和 `python scripts/measure/report_step2.py`。已完成任务按标记复用，未完成的训练目录保留，不自动改写。[执行日志](driver.log) · [历史文件校验](protected.json)")
    return "\n\n".join(res)+"\n"


if __name__=="__main__":
    text = build()
    with (OUT/"report.md").open("x",encoding="utf-8") as fp:
        fp.write(text)
