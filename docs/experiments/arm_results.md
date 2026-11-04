# AS-DUGNN WMMSE 升级：Arm 结果

> 历史实验记录，仅用于追溯消融图数据；其中旧路径、命令和数值不代表当前 v10 论文协议。旧计划可在 Git 历史或备份中查找。

对照基线（control）：best_val_wsr = 104.28（M50_K30，4000 步）；step-200 val_wsr = 81.44。

## 验收口径（Arm 1 起生效，Arm 2/3 沿用）

- step-200 val_wsr > 100
- best_val_wsr > 120
- 无 NaN；单步耗时 < 0.86 s

原口径中的「step-1 val_wsr ≥ 83」已作废：control 自身 step-1 仅 15.10，该判据不是按日志第 1 行标定的。

## 结果

| Arm | 命令 | step-200 val_wsr | best_val_wsr @ step | 总耗时 | 单步耗时 | 与 control(104.28) 差 | 判定 |
|---|---|---|---|---|---|---|---|
| Arm 1 | `.venv/Scripts/python scripts/train/train_dugnn_adaptive.py --K_list 30 --steps 4000 --lr_decay_steps 1100 2100 3200 --lr_decay_scales 0.4 0.15 0.05 --prune_mode heuristic --graph_refresh_every 4 --init_mode rzf_fast --untie_layers --zero_init_residual --deep_supervision --run_dir runs/upgrade/arm1/run_1` | 107.76 | 125.88 @ 4000 | 577 s（约 9.6 min） | 0.144 | +21.60 | 达标 |
| Arm 2 | `.venv/Scripts/python scripts/train/train_dugnn_adaptive.py --K_list 30 --steps 4000 --lr_decay_steps 1100 2100 3200 --lr_decay_scales 0.4 0.15 0.05 --prune_mode heuristic --graph_refresh_every 4 --init_mode rzf_fast --untie_layers --zero_init_residual --deep_supervision --phys_uw --phys_grad_feat --use_user_weights --run_dir runs/upgrade/arm2/run_1` | 119.45 | 142.52 @ 4000 | 494 s（约 8.2 min） | 0.117 | +38.24 | 达标 |
| Arm 3 | `.venv/Scripts/python scripts/train/train_dugnn_adaptive.py --K_list 30 --steps 4000 --lr_decay_steps 1100 2100 3200 --lr_decay_scales 0.4 0.15 0.05 --prune_mode heuristic --graph_refresh_every 4 --init_mode rzf_fast --untie_layers --zero_init_residual --deep_supervision --phys_uw --phys_grad_feat --use_user_weights --v_head_mode subproblem --run_dir runs/upgrade/arm3/run_1` | 179.66 | 185.72 @ 4000 | 1543 s（约 25.7 min） | 0.37 | +81.44 | 未落在 150–170（高于上限 15.72） |

### Arm 3 补充

- step-1 val_wsr = 108.03；step-200 val_wsr = 179.66；best_val_wsr = 185.72 @ step 4000。
- 相比 Arm 2：step-200 高 +60.21（119.45 → 179.66）；best 高 +43.20（142.52 → 185.72）。
- 末 20% 斜率约 +0.10 WSR / 1k step（step 3200→4000，185.64→185.72），基本已平。
- 单步耗时 0.355–0.376 s/step（约为 Arm 2 的 3 倍，仍低于 0.86 s 中止线，也低于 control 的 0.43）。
- 无 NaN，无 WinError 1455，未重跑。
- 轨迹：`runs/upgrade/arm3/run_1/M50_K30/train_log.csv`（权重 `best.pt`）。
- 判定：未落在 150–170（best 超过上限 15.72）。按任务要求未修改架构、未降低标准，停在原地。

#### 偏差说明

Arm 3 的 `V_GNN_Subproblem` 边特征中，u/w 槽位填的是 U_GNN/W_DNN 的学习输出，而不是闭式的 u_mmse/w_mmse（设计文档 §3.3 的假设）。因此实测值与文档预期不完全可比。

轨迹：`runs/upgrade/arm1/run_1/M50_K30/train_log.csv`（权重 `best.pt`）。

Arm 1 运行中未出现 NaN/Inf，未出现 WinError 1455，未重跑。训练主进程已退出。

### Arm 2 补充

- step-1 val_wsr = 65.95；step-200 val_wsr = 119.45；best_val_wsr = 142.52 @ step 4000。
- 相比 Arm 1：step-200 高 +11.69（107.76 → 119.45）；best 高 +16.64（125.88 → 142.52）。
- 末 20% 斜率约 +0.58 WSR / 1k step（step 3200→4000，142.06→142.52）。
- 单步耗时 0.116–0.119 s/step，无 NaN，无 WinError 1455，未重跑。
- 轨迹：`runs/upgrade/arm2/run_1/M50_K30/train_log.csv`（权重 `best.pt`）。
- 判定：达标（step-200 > 100，best > 135）。

## 待查

Arm 1 的 rzf_fast 初值在验证集上 val_wsr = 61.0074（零初始化模型 step-0 与之完全一致）。
历史测试记录中 RZF 在 K=30 测试集 WSR 为 84.1，两者相差约 23 分。
疑似原因（未验证）：beta 计算口径（gram 与 legacy 不同）或 val/test 口径差异。
不阻塞后续；等三臂跑完后做离线 step-0 对比。

---

## 离线完整测试集与诊断复核（2026-10-31）

### 1. 1000 样本主测试集（`100 maps × 10 fades, seed=42, hotspot ON`）与单核延迟（`batch=1, threads=1`）

| 模型 / 算法 | 1000样本测试集 WSR | 相对 `WMMSE@100` (215.99) 达成率 | 单样本单线程 CPU 耗时 (`batch=1`) |
| :--- | :---: | :---: | :---: |
| 原版 AS-DUGNN (`as_dugnn/run_30`, 15k步) | `111.84 ± 16.70` | `51.8%` | `14.12 ms` (p50 `13.98 ms`) |
| AS-DUGNN Arm 1 (`upgrade/arm1/run_1`, 4k步) | `125.94 ± 16.19` | `58.3%` | — |
| AS-DUGNN Arm 2 (`upgrade/arm2/run_1`, 4k步) | `142.38 ± 18.52` | `65.9%` | — |
| **AS-DUGNN Arm 3** (`upgrade/arm3/run_1`, 4k步) | **`184.74 ± 24.34`** | **`85.5%`** | **`20.23 ms`** (p50 `20.09 ms`) |
| `JT-WMMSE@1` | `128.26` | `59.4%` | `86.83 ms` |
| `JT-WMMSE@5` | `177.63` | `82.2%` | `338.34 ms` |
| `G-R-WMMSE@100` | `186.14` | `86.2%` | `6080.01 ms` |
| `JT-WMMSE@100` | `215.99` | `100.0%` | `6811.38 ms` |

### 2. R1/R2 100 样本五分位速率复核（`20 maps × 5 fades, seed=42, hotspot ON`）

| 算法 | $q=0$ (最强) | $q=1$ | $q=2$ | $q=3$ | $q=4$ (最弱) | 加权 WSR | 无权 SR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WMMSE@100` | `4.611` (1.000) | `5.670` (1.000) | `6.833` (1.000) | `7.173` (1.000) | `7.507` (1.000) | `209.83` | `190.76` |
| **AS-DUGNN Arm 3** | **`4.226` (0.917)** | **`4.971` (0.877)** | **`5.444` (0.797)** | **`5.768` (0.804)** | **`6.600` (0.879)** | **`178.85`** | **`162.05`** |
| `WMMSE@5` | `4.014` (0.871) | `5.071` (0.894) | `5.545` (0.811) | `5.573` (0.777) | `6.133` (0.817) | `172.79` | `158.02` |
| AS-DUGNN Arm 2 | `2.219` (0.481) | `3.781` (0.667) | `4.311` (0.631) | `4.481` (0.625) | `5.050` (0.673) | `138.23` | `119.06` |
| AS-DUGNN Arm 1 | `2.383` (0.517) | `3.437` (0.606) | `3.822` (0.559) | `4.031` (0.562) | `4.430` (0.590) | `122.21` | `108.62` |
| 原版 AS-DUGNN (`run_30`) | `1.492` (0.324) | `3.290` (0.580) | `3.810` (0.558) | `3.681` (0.513) | `3.722` (0.496) | `108.64` | `95.98` |


---

## 阶段二（Phase 2）执行结果（2026-10-31）

历史阶段二实验全部训练单进程串行执行，未触发 WinError 1455 / CUDA OOM；`runs/as_dugnn/run_30`、`runs/upgrade/arm{1,2,3}`、`compare/results/` 根目录 CSV 均未改动。

### 前置修复（需求 A）：`user_weights` 漏传 + 自动兜底

| 改动 | 位置 |
|---|---|
| `use_user_weights=True` 且外部未传权重时，按 `1/sqrt(per-user energy)`（逐样本均值归一为 1，同 `build_user_weights_from_scaled_H`）自动计算，不再退化为全 1 | `src/cf_mimo/models/dusgnn/AS_DUGNN.py` `forward()` |
| 补传 `user_weights`（由估计信道 `Hb_est` 计算） | `run_channel_generalization_test_new.py`、`imperfect_csi_random_new.py`、`imperfect_csi_targeted_new.py` |

验证：`scripts/measure/smoke_learned_prune.py` 13 项全 PASS（legacy ckpt 检查因 `runs/as_dugnn/run_1` 已删而 SKIP）；`scripts/measure/test_upgrade_heads.py` 6 项全 PASS（含 `build_as_dugnn(cf, {})` legacy 往返 missing=0/unexpected=0）。提交 `2643f25`（7 文件，Phase-1 升级 + 需求 A）。

> 需求 D 开跑前另发现：三个泛化脚本沿用手写的 legacy `build_as_dugnn`，加载 v2 升级 checkpoint 会 `strict=False` 静默丢弃 `u_nets/w_nets/v_nets/v_sub_nets` 并以随机初始化打分。已改为沿用 `cf_mimo.evaluation.build_as_dugnn`（按 checkpoint 自身 `args` 重建，legacy ckpt 仍逐位兼容），加载后 `missing=0 / unexpected=0`，跨 K 加载无形状失配。

### 需求 B：$K=30$ Arm 3 + Learned Pruning（4000 步）

命令见任务书 §2 需求 B（`--prune_mode learned --prune_C 16 --graph_refresh_every 1`），运行目录 `runs/upgrade/arm3_learned/run_1/M50_K30/`。

| 指标 | 值 |
| :--- | :---: |
| step-1 val_wsr | 107.89 |
| step-200 val_wsr | 179.36 |
| **best_val_wsr** | **185.56 @ step 4000** |
| 单步耗时 | 0.149 s/step（4 cycles 共约 622 s） |
| 对照：Arm 3 heuristic（`upgrade/arm3/run_1`） | 185.72 @ 4000 |

结论：learned 选边与 Arm 3 底座完全兼容，best 仅低 0.16（≈0.09%），**保持 >180 的高水准**；末段方差小（3800→4000：185.52→185.56）。

### 需求 C：全用户数主实验训练（6000 步/K）

命令见任务书 §2 需求 C，运行目录 `runs/as_dugnn_v2/run_1/`（单进程串行 K=10→50）。

| K | step-1 val | best_val_wsr @ step | 训练状态 |
| :---: | :---: | :---: | :---: |
| 10 | 36.67 | **116.06 @ 5800** | 收敛 |
| 20 | 80.97 | **165.21 @ 6000** | 收敛 |
| 30 | 107.97 | **186.09 @ 6000** | 收敛 |
| 40 | 121.60 | **196.98 @ 5800** | 收敛 |
| 50 | 128.60 | **203.53 @ 5600** | 收敛 |

### 需求 D：全套评估汇总（`compare/results/upgrade_v2/`）

#### D1 全 $K$ 主对比（100 maps × 10 fades = 1000 样本/K，seed=42，hotspot ON）

基线行沿用 `compare/results/comparison_metrics_all_K.csv`（先复制再原地更新 AS-DUGNN 行）；AS-DUGNN 来自 `runs/as_dugnn_v2/run_1`。

| K | **AS-DUGNN v2** | 原版 AS-DUGNN (`run_30`) | 增益 | MPGNN | GCN | RZF | MRT |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | **114.97** | 66.95 | **+48.03** | 63.50 | 60.07 | 57.88 | 40.04 |
| 20 | **162.46** | 94.70 | **+67.76** | 87.91 | 86.69 | 75.54 | 54.03 |
| 30 | **185.08** | 111.84 | **+73.24** | 103.37 | 100.12 | 84.14 | 61.61 |
| 40 | **196.59** | 120.55 | **+76.03** | 113.43 | 106.92 | 87.91 | 65.99 |
| 50 | **204.14** | 128.68 | **+75.46** | 120.68 | 117.71 | 90.47 | 68.50 |

> 口径提示：该 CSV 只含 TopK+{AS-DUGNN, GCN, MPGNN, MRT, RZF}，**不含 WMMSE / G-R-WMMSE 行**（与任务书 §2 需求 D 的假设不同）。K=30 的 `185.08` 与 Arm 3 4000 步离线评测 `184.74` 相互印证。

#### D2 跨用户数泛化（$K=50$ 训练的模型直接测 $K=10..50$，1000 样本/K）

| test K | AS-DUGNN (train@50) | 专训模型 (D1) | 损失 | MPGNN (train@50) |
| :---: | :---: | :---: | :---: | :---: |
| 10 | 105.00 | 114.97 | −9.97 | 56.50 |
| 20 | 158.99 | 162.46 | −3.47 | 84.23 |
| 30 | 184.43 | 185.08 | −0.65 | 101.98 |
| 40 | 196.63 | 196.59 | +0.04 | 113.08 |
| 50 | 204.14 | 204.14 | 0.00 | 120.68 |

> WMMSE 列因基线 CSV 无 WMMSE 列而为 NaN（脚本告警后置 NaN，"不要重跑慢速 CPU WMMSE 池"的红线仍然遵守）。

#### D3 非理想 CSI 鲁棒性（$K=30$，1000 样本/点）

**随机干扰 CSI 丢弃**（`imperfect_csi_random_sweep.csv`）：

| 丢弃比例 | AS-DUGNN v2 | MPGNN | GCN | RZF |
| :---: | :---: | :---: | :---: | :---: |
| 0.0 | **185.08** | 103.37 | 98.19 | 44.23 |
| 0.3 | **143.88** | 101.61 | 98.58 | 43.65 |
| 0.5 | **128.73** | 99.39 | 98.16 | 42.48 |
| 0.7 | **116.50** | 95.04 | 96.54 | 39.19 |
| 0.9 | **107.50** | 88.38 | 94.38 | 31.29 |
| 1.0 | **106.36** | 87.74 | 93.48 | 44.23 |

**最弱用户整信道靶向丢弃**（`imperfect_csi_targeted_sweep.csv`，计划外补跑）：

| 丢弃比例 | AS-DUGNN v2 | MPGNN | GCN | RZF |
| :---: | :---: | :---: | :---: | :---: |
| 0.0 | **185.08** | 103.37 | 98.19 | 44.23 |
| 0.3 | **182.75** | 103.36 | 98.19 | 44.23 |
| 0.5 | **175.05** | 103.31 | 98.32 | 44.21 |
| 0.7 | **156.30** | 102.60 | 98.10 | 43.87 |
| 0.9 | **110.49** | 89.21 | 90.88 | 37.57 |
| 1.0 | 0.43 | 1.51 | 1.72 | 0.00 |

结论：随机干扰 CSI 下 AS-DUGNN 退化平缓且全程大幅领先；整信道靶向丢弃在 ≤0.7 时几乎无损，0.9 起快速下降，1.0（目标用户完全没有信道）所有算法一起崩塌。

#### D4 信道分布泛化（$K=30$，基线 = 名义点 G-R-WMMSE@50，百分比）

| 扰动 | 扫描范围 | AS-DUGNN 相对基线 | MPGNN 相对基线 |
| :--- | :--- | :---: | :---: |
| Rayleigh 方差缩放 | 0.5 → 9.5 | 84.1% → 90.5% | 45.9% → 47.0% |
| Rician K 因子 | 0.5 → 9.5 | 88.2% → 85.9% | 45.9% → 41.9% |
| LoS 强度 | 0.0 → 4.0 | 87.4% → 85.1% | 46.4% → 39.2% |

（绝对 WSR，名义点 Rayleigh scale=1.0：G-R-WMMSE@50 = 218.25，AS-DUGNN = 190.71，MPGNN = 101.35。）

> 注意：根目录既有 `compare/results/general_*.csv`（2026-03 生成）与新结果**协议不同**（旧 G-R-WMMSE 名义点约 151.6，且旧 AS-DUGNN 相对基线 107%），不可直接并排比较；新结果统一为本次 `upgrade_v2` 协议（$K=30$、10 个名义样本、G-R-WMMSE@50、thread=1）。

### 阶段二产物清单

- `runs/upgrade/arm3_learned/run_1/` — 需求 B checkpoint（best.pt）
- `runs/as_dugnn_v2/run_1/M50_K{10,20,30,40,50}/` — 需求 C 五个 checkpoint
- `compare/results/upgrade_v2/` — `comparison_metrics_all_K.csv`、`detailed_wsr_per_sample_allK.csv`、`diff_user_compare_crossK.csv`、`imperfect_csi_{random,targeted}_sweep.csv`（+详情目录）、`general_{rayleigh,rician,los}_new{,_raw}.csv`
