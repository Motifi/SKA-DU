# SKA-DU: Structured KKT-Anchored Deep-Unfolding Graph Neural Network

用于用户中心无小区大规模 MIMO 下行波束成形的研究代码。论文中的 SKA-DU 将 WMMSE 展开为固定深度网络：在固定的 AP–用户服务关联下，通过稀疏干扰上下文图传递消息，并结合逐 AP 子问题求解、服务掩码与功率投影，优化加权和速率（WSR）。关联由外部 Top-K 规则确定，模型不负责选择服务关联。

论文方法称为 **SKA-DU**。**AS-DUGNN** 是历史名称，仍可出现在旧实验记录、部分 CSV 输入标签和检查点目录中；它不意味着任意历史检查点或默认训练都使用论文配置。本项目以所提供的 v10 论文为目标；本地 `papers/` 含历史草稿，默认不纳入 Git，不能将旧稿视作 v10。论文发布信息和公开权限确认后再添加正式链接。

## 环境与安装

需要 Python 3.12 或更高版本。以下命令从仓库根目录执行；示例使用 Windows PowerShell。其他平台用相应方式创建、激活虚拟环境即可。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools
~~~

1. 根据操作系统、Python 版本及 CPU/CUDA 环境，先按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)安装 **torch >= 2.9**。确认所选版本有对应 wheel；CUDA 构建还需兼容的 NVIDIA 驱动。不需要 GPU 时可选择 CPU 构建。
2. 安装其他依赖，再以不自动更换 torch 的方式安装本项目：

~~~powershell
python -m pip install numpy==2.3.3 pandas==2.3.3 matplotlib==3.10.7 networkx==3.5 tqdm==4.67.1
python -m pip install -e . --no-deps
python -c "import torch, cf_mimo; print('torch:', torch.__version__, 'CUDA available:', torch.cuda.is_available()); print('cf_mimo:', cf_mimo.__file__)"
~~~

确认上面打印的 `cf_mimo` 路径指向**本仓库**的 `src/cf_mimo`。复用其他项目的虚拟环境时，旧的 editable 安装或 `PYTHONPATH` 可能指向另一份代码：从当前仓库根目录重新执行 `python -m pip install -e . --no-deps`，并清除或更新冲突的 `PYTHONPATH`，然后重新检查路径。

[requirements.txt](requirements.txt) 将 torch 固定为 `torch==2.9.1+cu130`；该 CUDA wheel 不一定在默认 PyPI 或当前平台上可用。**不要直接用默认索引执行 `pip install -r requirements.txt`**，也不要在已安装 CUDA torch 后不加 `--no-deps`重装项目，以免依赖解析更换现有 torch。若确需文件中的 CUDA 13.0 版本，请按照该文件注释使用 PyTorch 专用索引，并先确认平台与版本兼容。

## 验证安装

~~~powershell
python -m unittest discover -s tests -v
python scripts/measure/smoke_learned_prune.py
~~~

第一条运行 `tests/` 下的单元测试，包括公开模型 API 和检查点恢复；第二条检查图构建、剪枝和模型前向等。依赖被忽略检查点的测试可能跳过；烟雾检查中的历史检查点兼容项也可能因本地检查点缺失或配置不同而跳过。这些检查不能当作论文复现验证。

## 模型 API

`cf_mimo.models.ska_du.model` 中的 `SparseUnfoldingBeamformer` 是可配置的通用实验类，`SKA_DU` 是检查论文严格结构配置的子类；二者也可从 `cf_mimo.models` 导入。构造模型只设置架构，不加载训练权重；前向需要噪声归一化的复数信道和外部关联矩阵。

`ServingOnlyUnfolding`（`cf_mimo.models.ska_du.serving_only`）和 `DenseGraphUnfolding`（`cf_mimo.models.ska_du.dense_graph`）是独立的历史架构，不能称为与 SKA-DU 同结构、仅改变拓扑的纯消融。旧模型 Python 导入路径和整模型 pickle 没有兼容 shim；保存参数的 dict/state_dict 不依赖旧类的 Python 导入路径，但仍需正确重建配置并核对权重键。

## 训练

论文配置的训练入口为 `python scripts/train/train_ska_du.py --help`；其默认参数与主检查点保存的配置一致，输出到 `runs/ska_du/` 下新建的 run，不支持续训。默认论文模型配置构建 `SKA_DU`；显式更改模型配置时会使用通用类，并在日志中标为实验变体。修改参数或 K 的顺序可能改变实验及随机数流；默认设置也不保证逐位复现。

下面是通用实验入口的小规模流程检查，使用该 CLI 默认模型，不是论文训练配置。请先确认 `runs/readme_example/run_1`不存在；显式指定已有 `run_1`可能覆盖其中的检查点和日志。

~~~powershell
python scripts/train/train_sparse_unfolding.py --run_dir runs/readme_example/run_1 --K_list 10 --steps 1 --train_maps_per_buffer 2 --train_fades_per_map 1 --val_maps 1 --val_fades_per_map 1 --batch_size 2 --num_workers 1 --val_every 1 --save_every 1
~~~

训练会生成 `runs/readme_example/run_1/M50_K10/`下的 `best.pt`、`latest.pt`、验证数据和日志。使用一个不以 `run_<数字>`结尾的 `--run_dir`时，脚本会自动选择新的 `run_i`。独立历史架构分别使用 `python scripts/train/train_serving_only.py --help` 和 `python scripts/train/train_dense_graph.py --help`；训练 DeepFP-CF 可使用 `python scripts/train/train_deepfp_cf.py --help`。

**复现边界：** 通用实验入口默认值包括 MRT 初始化、`prune_mode=learned`、逐层刷新图、共享层权重和 MLP 波束头，默认训练 15000 步。论文描述的是四层非共享、RZF 初始化、静态物理规则图及结构化子问题头，训练 6000 步，批量大小 64，使用深度监督；学习率在第 2000、3800、5000 步分别按 0.4、0.15、0.05 的倍率调整。请对照论文、对应检查点保存的参数及 `python scripts/train/train_sparse_unfolding.py --help` 显式设置配置，不要把上面的示例或默认命令视为论文结果复现。评估时会根据检查点中的参数重建模型；需使用与实验相符的权重、场景和测试协议。

当前代码还有数值细节与论文源码不同：快速 RZF 的正则化下限代码为 `1e-8`，论文为 `1e-6`；用户权重分母代码为 `sqrt(energy) + 1e-6`，论文写为 `sqrt(energy + ε)`。本说明未修改代码，这些差异对结果的影响尚未验证。

## 评估与绘图

论文结构检查点可使用以下入口；`--save_dir` 必须选择尚未使用的新目录：

~~~powershell
python scripts/evaluate/compare_wsr.py --K_list 30 --algorithms topk_ska_du --root_ska_du runs/as_dugnn_v2 --run_ska_du 1 --use_hotspot --num_maps 1 --test_size 1 --save_dir compare/results/ska_du_smoke
~~~

这只是单样本流程检查，不是完整论文实验。`topk_ska_du` 严格校验检查点结构并拒绝覆盖已有汇总或明细文件；失败时可能留下新建的空文件。通用实验模型使用 `topk_sparse_unfolding`，不是所有通用模型都是论文 SKA-DU。旧 CLI 选项和历史 CSV 输入别名仅用于兼容。

运行评估前，请检查 `scripts/evaluate/` 中的实现和 `--help`，核对算法名称、检查点路径、场景和输出路径；不要把历史命令直接当作当前接口。真实论文检查点保留在 `runs/as_dugnn_v2/run_1/M50_K{K}/`，未迁移到新训练目录 `runs/ska_du/`；DeepFP-CF 历史检查点位于 `runs/deepfp_cf/run_1/M50_K{K}/`。部分历史 CSV 标签仍由绘图别名表识别，例如 `AS-DUGNN`、`DUSGNN`、`DenseDUGNN`；这些名字不自动证明论文结构或结果来源。

**注意输出和场景：** 评估可能更新汇总 CSV 并覆盖逐样本明细；先备份已有结果，或使用独立的新输出目录。不同评估脚本的 hotspot 和其他场景默认值可能不同，请逐一核对。

`runs/`、`compare/results/`和 `plots/results/`为 Git 忽略的输出目录，新检出通常不含训练权重或结果 CSV。本地 `plots/paper_final/` 是旧稿产物，其中部分数值与 v10 不一致，默认也不提交；请勿将其直接当作 v10 结果。必须自行训练或取得可信的对应检查点，并生成或准备绘图需要的结果；不要只凭缺失文件时的输出判断实验已完成。仅加载可信检查点：加载器使用 PyTorch 反序列化，恶意检查点可能执行代码。

绘图入口例如 `python scripts/plot/plot_compare_wsr.py`；它读取 `compare/results/baseline_v3/`、`compare/results/deepfp_cf_allK/`等脚本中指定的 CSV，并写入 `plots/results/baseline_v3/`。上面的烟雾目录不会自动成为其输入；运行前请检查脚本的输入路径及已有输出，其他绘图脚本也可能有各自的输入要求。

## 发布前须确认

仓库尚未声明开源许可证或正式引用信息；公开前请由作者确定许可证，并补充论文发表链接和引用格式。旧检查点及实验结果默认不随 Git 仓库分发，若需要第三方复现，应另行提供经核验且有权分发的文件及获取方式。

## 代码布局

- `src/cf_mimo/physics/`：网络拓扑、信道、速率、图和功率约束。
- `src/cf_mimo/models/`、`src/cf_mimo/solvers/`、`src/cf_mimo/baselines/`：模型与比较算法。
- `src/cf_mimo/training/`、`src/cf_mimo/evaluation/`：共享训练与评估逻辑。
- `scripts/train/`、`scripts/evaluate/`、`scripts/plot/`、`scripts/measure/`：训练、评估、绘图和检查入口。
- `tests/`：模型与检查点相关的单元测试。
