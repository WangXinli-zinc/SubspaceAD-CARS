# SubspaceAD 复现与改进 · 工作日志

> 作业目标：以 CVPR 2026 SubspaceAD 为基础复现原论文，分析固定 PCA 参数（`pca_ev` 累计解释方差阈值）的局限，提出"类别自适应 PCA 秩选择"改进，并用对比/消融实验验证。
> 硬件约束：Windows + RTX 4050 Laptop（6GB 显存），全部实验免训练（training-free 推理）。
> 本日志由 AI 协助整理，数据均来自实际运行结果，无任何虚构。

---

## 2026-12-05

### 1. 环境搭建

- 使用 **uv** 管理 Python 3.11.15 虚拟环境（`.venv`）。
- **踩坑记录**：`uv run` 会按 `pyproject.toml` 自动同步依赖，未指定源时把 CUDA 版 torch 替换成 PyPI CPU 版，导致 `Torch not compiled with CUDA enabled`。
- **修复**：`pyproject.toml` 增加 `requires-python = ">=3.11"`、`[tool.uv.sources]` 与 `[[tool.uv.index]]`（pytorch-cu126, `explicit = true`），并执行 `uv sync --reinstall-package torch --reinstall-package torchvision`。
- 最终验证：`torch 2.14.1+cu126`，CUDA 可用，识别 RTX 4050 Laptop GPU。

### 2. 数据集准备

- **MVTec-AD**：本地 `mvtec-ad/` 为 FiftyOne(Voxel51) 导出格式（`data/data_0..53` 分片图 + `fields/defect_mask/` 掩码 + `samples.json`），非标准结构，不能直接用。
  - 核验 `samples.json`：5354 张图（3629 train + 1725 test）、1258 个掩码，与官方数量一致，元数据含 category/defect/split/mask 字段 → 可完整重建标准结构。
  - **踩坑记录**：`samples.json` 是单行大 JSON 对象（顶层含 `samples` 数组），不是 JSON-lines；初版转换脚本按逐行解析报 `KeyError: 'category'`，已修复为整体 `json.load`。
  - 新增 [tools/prepare_mvtec.py](tools/prepare_mvtec.py)：按 samples.json 重建 `datasets/mvtec_ad/<category>/{train/good, test/<defect>, ground_truth/<defect>}`。转换结果 **5354 图 + 1258 掩码，全部对上**。
- **VisA**：`VisA_20220922.tar` 已解压至 `datasets/VisA_20220922`（原始结构，含 `split_csv/1cls.csv`）。
  - 运行 `uv run tools/prepare_visa.py --data-folder datasets/VisA_20220922 --save-folder datasets/VisA_pytorch`，生成 `datasets/VisA_pytorch/1cls/<category>/...`。
  - 注意代码中 `--dataset_path` 应指向 `datasets/VisA_pytorch/1cls`（而非 README 字面的 `datasets/VisA_pytorch`）。

### 3. 冒烟测试（bottle, MVTec）

- **踩坑记录 1**：`--layers` 默认 `-12,...,-18` 为 giant(40层)/large(24层) 设计；base 模型仅 12 层（hidden_states 长 13），负索引越界报 `IndexError: tuple index out of range`。改为显式 `--layers=-1,-2,-3,-4,-5,-6,-7`（取最后 7 层）。
- **踩坑记录 2**：argparse 把 `-1,-2,...` 误判为选项名，报 `expected one argument`；需用**等号**传值 `--layers=-1,...`。
- **踩坑记录 3**：`np.trapz` 在 NumPy 2.0 被移除（改名 `np.trapezoid`），AU-PRO 计算处报 `AttributeError`；已在 [main.py](main.py) `compute_aupro` 中做双版本兼容。
- 冒烟结果（bottle, seed42）：I-AUROC 1.0000，P-AUROC 0.9848，AU-PRO 0.9517；单图推理 ~89ms（约 11 FPS）；日志输出关键信息 `PCA: selected k=432 components to explain 99.00% of variance`。

### 4. Stage 2 Baseline（ev=0.99 固定阈值，原方法复现）

配置：DINOv2-with-registers-**base** / image_res **448** / 1-shot / aug_count 30 / score=reconstruction / img_agg=mtop1p / 最后 7 层 mean 聚合 / seed {42, 0, 1}。结果存于 `results_full_shot/` 各目录 `benchmark_results.csv`。

**MVTec-AD（15 类，3 seeds mean±std，I-AUROC）**：

| 类别 | I-AUROC | 类别 | I-AUROC |
|---|---|---|---|
| bottle | 0.9995±0.0009 | screw | 0.8732±0.0320 |
| cable | 0.9227±0.0114 | tile | 0.9994±0.0010 |
| capsule | **0.8178±0.1215** | toothbrush | 0.9713±0.0080 |
| carpet | 1.0000±0.0000 | transistor | 0.8680±0.0366 |
| grid | 0.9997±0.0005 | wood | 0.9976±0.0022 |
| hazelnut | **0.9462±0.0657** | zipper | 0.9865±0.0058 |
| leather | 1.0000±0.0000 | metal_nut | 0.9984±0.0013 |
| pill | 0.9681±0.0095 | **平均** | **0.9566±0.0125** |

- 数据集级平均：P-AUROC **0.9675**，AU-PRO **0.9266**，I-AUPR 0.9715。
- **VisA（12 类）**：平均 I-AUROC **0.8815±0.0081**，P-AUROC **0.9778**，AU-PRO **0.9176**；弱类别 macaroni2 0.736 / pcb3 0.772 / pcb2 0.794。

**关键观察（改进动机的实证）**：
1. 固定 ev=0.99 在不同类别选出的 **k 差异巨大**（seed42 实测）：MVTec 从 transistor 354 到 cable 547（1.55 倍）；VisA 463~511。证明固定阈值隐式假设"所有类别共享同一子空间维度"，与实际不符。
2. 图像级指标方差远大于像素级（capsule 跨 seed 0.657~0.952；所有类别 P-AUROC 均 0.95+）——瓶颈在 1-shot 采样随机性与图像级聚合，而非特征/定位。
3. 与论文差距（论文 giant/672 ≈ 97%+）：来自 backbone（768 vs 1536 维）与分辨率降配，本机算力所限，报告需注明。

### 5. Stage 3 改进实现

在 [src/subspacead/core/pca.py](src/subspacead/core/pca.py) `_select_k_components` 与 [src/subspacead/config.py](src/subspacead/config.py) 中新增 `--pca_k_method {ev, pr, mp, pseudo}`（默认 `ev` 保持原行为，保证可复现）：

- **pr**（Participation Ratio）：`(Σλᵢ)²/Σλᵢ²`，谱的有效维度估计，零超参。
- **mp**（Marchenko-Pastur）：用谱尾部 10% 估计噪声方差，按 MP 边界 `σ²(1+√(p/n))²` 截断。
- **pseudo**（伪异常驱动，主方法）：新增 [src/subspacead/core/kselect.py](src/subspacead/core/kselect.py)。流程——正常特征只提取一次进内存；对每张 k-shot 图生成 `--pseudo_count`(默认 8) 张 CutPaste 伪异常（先施加与训练一致的增强再粘贴）；对留入子集做一次完整 PCA 特征分解；对 `--pseudo_ev_grid`(默认 0.90/0.95/0.97/0.99/0.995/0.999) 各切片 PCA 参数；用"留出正常图 vs 伪异常图"的**图像级**可分性（proxy AUROC ≥ τ 约束下取 d-prime 峰值）选每类别 ev。全程不接触真实异常标签，符合 training-free 框架。判据的完整迭代过程见第 7 节。
- 相关参数：`--pseudo_auroc_tau`(默认 0.95，可分性硬门槛)、`--pseudo_patch_scale`(默认 "0.03,0.10"，CutPaste patch 尺寸占图像宽高比例，越小伪异常越细微)。
- 结果目录命名带 `_kmethod-{pr|mp|pseudo}` 后缀，与 baseline 不冲突。
- **踩坑记录（结果覆盖）**：run_name 原本不含 `--categories`，单类别冒烟与全量跑写入同一目录，CSV 整体覆写（pseudo seed42 目录曾只剩 capsule 一行；pr/mp 阶段也发生过全量覆盖冒烟）。已修复：显式传 `--categories` 时目录名追加 `_cat-<类别>`，全量跑目录名保持不变。**教训：重跑同一实验=替换语义；冒烟与全量、不同配置间必须保证目录名可区分。**

### 6. pr / mp 消融结果

**数据核对说明**：单类别冒烟与全量跑参数相同、写入同一结果目录，CSV 被全量覆盖；且全局随机状态导致两者 k-shot 采样不同（PR 在 capsule 选出 k=16 vs 21），指标差异真实存在。**一律以全量跑为准**；单类别冒烟数值不可外推。

实际选出的 k（全量，seed42，run.log 核实）：
- **pr**：全类别 k=11~22（participation ratio 10.1~21.3）——严重欠选。
- **mp**：全类别 k=641~708（MP bound 0.004~0.018）——接近全保留，且几乎不随类别变化。

**三方法对比（MVTec，3 seeds 平均 I-AUROC）**：

| 方法 | k 范围 | I-AUROC | P-AUROC | AU-PRO | VisA I-AUROC (seed42) |
|---|---|---|---|---|---|
| ev=0.99（基线） | 354~547 | **0.9566** | 0.9675 | 0.9266 | 0.8815 |
| pr | 11~22 | 0.9007（↓5.6pt） | 0.9450 | 0.8907 | 0.7566（↓12.5pt） |
| mp | 641~708 | 0.9546（持平） | 0.9668 | 0.9272 | **0.8976（↑1.6pt）** |

**结论（诚实呈现）**：
- **pr 明确失败**：DINOv2 谱头部高度主导，PR 只识别十几维"有效维度"，不足以重建正常外观，全线崩溃（screw 最低 0.58）。作为"朴素谱判据不适用"的反例素材。
- **mp 意外有竞争力**：MVTec 与基线打平（差 0.2pt），VisA 反超 1.6pt（macaroni2 0.559→0.757、pcb2 0.618→0.803）。说明固定 ev=0.99 并非最优、保留更多成分对 VisA 细粒度纹理有益——**自适应存在真实提升空间**。但 mp 的 k 几乎不随类别变化，谈不上"类别自适应"。
- **pseudo 的目标**：至少打平 mp，并在"逐类别选出不同 ev/k"的可解释性上胜出。

### 7. pseudo 判据迭代（capsule 冒烟，5 轮修复链）

> capsule 冒烟命令：`--categories capsule`，k-shot 抽到 `078-3.png`（seed42）。各轮同 k-shot 可比；ev 基线冒烟参考 I-AUROC 0.6857。

**V1 token 级判据 → 退化**：对每个候选 ev 算 token 级"正常 vs 伪异常" proxy AUROC，结果随 k 单调递增，峰值撞网格边界 ev=0.999（k=697），capsule I-AUROC 0.6897。根因：token 级分离度与最终图像级 mtop1p 评估目标不一致，k 越大伪异常 token 相对越突出。

**V2 图像级判据 → 样本内饱和**：改用 `aggregate_image_score`(mtop1p) 聚合后再算图像级 AUROC，6 档 ev 全部 1.0000，平手取第一档 ev=0.90（k=79），capsule 暴跌至 0.6199。根因：**正常代理样本就是拟合 PCA 的同一批数据（样本内）**——k 越大 PCA 越"背得下"训练数据，正常 token 残差趋近 0，任何 k 都完美分离。

**V3 Leave-Images-Out（LIO）→ 任务太易饱和**：用 80% 正常图（held-in，25 张）拟合 PCA，留出 20%（held-out，6 张，样本外）+ 伪异常图算图像级 AUROC。6 档仍然全部 1.0000。根因：这次不是判据失灵，而是**代理任务太容易**——CutPaste patch 尺寸为图像 10%~25%（448px 下 44~112px），粘贴边界的高频残差在任何 k（含 k=79）下都远超旋转增强的正常波动，全 k 范围平凡可分，AUROC 对 k 完全不敏感。

**V4 约束模式 + 细微伪异常 → AUROC 量化噪声**：两处修复——①选秩逻辑从 argmax 改为约束优化："proxy AUROC ≥ τ 的候选中取最大 k"（判据饱和时优雅退化到大 k 而非灾难性小 k；`--pseudo_auroc_tau` 默认 0.95）；②伪异常改为先增强再 CutPaste 且 patch 缩小到 3%~10%（`--pseudo_patch_scale`）。曲线开始出现 0.9792（=47/48，恰好 1 对交换），但 6 档只在 0.9792/1.0000 两值间跳动——评估集仅 6×8=48 对，**AUROC 作为秩统计量分辨率只有"1 对交换"**，噪声淹没信号；约束模式仍选 k=694（ev=0.999），capsule 0.6677（机制生效：避免了 0.6199 灾难，但类别自适应尚未实现）。

**V5 连续判据 d-prime → 判据正常工作（当前版本）**：d-prime = (伪异常均分 − 留出正常均分) / 留出正常标准差，连续值、无量化饱和；选秩规则 = AUROC ≥ τ 的可行集中取 **d-prime 最大**（AUROC 管秩序、d-prime 管幅度）。capsule 实测曲线：

| ev | k | proxy AUROC | d-prime |
|------|-----|--------|---------|
| 0.900 | 79 | 0.9792 | 7.78 |
| 0.950 | 167 | 0.9792 | 11.00 |
| 0.970 | 253 | 1.0000 | 11.71 |
| 0.990 | 450 | 0.9792 | 12.59 |
| 0.995 | 553 | 0.9792 | **12.64（峰值）** |
| 0.999 | 694 | 1.0000 | 11.70 ↓ |

三点结论：①曲线形状符合理论预期——小 k 欠拟合（7.78）→ 爬升 → 峰值 → 大 k 伪异常被子空间吸收（11.70），**过拟合惩罚首次真实显现**；②选秩落在网格**内部**（ev=0.995, k=553），不再撞边界；③峰值平台（0.99~0.995）恰在 baseline 固定 ev=0.99 附近——判据独立地"重新发现"了论文隐式选择的维度区间。capsule 最终 I-AUROC 0.6454（同 k-shot 下与基线冒烟 0.6857 差异在 k-shot 采样噪声内；判据对单类别不一定最优，价值在全量按类别调整）。

### 8. pseudo 全量消融结果（当前终版判据：LIO + AUROC 约束 + d-prime）

配置与 baseline 完全一致，仅 `--pca_k_method pseudo`。结果存于 `results_full_shot/*kmethod-pseudo*/`。

**数据集级对比（I-AUROC，mean±std）**：

| 方法 | MVTec I-AUROC | P-AUROC | AU-PRO | VisA I-AUROC | VisA P-AUROC | VisA AU-PRO | k 范围 |
|---|---|---|---|---|---|---|---|
| ev=0.99（基线） | **0.9566±0.0125** | 0.9675 | 0.9266 | 0.8815±0.0081 | 0.9778 | 0.9176 | 354~547 |
| pr | 0.9007（↓5.6pt） | 0.9450 | 0.8907 | 0.7566*（↓12.5pt） | — | — | 11~22 |
| mp | 0.9546（持平） | 0.9668 | 0.9272 | 0.8976*（↑1.6pt） | — | — | 641~708（几乎不变） |
| **pseudo** | 0.9541±0.0172（持平） | 0.9674 | 0.9274 | **0.8842±0.0060**（↑0.27pt） | 0.9772 | 0.9141 | **1~720（逐类别变化）** |

*注：pr/mp 的 VisA 仅有 seed42 单种子结果，与 3-seed 均值不完全可比。

**MVTec seed42 每类别选出的 ev/k 与 I-AUROC（类别自适应的直接证据，来自 run.log `[pseudo-select]` 行）**：

| 类别 | 选出 ev | k | pseudo I-AUROC | ev 基线 I-AUROC |
|---|---|---|---|---|
| bottle | 0.999 | 687 | 1.0000 | 0.9995 |
| cable | 0.999 | 720 | 0.9327 | 0.9227 |
| capsule | 0.995 | 562 | **0.9573** | 0.8178±0.1215 |
| carpet | 0.999 | 694 | 1.0000 | 1.0000 |
| grid | 0.999 | 696 | 0.9992 | 0.9997 |
| hazelnut | **0.900** | 74 | 0.9943 | 0.9462±0.0657 |
| leather | 0.999 | 694 | 1.0000 | 1.0000 |
| metal_nut | 0.995 | 592 | 0.9995 | 0.9984 |
| pill | 0.990 | 481 | 0.9558 | 0.9681 |
| screw | 0.990 | 431 | 0.8977 | 0.8732 |
| tile | 0.999 | 708 | 0.9935 | 0.9994 |
| toothbrush | 0.970 | 334 | 0.9694 | 0.9713 |
| transistor | **0.900** | **1** | **0.9142** | 0.8680±0.0366 |
| wood | 0.990 | 486 | 1.0000 | 0.9976 |
| zipper | 0.999 | 701 | 0.9953 | 0.9865 |

VisA seed42 选出 ev 分布：0.970×1 / 0.990×3 / 0.995×1 / 0.999×7，k 范围 270~710。

**结论（诚实呈现）**：
1. **性能定位**：pseudo 在 MVTec 与 ev/mp 三者打平（差异 0.2~0.3pt，在 3-seed 噪声内）；VisA 上 +0.27pt 超 ev、但 seed42 单种子低于 mp（0.8908 vs 0.8976）。**精度上未超过 mp**——mp 以零超参达到同等水平且更简单。
2. **类别自适应是真的**：选出 k 从 transistor 的 1 到 cable 的 720，ev 从 0.90 到 0.999，是四方法中唯一真正逐类别变化的。判据还独立复现了合理选择：capsule（ev 的最不稳类别）seed42 选 0.995 得 0.9573；transistor 极低维 k=1 反而 0.9142（超 ev 基线 +4.6pt）。
3. **失败案例也如实记录**：hazelnut seed1 选出小 k 后 I-AUROC 崩至 0.6918（ev 基线 0.9462±0.0657），3-seed 均值 0.8948 被 seed1 拖低——**判据选秩在小样本 k-shot 下自身有方差**，选错时缺乏恢复机制；capsule 跨 seed（0.9573/0.6673/0.8412，均值 0.8219±0.1460）与 ev 基线（0.8178±0.1215）同样不稳，pseudo 没有解决 1-shot 方差问题。
4. **网格饱和是普遍现象**：MVTec 7/15、VisA 7/12 类别撞网格边界（多为 0.999 上界）——大量类别“想保留更多”，提示 `--pseudo_ev_grid` 上界应扩展（如加 0.9995），这是方法层面的可改进点，报告需注明。
5. **总体定位**：pseudo 的价值不在精度超越，而在**可解释性 + 每类别透明选秩 + 无需全局调参**；与“朴素谱判据失败（pr）/ 谱方法有效但无自适应（mp）”共同构成完整消融叙事。

### 9. 进行中 / 待办

- [x] pseudo 方法单类别冒烟测试（capsule）——5 轮迭代后判据正常工作，见第 7 节。
- [x] pseudo 全量：{pseudo} × {mvtec_ad, visa} × {seed 42,0,1}——见第 8 节。
- [x] 四方法（ev/pr/mp/pseudo）最终对比表——见第 8 节。
- [x] 汇总“每类别选出的 ev/k”表——见第 8 节（MVTec seed42 全表 + VisA ev 分布）。
- [ ] Stage 4/5：撰写报告（baseline 与论文差距归因、消融叙事：失败反例 pr + 成功对照 mp + 主方法 pseudo + pseudo 的边界条件与失败案例）。

### 约定与备忘

- 所有实验必须统一 backbone/分辨率/层数配置，消融才成立。
- 多 seed 是必须的（k-shot 采样随机性），3 seeds 为下限，报告 mean±std。
- MVTec 无 validation split，代码用测试集阈值兜底，I-F1/P-F1 为 N/A，读结果时注意。
- 结果一律如实记录，包括不显著或失败的实验。
