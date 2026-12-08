# How Local Is Local Enough?

《How Local Is Local Enough? Measuring the Spatial Scale of Photometric Correction in Adverse Weather Restoration》的 PyTorch 研究实现，对应 2026-12-08 正式投稿稿。输入一张退化图像后，B2 同次前向产生初步恢复图像 Y₀ 和完整校正图像 C。尺度实验逐图拟合 Y₀ → C，再与清晰参考 Y 比较。部署时，选择器只看退化图像和初步恢复图像，每幅图最多执行一个校正头。

项目代码采用 [MIT 许可证](LICENSE)。

## 快速运行

在本目录打开终端。环境需要 Python 3.10 或以上版本，以及互相兼容的 PyTorch 和 torchvision。CPU 可以跑示例，正式训练宜用 CUDA。macOS 或 Linux 可执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/smoke.py work/smoke
```

Windows PowerShell 可用 `py -3.11 -m venv .venv` 建环境，用 `.\.venv\Scripts\Activate.ps1` 激活，再运行最后两行。若已安装适配显卡的 PyTorch 和 torchvision，可在该环境直接安装本项目。

`smoke.py` 生成雨、雾、雪的合成配对样本，用小型网络和极短训练依次跑 B0、B2、四个独立头、选择器与连续门控。它会在指定的新目录内留下可加载的权重、恢复预览和实算指标。看运行结果可以从这三个文件入手。

| 输出 | 内容 |
| --- | --- |
| `work/smoke/restored.png` | 选择器实际执行所选分支后生成的预览 |
| `work/smoke/diagnostics/per_view.csv` | 每幅图各尺度的 PSNR、SSIM、色差、两种 MSE、迭代次数和恒等式残差 |
| `work/smoke/summary/quality_by_weather.csv` | 各天气及等天气权重的宏平均质量 |

只想验证拟合器时，可使用样例自带的解析端点，省去训练步骤。

```bash
python -m spatial_scale example work/fixture
python -m spatial_scale evaluate work/fixture/manifest.csv work/offline
python -m unittest discover -s tests -v
```

## 输入自己的数据

清单是 UTF-8 CSV。每行代表一幅退化视图与一幅配准的清晰参考，路径相对于 CSV 所在目录。真实图像和权重需自行放入数据目录。下面两行展示同一场景双视图的写法。

```csv
id,split,scene,weather,x,y
TR-001-A,test,TR-001,rain,degraded/TR-001-A.png,clean/TR-001-A.png
TR-001-B,test,TR-001,rain,degraded/TR-001-B.png,clean/TR-001-B.png
```

- 训练清单包含 `train`、`val`，主评测使用 `test`。训练与验证各须有 `rain`、`haze`、`snow` 三组。A/B 两图使用相同的场景键。读取时检查 ID 唯一性、场景跨划分、同一路径的图像跨划分和配对尺寸。异名同内容图像、序列独立性及几何配准需在制备数据时核查。
- X/Y 可为 8 位 RGB 图像，或以 0–1 表示 sRGB 的浮点 `.npy`，数组顺序为 H×W×3。提供原始端点时，在每行另加 `y0,c` 两列，指向**未经裁剪和量化**的同次前向浮点 `.npy`。也可用 `--checkpoint` 在评测时从 X 生成端点。
- 正文主队列为 9,600 个训练对、960 个验证对和 576 个测试对。测试输入为 512×512。程序按清单中实际出现的场景数计算分母。外部复合退化可在 `weather` 列填类别名，以相同接口评估。
- 独立受控雾清单每个场景放一张清晰底图，用同一路径填写 X/Y。深度扩展在 `depth` 列填写 H×W 的浮点 `.npy`，数值越大表示越远。此清单应与恢复模型训练场景互斥。

## 训练、恢复和测量

以 `data/core.csv` 和种子 101 为例。下面的循环为 Bash 语法，在其他终端逐次运行相同的 Python 命令即可。

```bash
for stage in B0 B2 G D4 D16 D32 selector gate; do
  python -m spatial_scale.training "$stage" data/core.csv runs/s101 --seed 101
done
python -m spatial_scale restore input.png restored.png runs/s101 --action routed
python -m spatial_scale restore input.png raw.npy runs/s101 --action B2
python -m spatial_scale evaluate data/core.csv runs/s101/scale --checkpoint runs/s101/B2.pt
python -m spatial_scale.studies policies data/core.csv runs/s101/routing --run runs/s101
python -m spatial_scale.report runs/s101/summary runs/s101/scale/per_view.csv
```

B0 和 B2 独立训练。默认编码器预训练 8,000 步，联合训练 60,000 步。每批 12 个 256×256 配对裁块，三类天气等额。正对来自同一退化图的两个独立裁块。B2 的 DSPC 在步长 16 的原生格上输出有界对数增益与偏置，双线性插值后再对增益取指数。四个部署头各用 60,000 步单独训练，骨干及其归一化状态冻结。选择器用训练视图的实际候选 PSNR 构造监督，验证集选择检查点和跳过阈值。运行目录中的各阶段 JSON 记录参数、种子及清单 SHA-256。不同种子请用不同目录。

单图运行可用 `--action B0|B2|skip|G|D4|D16|D32|routed|gate`。PNG 只用于观察，浮点 NPY 可继续做数值分析。若要计算 LPIPS，安装 `python -m pip install -e '.[perceptual]'` 并在评测命令中加 `--lpips`。AlexNet v0.1 首次运行需要可用的预训练权重，默认输出其余实算指标。

## 论文实验与入口

| 实验 | 实现和输出 |
| --- | --- |
| E0–E2 端点、数值对照与尺度 | `evaluate` 输出 skip、F、S2、S4、S8、S16、S32、C 和共享仿射。使用 B2 权重时额外计算空间平均系数端点。已知曲线、已知 4/16 格、均匀雾和秩亏测试见 `tests/test_protocol.py`。 |
| E3 颜色容量和留出像素 | `studies capacity` 在四个交错像素折依次拟合与回填。包含逐通道仿射、颜色矩阵、9/17/33 结点曲线、三线性 4³/8³ LUT、S4/S16 和半格原点偏移。默认沿用论文锁定的 LUT 平滑权重，可加 `--probes 32` 估计有效自由度。 |
| E4–E5 受控雾与位置 | `studies haze` 在线性光域合成，按秩重排同一直方图，记录实测 1/e 相关长度、两次实现和场景配对区间。固定能量比较原位、移位、无固定点块置换以及置换后重投影。加 `--depth` 运行深度秩混合扩展。 |
| E6 部署头 | `training G/D4/D16/D32` 和 `studies policies`。三种局部头参数量相同，分别产生对应分辨率的有界残差场。 |
| E7 跨教师和退化迁移 | `training Restormer/PromptIR/LocalLUT` 产生三种额外教师权重。前两者是文中所述类型的重建版本，局部 LUT 采用冻结 B2 初步输出和 4×4 空间、4³ 颜色格。每个教师需用自己的 Y₀ 和 C 重新运行 `evaluate`。外部教师也可直接提供浮点端点。 |
| E8–E9 选择器、风险与耗时 | `studies policies` 输出逐图五候选、清晰参考上限、选择短差、相对 D16 的严重下降、相对 F 的受损样本及场景区间。门控权重存在时加入连续 D32 对照。`studies profile` 单独计时，可切换尺寸和精度。 |
| E10 分位数与读图 | `evaluate` 输出每种天气的 nearest-rank P10/P50/P90 和最接近零的样本；`studies patch` 读取指定视图与起点，导出同一窗口内七个阶段的亮度与误差差值。 |

```bash
python -m spatial_scale.studies capacity data/core.csv runs/s101/capacity --run runs/s101
python -m spatial_scale.studies haze data/fog.csv runs/s101/haze --run runs/s101
python -m spatial_scale.studies patch data/core.csv runs/s101/window --run runs/s101 --id TH-077-B --left 192 --top 128
python -m spatial_scale.studies profile data/core.csv runs/s101/timing --run runs/s101 --device cuda --size 512 --precision fp32
python -m spatial_scale.training LocalLUT data/core.csv runs/s101
python -m spatial_scale evaluate data/core.csv runs/s101/lut-scale --checkpoint runs/s101/LocalLUT.pt
```

场景区间对各天气分别重采样 10,000 次，每次保留同场景全部视图。若已按 101、307、509、701、907 五个种子完成评测，可将五份文件一起传给 `spatial_scale.report`。命令检查各文件视图与方法是否一致，用逐种子 A−B 宏平均增益算双侧配对 t 区间。默认比较 S16 与 S4，部署结果可加 `--contrast selected D16`。

## 数值口径与重建边界

F 是每通道 17 结点单调分段线性曲线。重建实现将颜色结点均匀放在 [0,1]，区间外做端点线性外推。每个 Sₖ 在冻结 F 上加入关于 Y₀ 的增益场和偏置场，k 表示每轴单元数，每轴有 k+1 个结点。程序用像素面积权重消除系数场的均值，自零初值以 float64 解无正则约束最小二乘。Y 只参与评价和事后停止标签。停止规则按从粗到细的顺序返回距每图最高 Y-PSNR 至多 0.02 dB 的第一个候选。

Fit-MSE 与 Clean-MSE 使用未裁剪 RGB，CSV 直接保存原始均方值，换算成论文表中单位时乘 1,000。Y-PSNR 与有效窗 Y-SSIM 先裁剪至 [0,1]，使用论文的有限范围亮度公式。Lab 色差使用 D65 的 ΔE76。

投稿包提供逐图舍入分数、汇总和绘图材料，未附原始训练图像、逐图浮点预测或模型检查点。这里根据终稿、早期补充材料和 AirNet 模块说明重建了可训练代码。终稿未给出的层宽、32 通道特征取法、雾场边际分布和连续门控监督均在实现中固定。默认 B2 含 7,790,901 参数，其中 DSPC 为 3,302；G 为 31,987，三个局部头各为 32,185。论文报告冻结骨干 18.42 M、G 为 32,144、局部头为 32,272。实际精度和运行成本需在对应数据和设备上重新测量。骨干结构参考 [AirNet 官方实现](https://github.com/XLearning-SCU/2022-CVPR-AirNet)。

## 复核投稿包内的 576 条记录

```bash
python -X utf8 reference/check_endpoints.py
```

这里保留投稿包的原始明细和核算脚本。按四位小数的逐图分数重算，D16、选择器宏平均分别为 27.95696 和 27.98850 dB。脚本另列出 7 条雪图记录，其中可见候选的分数高于原有“最佳动作”标签的分数。新运行的 `studies policies` 根据实际五候选得分重新计算上限。两种结果可借助样本 ID 对照。

## 本地验证记录

2026-12-08 在 Apple Silicon、Python 3.13、PyTorch 2.15.0、torchvision 0.29.2 的 CPU 环境运行了 10 项回归测试。完整默认 B2 已做前向检查，缩小网络已跑通两阶段训练、四头训练、选择器和连续门控训练、检查点重载与单图恢复。三种额外教师分别完成了一步训练和恢复。另用一幅 512×512 合成图运行了全部尺度，五次嵌套细化均降低了对教师的 RGB 拟合误差。本地验证范围为 CPU 和合成数据，CUDA/FP16、可选 LPIPS 及原始队列的全预算实验仍需在相应环境实测。
