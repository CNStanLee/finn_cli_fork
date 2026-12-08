# 通道向 N:M 掩码：训练交接包

2026-12-03。给训练用，不依赖 FINN。所有步长是暂定的，见最后一节。

## 文件

| 文件 | 用途 |
|---|---|
| `lane_nm.py` | 掩码工具。只依赖 numpy；传入 torch 张量时全程用 torch，在权重所在的设备上算 |
| `layers_resnet18_cifar100.json` | ResNet-18（CIFAR-100）每层的配置 |
| `layers_resnet18_imagenet.json` | ResNet-18（ImageNet）每层的配置 |
| `layers_transformer_vision.json` | 视觉 transformer 每层的配置 |
| `layers_transformer_radioml.json` | RadioML transformer 每层的配置 |
| `check_onnx.py` | 导出 ONNX 之后，检查权重是否符合图样；只依赖 onnx 和 numpy |
| `make_layer_configs.py` | 生成上面四个配置并与 FINN+ 交叉验证（要 FINN+ 环境，你不需要跑） |

## 图样是什么

折叠的矩阵层把输入分成每 SIMD 个一组的“输入字”，输入 `c` 落在第 `c % SIMD` 条通道上。稀疏内核里每条通道有一个乘法器，一个周期处理一个非零权重。只有每条通道上的非零权重一样多，乘法器才不空转。

通道向 N:M 保证这一点：对每个输出、每条通道，把这条通道上的输入（`l, l+S, l+2S, …`，S 是步长）每 M 个分一组，每组留 N 个权重。

- 卷积权重 `(out, in, kh, kw)` 的输入顺序是 `c = (ky·kw + kx)·in + 通道`，通道变化最快。这是 FINN 把卷积变成矩阵时用的顺序，已经与 FINN 核对过。
- 全连接权重 `(out, in)` 的输入顺序就是 `in`。
- 步长 S 是这一层能用的最大 SIMD。按 S 做的掩码，对所有能整除 S 的 SIMD 都不空转。

## 怎么用

```python
import json
from lane_nm import lane_nm_mask, check_lane_nm

cfg = json.load(open("layers_resnet18_cifar100.json"))["layers"]
# 按图里的顺序取出所有卷积和全连接层，与 cfg 一一对应（形状会核对）
N, M = 1, 4
for layer, c in zip(conv_and_fc_layers, cfg):
    assert list(layer.weight.shape) == c["weight_shape"]
    if c["sparse"]:
        layer.nm_stride = c["stride"][f"M={M}"]

# 训练的每一步，在量化之前把掩码乘到浮点权重上
mask = lane_nm_mask(layer.weight, N, M, layer.nm_stride)   # torch.BoolTensor，同设备
w = layer.weight * mask                                     # 之后照常量化
```

- 掩码默认按绝对值选每组最大的 N 个；`score=` 可以换成别的评分。
- 512×512×3×3 的权重算一次掩码在 CPU 上约 8 ms。
- 掩码怎么随训练更新（一直重算、逐步收紧、SR-STE 的衰减项）由你的训练流程定，工具只管图样。
- 权重量化器要把 0 量化成 0（对称量化即可）。偏置、BN、激活不受影响。
- `"sparse": false` 的层保持稠密：8 bit 的首层和分类层。
- transformer 只剪线性层（Q、K、V、输出投影、前馈网络的两层），嵌入和输出量化器不动。配置里的权重形状是 `torch.nn.Linear` 的 `(out, in)`。

导出之后检查：

```
python check_onnx.py model.onnx layers_resnet18_cifar100.json 1:4
```

每层打印密度、组内最多的非零数和填充率；全部符合时返回 0。

## 训什么

每个模型按这个顺序：

| 优先级 | 配置 | 用途 |
|---|---|---|
| 1 | 稠密 | 基准（FINN+ 自带的模型可以直接当基准） |
| 2 | 1:4，全部可剪的层 | 主要对象，现有硬件就有收益 |
| 3 | 1:8，全部可剪的层 | 更稀疏的一档 |
| 4 | 同稀疏率、不加图样约束（75%） | 精度参照，只训练不做硬件 |
| 5 | 2:4 | 只有做了专用通路才有硬件收益，放最后 |
| 6 | 按层混合 | 等我给出每层的图样（多资源 DSE 的结果） |

如果一步到位掉点太多，告诉我各层的敏感度（逐层单独剪到 1:4 的精度），我用它来选按层混合。

## 请交回

- 导出的 QONNX 模型（与 FINN+ 自带模型同样的导出方式）和验证集精度。
- ResNet-18 的 ImageNet 版请说明主干的写法（7×7 首层、池化），配置里按标准结构写的。

## 暂定的部分

- **步长。** ResNet-18 和视觉 transformer 用 FINN 默认限制下的最大值（3 bit 是 12，1×1 卷积是 8，4 bit 是 8）。RadioML 的吞吐高得多，用了更大的步长（96 个输入的层 12，384 个输入的层 48）。步长只影响硬件效率，不影响功能；E4 的综合结果出来后如果要改，我会说明哪几层需要重训。
- **2:4 值不值得训**取决于专用通路做不做。
- 掩码与步长不匹配的模型仍然能构建，只是会退回稠密实现或效率较低的非结构化实现。
