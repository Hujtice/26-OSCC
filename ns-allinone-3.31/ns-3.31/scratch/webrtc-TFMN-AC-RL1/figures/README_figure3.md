# Figure 3 - Adaptive Aggressiveness Factor Controller

## Files

| File | 用途 |
|------|------|
| `oscc_framework_figure3_grouped.png` | **组级 μ 版**（Rt 组条带 + 增益整形，推荐论文使用） |
| `oscc_framework_figure3_grouped.svg` | 组级 μ 版矢量源文件 |
| `oscc_framework_figure3_revised.vsdx` | Microsoft Visio 可直接打开的文件 |
| `generate_figure3.py` | 从模板重新生成 SVG/PNG |
| `build_vsdx.py` | 将 PNG 打包为 VSDX |

## 重新生成

```bash
cd figures
python3 generate_figure3.py   # 生成 SVG + PNG
python3 build_vsdx.py         # 生成 VSDX
```

## 在 Visio 中编辑

### 方法 A：打开 VSDX
直接双击 `oscc_framework_figure3_revised.vsdx`（Visio 2013+）。

### 方法 B：导入 SVG（可编辑矢量）
1. Visio → 文件 → 打开 → 选择 `oscc_framework_figure3_revised.svg`
2. 右键图形 → **转换为形状**，即可逐块编辑文字与框线

## 符号对照（相对旧版图的修改）

- ℛ_{n,k}：Transmission Chances（原 R_t）
- L_w：GCC 滑动窗口丢包率（非带宽）
- L_b：短时突发丢包率
- μ_{n,k} = (μ_up + μ_down)/2
- R*_{n,k} = μ_{n,k} · B_i^{gcc}
