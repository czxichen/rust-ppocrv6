# rust_ppocrv6 (PP-OCRv6 Pure Rust Inference Engine)

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Language](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](https://www.rust-lang.org/)
[![No C++ Dependency](https://img.shields.io/badge/C%2FC%2B%2B%20Deps-0%20(Pure%20Rust)-brightgreen.svg)]()

纯 Rust 实现的 **PP-OCRv6** 端到端推理引擎与 OCR 识别库（无需 Python、无需 ONNX Runtime C++ 动态库、无需 LibTorch）。

完整包含 **DBNet 文本检测 + 四点透视变换抠图 + 方向分类校正 (CLS) + SVTR/Mixer 文本识别 + CTC 贪婪解码**，默认使用 **SafeTensors** 单文件格式（如需直接加载 **ONNX** 模型，可通过 `--features onnx` 启用）。

---

## 核心特性

1. **零外部 C++ 运行时依赖 & 跨 CPU 可移植**：
   - 静态编译即可作为独立二进制分发。
   - 所有 AVX2/FMA 微内核均通过运行期 CPUID 探测（`src/ops/simd.rs`）自动分发：支持 AVX2/FMA 的 CPU 自动走向量化路径，老旧 x86_64 CPU 自动回退标量路径，不会触发 SIGILL。
2. **高性能算子与图优化**：
   - **GEMM 与预打包 1×1 卷积加速**：加载期对 `1×1` 卷积权重执行 `MR=6 × NR=16` Panel-A 预打包（`src/ops/packed_gemm.rs`），前向推理通过 AVX2+FMA 微内核零权重重排直接融合 Bias、GELU/HardSwish/Relu 激活与残差 `Add`；大空间尺度卷积与通用矩阵乘法基于 `faer` 列主序零拷贝视图执行。
   - **Winograd F(2x2, 3x3) 频域卷积**：模型加载期预变换 3×3 Stride=1 卷积权重，降低前向乘法次数。
   - **专用卷积与池化内核**：针对首层 `cin=3, 3x3, s=2`、Depthwise 卷积以及 `2x2` MaxPool 提供直接 AVX2/FMA/NEON 向量化路径，避免冗余 `im2col` 分配。
   - **图算子融合与就地执行**：支持 Conv+BatchNorm 折叠、LayerNorm 融合、HardSwish/GELU 融合、`Conv1x1 + Residual Add` 融合，以及单引用张量的原地激活与残差 `Add`/`Mul`。
   - **高速图像预处理**：`RecPreprocess` 采用零中间图像分配的可分离 Triangle 缩放 + 归一化融合内核，结合 Thread-Local 缓冲池复用内存。
   - **W8A32 INT8 权重量化**：支持将识别模型大词表投影层（`120 × 18,710`）按通道对称量化为 INT8，降低常驻内存占用。
3. **文本行方向分类 (CLS)**：
   - 内置轻量级方向分类模型（`PP-OCRv6_cls.safetensors`，0.98 MB），可按需开启 `0° / 180°` 自动翻转校正。

---

## 性能与精度基准 (vs ONNX Runtime 1.27.0)

测试环境：Intel Core i7-10700（8 物理核 / 16 线程），Windows x86_64，16 线程，使用 `tools/ab_ort_small.py` 与 `tools/compare_rust_onnx.py` 在**相同输入张量与维度**下实测：

### 1. 模型前向速度与精度对比

| 模型 | 输入尺寸 (NCHW) | Rust (`rust_ppocrv6`) `min` / `p50` | ONNX Runtime `min` / `p50` | 速度对比 | FP32 最大绝对误差 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`det_small`** | `1 × 3 × 960 × 704` | **106.81 / 128.64 ms** | 148.73 / 199.79 ms | **Rust 快 1.39x ~ 1.55x** | `3.430e-07` |
| **`det_tiny`** | `1 × 3 × 960 × 704` | **63.64 / 68.43 ms** | 88.11 / 131.54 ms | **Rust 快 1.38x ~ 1.92x** | `1.392e-07` |
| **`cls`** | `1 × 3 × 48 × 192` | 0.89 / 0.97 ms | **0.85 / 0.87 ms** | 与 ORT 接近（0.90x ~ 0.95x） | `2.980e-07` |
| **`rec_small`** | `1 × 3 × 48 × 960` | **15.44 / 19.40 ms** | 19.19 / 24.50 ms | **Rust 快 1.24x ~ 1.26x** | `3.44e-05` |
| **`rec_tiny`** | `1 × 3 × 48 × 960` | **3.74 / 4.00 ms** | 3.64 / 4.44 ms | **打平并 `p50` 快 1.11x** | `2.03e-06` |

### 2. 端到端实测表现

- **单行基准（`cargo run --release --example benchmark`，`tests/data/test_ocr.png`，Small 模型）**：
  - Detection：`10.10 ms` | Recognition：`9.99 ms` | 端到端均值：**`20.09 ms`（Best `17.16 ms`，`49.78 FPS`）**
- **29 行整页文档（`cargo run --release --example ocr_image -- tests/data/bench_doc.png`，1000×1400，冷启动）**：
  - Detection：`184.61 ms` | Recognition：`811.43 ms` | 总耗时：**`996.04 ms`**

---

## 项目结构

```text
.
├── models/                            # PP-OCRv6 模型与词表
│   ├── PP-OCRv6_small_det.safetensors # Small 检测模型
│   ├── PP-OCRv6_small_rec.safetensors # Small 识别模型（支持 50 种语言）
│   ├── ppocrv6_keys.txt               # Small 词典（18,708 字符）
│   ├── PP-OCRv6_tiny_det.safetensors  # Tiny 检测模型
│   ├── PP-OCRv6_tiny_rec.safetensors  # Tiny 识别模型
│   ├── ppocrv6_tiny_keys.txt          # Tiny 词典（6,904 字符）
│   └── PP-OCRv6_cls.safetensors       # 文本行方向分类模型
├── src/
│   ├── lib.rs                         # 库入口导出
│   ├── cli.rs                         # 命令行解析与执行
│   ├── error.rs                       # 错误类型定义
│   ├── tensor.rs                      # 多维张量、缓冲池与广播
│   ├── pipeline.rs                    # OcrEngine 端到端管线
│   ├── engine/                        # 图编译与执行引擎
│   │   ├── graph.rs                   # 计算图节点与属性
│   │   ├── loader.rs                  # SafeTensors 加载器
│   │   ├── onnx_loader.rs             # ONNX 图加载器
│   │   ├── optimize.rs                # 图优化与算子融合 Pass
│   │   └── model.rs                   # 模型编译、预打包与前向调度
│   ├── ops/                           # 计算内核
│   │   ├── simd.rs                    # 运行期 AVX2/FMA 探测
│   │   ├── gemm.rs                    # faer GEMM 封装
│   │   ├── packed_gemm.rs             # 加载期预打包 Conv1x1 AVX2+FMA 微内核
│   │   ├── conv2d.rs                  # Conv1x1、im2col、Depthwise、RGB Stem 内核
│   │   ├── winograd.rs                # Winograd F(2x2, 3x3) 卷积
│   │   ├── conv_transpose2d.rs        # 转置卷积
│   │   ├── matmul.rs                  # 矩阵乘法与 W8A32 INT8 点积
│   │   ├── batchnorm.rs               # BatchNorm
│   │   ├── layernorm.rs               # 融合 LayerNorm
│   │   ├── activation.rs              # 逐元素激活函数
│   │   ├── pool.rs                    # MaxPool / AveragePool / GlobalAveragePool
│   │   ├── resize.rs                  # 插值缩放
│   │   ├── softmax.rs                 # AVX2 向量化 Softmax
│   │   └── elementwise.rs             # 逐元素运算与张量拼接切片
│   ├── preprocess/                    # 图像预处理（det / rec / cls）
│   └── postprocess/                   # DBNet 后处理、多边形反膨胀、透视裁剪、CTC 解码
├── benches/ops.rs                     # Criterion 算子基准
├── examples/                          # ocr_image、benchmark 等示例
├── tests/                             # 单元测试与端到端集成测试
└── tools/                             # 模型转换与 ONNX Runtime 对比脚本
```

---

## 快速开始

### 1. 命令行识别

```bash
# 默认 Small 模型识别
cargo run --release -- tests/data/test_ocr.png

# Tiny 超轻量模型
cargo run --release -- --tiny tests/data/test_ocr.png

# 开启方向分类 + INT8 量化 + 自定义模型目录
cargo run --release -- --small --cls --quantize --model-dir models path/to/image.png
```

### 2. 运行测试与基准

```bash
# 运行完整测试套件
cargo test --release

# 运行端到端基准测试
cargo run --release --example benchmark

# 运行 Criterion 算子级基准
cargo bench --bench ops
```

---

## 在 Rust 项目中使用

在 `Cargo.toml` 中添加依赖：

```toml
[dependencies]
ppocr = { git = "https://github.com/czxichen/rust_ppocrv6.git" }
image = { version = "0.25", default-features = false, features = ["png", "jpeg"] }
```

### 端到端 OCR

```rust
use image::ImageReader;
use ppocr::OcrEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = OcrEngine::new(
        "models/PP-OCRv6_small_det.safetensors",
        "models/PP-OCRv6_small_rec.safetensors",
        "models/ppocrv6_keys.txt",
    )?;

    let img = ImageReader::open("tests/data/test_ocr.png")?.decode()?;
    let results = engine.run(&img)?;

    for (i, res) in results.iter().enumerate() {
        println!("[{}] '{}' ({:.2}%) {:?}", i + 1, res.text, res.score * 100.0, res.points);
    }
    Ok(())
}
```

### 单独调用检测或识别

```rust
let boxes = engine.detect(&img)?;
let results = engine.recognize(&img, &boxes)?;
```

### 高级配置（Tiny / 方向分类 / INT8 量化 / 并发调优）

```rust
use ppocr::{OcrEngine, OcrEngineConfig};

// 1. 开箱即用加载（Small/Tiny + 方向分类）
let engine_cls = OcrEngine::default_small_with_cls()?;
let engine_tiny_cls = OcrEngine::default_tiny_with_cls()?;

// 2. 自定义配置
let config = OcrEngineConfig {
    use_angle_cls: true,
    cls_thresh: 0.9,
    quantize_rec_head: true, // 开启识别分类头 W8A32 INT8 量化
    rec_max_w: 960,          // 识别文本行最大宽度上限
    rec_batch_threads: None, // 多行预处理线程池大小（默认全部可用核心）
    ..Default::default()
};

let engine = OcrEngine::with_config(
    "models/PP-OCRv6_small_det.safetensors",
    "models/PP-OCRv6_small_rec.safetensors",
    "models/ppocrv6_keys.txt",
    config,
)?;
```

### 直接加载 ONNX 模型

默认构建不启用 ONNX 依赖以保持零 protobuf 编译开销；如需直接加载 `.onnx` 模型，可在构建或依赖中开启 `onnx` feature（`--features onnx`）：

```rust
use ppocr::Model;

let model = Model::load("models/PP-OCRv6_small_det.onnx")?;
// 或显式调用：
let model = Model::load_onnx("models/PP-OCRv6_small_det.onnx")?;
```

```bash
cargo build --release --features onnx
```

如需将 `.onnx` 模型转换为单文件 SafeTensors 格式：

```bash
python tools/convert_onnx_to_safetensors.py input_model.onnx output_model.safetensors
```

---

## 构建选项

| 目标 | 命令 |
| :--- | :--- |
| 标准构建（跨 CPU 可移植，推荐） | `cargo build --release` |
| 本机极致调优（不可跨老旧 CPU 移植） | `RUSTFLAGS="-C target-cpu=native" cargo build --release` |
| Windows PowerShell 开启 `target-cpu=native` | `$env:RUSTFLAGS="-C target-cpu=native"; cargo build --release` |
| 启用 ONNX 模型加载构建 | `cargo build --release --features onnx` |

---

## License

本项目遵循 [Apache-2.0](LICENSE) 开源许可证。
