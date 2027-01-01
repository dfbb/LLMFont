# LLMFont

**LLMFont** 是一套完全使用 **Rust 原生实现**、面向 **Apple Silicon（MLX）** 的 AI 中文字体生成工具。输入 **100～1000 张古籍或书法单字图片**（支持楷书、行书、隶书、魏碑、宋体等风格），即可自动完成样本提取、缺失字形生成、结构审校修复、轮廓布尔清理与字库封装，输出完整覆盖 **GBK（CP936 / GB 18030-2022）** 字符集（全部 **21,003 个汉字** + **963/964 个 Noto 非汉字回退符号**）的跨平台 TrueType 字体（`.ttf`）。

---

## 一、项目介绍

### 核心特性

- **100% Rust 原生实现，零 Python 运行时依赖**：图像预处理、几何轮廓追踪、纯 Rust 安全 `.ckpt`/`.pth` 权重读取、MLX 神经网络推理与微调、GlyphWiki/KAGE 骨架解析、轮廓布尔清理、Cubic→Quadratic（`cu2qu`）曲线转换及 `.ttf` 封装均由 Rust 直接完成，不调用 Python、Skia C++ 或 FontTools 外部程序。
- **Apple Silicon MLX 硬件加速**：通过轻量安全的 `mlx-c` FFI 绑定直接调度 Apple Silicon 统一内存与 Metal GPU，完成 `FlowVecFont-REF/XL`（688M）、`StarVector-8B`（4 分片 BF16）以及可选 `FontDiffuser` 的推理，并支持 `FVF-VAE` 在 Apple Silicon 上的 autograd 微调。
- **样本高保真保留**：所有成功提取的输入样本字形（Sample Glyph）在最终字库中原样保留，绝不被生成模型覆盖，并受编译后回读校验（IoU ≥ 0.95）强制保护。
- **三层质量漏斗 + 稀疏 Astra 视觉审校**：99%+ 普通字（Routine Glyph）仅靠本地确定性几何与骨架拓扑规则放行，**绝不调用外部模型**；仅在小样本算法校验（`validate` Contact Sheet）与本地重试耗尽的难字（Hard Glyph）升级时按严格预算调用 `codex` CLI（默认 `gpt-6.3-astra`），同时完整支持 `--offline` 纯离线运行。
- **断点续作与增量缓存**：内置 SQLite 事务型工作区（`WorkspaceSession`）与内容寻址缓存，支持排他写锁、崩溃自动回滚、按配置/样本精准失效与增量续跑。
- **许可证清晰**：默认构建仅包含 MIT 许可的 `FlowVecFont-REF/XL` 生成器；非商用研究许可的 `FontDiffuser` 严格隔离在可选 `--features llmfont-cli/fontdiffuser` 编译特性后；非汉字英数标点由开源 **OFL-1.1 Noto Fonts** 匹配字重与度量自动填充。

### 10-Crate 无环分层架构

```mermaid
flowchart TB
  CLI["llmfont-cli<br/>CLI / WorkspaceSession / BudgetedAstraGate / CoreText 烟测"]
  VEC["llmfont-vec<br/>双路径惰性矢量化 & StarVector-8B"]
  GEN["llmfont-gen<br/>FlowVecFont-REF/XL / FVF-VAE 512·1024 / Stage 3 回退"]
  QA["llmfont-qa<br/>3 层 Quality Gate / Contact Sheet / Local Glyph Repair"]
  TTF["llmfont-ttf<br/>cu2qu / Noto 回退 / TTF 编译与回读校验"]
  IMG["llmfont-img<br/>去噪 / 去印章网格 / 分割 / 排序"]
  KAGE["llmfont-kage<br/>GlyphWiki 闭包索引 & KAGE 骨架"]
  PATHOPS["llmfont-pathops<br/>纯 Rust kurbo 布尔清理 & 极值点"]
  MLX["llmfont-mlx<br/>mlx-c FFI / TensorSource / 安全 ZIP64·Pickle 解析"]
  CORE["llmfont-core<br/>GBK 字符集 / CanonicalGlyph (1000 UPM) / RepairDirective"]

  CLI --> VEC & GEN & QA & TTF & IMG & KAGE & PATHOPS & MLX & CORE
  VEC --> IMG & MLX & PATHOPS & CORE
  GEN --> KAGE & MLX & PATHOPS & CORE
  GEN -.可选 feature: fontdiffuser.-> VEC
  QA --> KAGE & PATHOPS & CORE
  TTF --> PATHOPS & CORE
  IMG & KAGE & PATHOPS --> CORE
```

| Crate | 职责 |
| :--- | :--- |
| `llmfont-core` | 统一 `CanonicalGlyph`（1000 UPM 三次 Bézier）、GBK 21,003 汉字 + GB 18030-2022 映射表、共享 `RepairDirective`、光栅化与 SVG 解析 |
| `llmfont-img` | 多格式（PNG/JPG/GIF/TIFF/BMP）加载、去印章/去格线/去噪、连通域分割、规范化与多样本质量排序 |
| `llmfont-kage` | GlyphWiki `dump_newest_only.txt` / `dump_all_versions.txt` 编译为毫秒级 GBK 闭包索引（`.kidx`），支持 `gb` / `traditional` 区域变体解析与 KAGE 笔画骨架渲染 |
| `llmfont-pathops` | 基于 `kurbo` 的纯 Rust 轮廓布尔并集（Non-Zero）、自交消除、微小碎片清除、TrueType 绕向规范化与极值点插入 |
| `llmfont-mlx` | `mlx-c` 安全 FFI 封装、Metal 显存与自动微分（VJP + AdamW）、纯 Rust 被动式 ZIP64 + Pickle AST 权重读取、统一 `TensorSource` 与自校验 `.safetensors` 缓存 |
| `llmfont-vec` | 几何亚像素追踪 + Schneider 三次曲线拟合（Path B）、`StarVector-8B` MLX 推理（Path A），以及按需惰性加载 8B 模型的 `SampleGlyphExtractor` |
| `llmfont-gen` | `FlowVecFont-REF/XL`（FVF-VAE + Latent Flow Matching）MLX 推理、4 风格 + 4 内容参考组装、3 阶段 512/1024 序列扩展与 Stage 3 部件重组、可选 `FontDiffuser` |
| `llmfont-qa` | 确定性几何与骨架审计、3 层 `Quality Gate`（含零 Astra 本地重试与 3 轮反退化修复）、Contact Sheet 渲染与 Astra 协议校验 |
| `llmfont-ttf` | Noto 风格度量拟合与 963/964 非汉字填充、`cu2qu` 误差受控降阶、TrueType 表写入与原子回读校验 |
| `llmfont-cli` | `llmfont` 可执行程序、事务型 `WorkspaceSession`、预算化 `BudgetedAstraGate` + `CodexTransport`、macOS CoreText 渲染烟测与 5 风格基准评测 |

---

## 二、技术原理

### 1. 统一矢量表示（`CanonicalGlyph`）

全流程所有模块共用单一内部数据结构 `CanonicalGlyph`，消除跨阶段格式转换与坐标漂移：

- **规范化坐标系**：`1000 UPM`（`ascender = 880`，`descender = -120`，Y 轴向上），汉字采用 `1000` 光学居中字宽。
- **几何约定**：闭合三次 Bézier 轮廓（Cubic Bézier）、Non-Zero 填充规则、TrueType 绕向（外轮廓顺时针 CW / 内孔逆时针 CCW）。
- **来源追溯（Provenance）**：严格标记每个字形来源（`SampleGlyph` / `Generated` / `Repaired` / `NotoFallback`），确保原始样本在修复与编译阶段不可被篡改或降级。

### 2. 样本预处理与双路径惰性矢量化

```
Sample Image → 预处理（去印章/格线/归一化）→ 质量排序
  → SampleGlyphExtractor（默认 Hybrid 模式）：
      ├─ Path B：纯 Rust 亚像素轮廓追踪 + 尖角检测 + Schneider 三次曲线拟合（毫秒级）
      └─ 仅当 Path B 出现低置信度 / IoU 不足 / 内孔拓扑丢失时，才惰性加载 StarVector-8B (Path A)
```

- 在 `hybrid` 模式下，如果所有输入样本均由 Path B 高保真提取（掩膜 IoU 与拓扑均达标），系统 **0 次加载 16 GB 的 StarVector-8B 模型**，显着节省显存与启动耗时；即使触发加载，Stage 1 结束后也会显式调用 `release()` 释放 Metal 缓冲，再进入 Stage 2 生成阶段。

### 3. 纯 Rust 安全权重加载与 Apple Silicon MLX 推理

- **零 Python 权重转换**：`llmfont-mlx` 内置被动式 ZIP64 + Pickle AST 解析器，仅解析张量存储元数据与字节偏移，**绝不执行任意 Pickle 指令**，首次读取 `.ckpt`/`.pth` 后自动落盘为本地 `.safetensors` 缓存并通过 SHA-256 自校验。
- **统一 `TensorSource` 抽象**：`FlowVecFont-REF/XL`、`StarVector-8B` 与可选 `FontDiffuser` 统一经由 `TensorSource` 接口加载权重，在 Apple Silicon 上直接映射为 MLX GPU 数组执行前向推理与 VJP 自动微分。

### 4. `FlowVecFont-REF/XL` 生成与三阶段长序列扩展（256 → 512/1024）

每个缺失汉字（Missing Glyph）由 **4 个 Style Reference**（从样本池按结构相似度与笔画覆盖度确定性检索）与 **4 个 Content Reference**（按 `kangxi-1716` / Noto SC / GlyphWiki KAGE 优先级组装）共同驱动生成。

针对原生 FVF-VAE 256 token 长度在复杂繁体/古籍字形上的瓶颈，项目采用三阶段渐进策略：

1. **阶段 1（256 基线 + 拓扑保真压缩）**：在编码前对过采样曲线做保角、保孔洞的 Bézier 压缩，大幅降低 token 占用，拒绝静默截断。
2. **阶段 2（Apple Silicon MLX 原生微调 `finetune-vae`）**：基于 `kangxi-1716` 等开源矢量数据对 FVF-VAE 进行 `512`/`1024` 序列长度微调（支持断点续训与内存压力自适应降 batch），并必须通过**冻结 Flow 3 项晋升门禁**（短字无退化、长字重建提升、显存受控）后才允许晋升用于生产。
3. **阶段 3（GlyphWiki 部件重组与校准笔刷回退）**：当极复杂汉字仍触发 `SequenceOverflow` 时，合成器按目标字自身的 **Structural Skeleton** 自动拆解子部件，为每个子部件独立解析子骨架与参考轮廓再拼装回统一画布，保证复杂汉字结构完整。

### 5. GlyphWiki 区域变体与三层质量漏斗

- **避免日文变体污染**：GlyphWiki 裸码位大量默认指向日文字形（`-j`）。`llmfont-kage` 将 290 MB `dump_newest_only.txt` 与 915 MB `dump_all_versions.txt` 编译为约 6 MB 的本地 GBK 递归闭包索引，按 `--glyph-standard` 严格路由：
  - `gb`（国标简体）：`-g` → bare → `-t` → `-j`
  - `traditional`（传统/康熙）：`-t`/`-k` → bare → `-g` → `-j`
- **三层 Quality Gate（`llmfont-qa`）**：
  - **Tier 1（Routine Glyph 放行）**：确定性检查自交、绕向、墨水覆盖、纵横比及 KAGE 骨架笔画/部件拓扑，合格直接通过（**0 次 Astra 调用**）。
  - **Tier 2（零 Astra 本地重试）**：初始失败或局部缺陷先在本地执行确定性重采样重试（换 seed / CFG / 强化内容参考），完全不消耗 Astra 预算。
  - **Tier 3（Hard Glyph 升级修复）**：仅本地重试仍未通过或超出复杂度阈值的难字，才渲染 Contact Sheet 调用一次 Astra 诊断（受不可退还 SQLite 预算与 `(purpose, codepoints, contact_sheet_sha256)` 缓存约束），并执行最多 3 轮词典序反退化修复（`Resample` → `Reassemble` → `BrushFallback`），始终保留综合评分最优版本。

### 6. 纯 Rust 轮廓清理与跨平台 TTF 编译

- **PathOps 清理**：单调三次曲线切分 → 扫描线求交 → 平面图构建 → Non-Zero 布尔并集 → 极值点插入 → 绕向修正，彻底消除笔画重叠与自交。
- **TTF 封装与回读核验**：依据已生成汉字拟合字重与字高，自动从开源 Noto 字体实体化 963 个（启用 `--include-cp936-euro` 时为 964 个）非汉字回退符号；通过误差受控的 `cu2qu` 转换为 TrueType 二次曲线，写入标准 `glyf`/`cmap`/`head`/`hhea`/`OS/2`/`name`/`post` 表，并在临时文件落盘后执行完整回读校验（验证 GBK 覆盖、确认样本 IoU 与零自交），通过后再原子重命名输出最终 `.ttf`。

---

## 三、安装与环境准备

### 1. 系统与依赖要求

- **推理与微调平台**：Apple Silicon Mac（M1/M2/M3/M4/M5，macOS arm64，建议统一内存 ≥ 32 GB；若启用 `StarVector-8B` 建议 ≥ 48 GB）
- **Rust 工具链**：Rust 1.85+ / Cargo（本项目在 `rustc 1.100.1` 验证通过）
- **Apple MLX C 库**（macOS 推理必需）：通过 Homebrew 安装 `mlx` 与 `mlx-c`
- **Codex CLI**（可选，仅在使用 Astra 视觉校验与难字诊断时需要；离线模式 `--offline` 无需安装）

### 2. 安装 MLX 依赖（macOS Apple Silicon）

```bash
brew install mlx mlx-c
```

`crates/llmfont-mlx/build.rs` 默认自动搜索以下动态库路径并写入 rpath：
- `/opt/homebrew/opt/mlx-c/lib`（可通过环境变量 `MLX_C_LIB_DIR` 覆盖）
- `/opt/homebrew/opt/mlx/lib`（可通过环境变量 `MLX_LIB_DIR` 覆盖）

### 3. 克隆并编译

```bash
git clone https://github.com/dfbb/LLMFont.git
cd LLMFont

# 默认发行版编译（MIT 许可纯净构建：FlowVecFont-REF/XL + StarVector-8B + 纯 Rust PathOps/TTF）
cargo build --release -p llmfont-cli

# 可选：启用非商用研究许可的 FontDiffuser 对比生成器
cargo build --release -p llmfont-cli --features fontdiffuser
```

编译完成后，可执行文件位于：

```text
target/release/llmfont
```

### 4. 准备外部资产与模型权重（不包含在 Git 仓库中）

完整运行需在本地准备以下开源数据与预训练权重（目录默认已被 `.gitignore` 排除）：

| 资产 | 用途 | 说明 |
| :--- | :--- | :--- |
| `FlowVecFont-REF/XL` (`model.ckpt`) | 默认主力矢量字形生成模型 | MIT 许可，首次运行由纯 Rust 安全解析并缓存为 `.safetensors` |
| `StarVector-8B`（4 分片 safetensors 目录） | 可选/Hybrid 升级样本矢量化模型 | 仅在 `starvector` 模式或 `hybrid` 触发升级时惰性加载 |
| `GlyphWiki` (`dump_newest_only.txt` 及可选 `dump_all_versions.txt`) | 21,003 汉字结构骨架与部件拆解 | 由 `llmfont prepare` 编译为本地 `.kidx` 索引 |
| `Noto Fonts`（OFL-1.1 资产包） | 963/964 非汉字回退与 Noto SC 内容参考 | 支持通过 `--noto-pins` 校验下载或 `--assets-dir` 离线导入（来源：`https://github.com/notofonts/notofonts.github.io/tree/main/fonts`） |
| `kangxi-1716`（可选） | 高质量古籍内容参考、VAE 微调与评测基准 | 推荐用于古籍/传统风格生成及 `finetune-vae` |
| `FontDiffuser` `.pth` 目录（可选） | 非商用对比生成后端 | 仅在 `--features fontdiffuser` 下按需启用 |

---

## 四、使用指南

`llmfont` 提供 7 个核心子命令：`prepare`、`build`、`validate`、`compile`、`status`、`finetune-vae`、`benchmark`。

### 1. 初始化工作区与资产（`prepare`）

验证并缓存 Noto 字体、编译 GlyphWiki GBK 闭包索引、转换并缓存模型权重为 `.safetensors`：

```bash
llmfont prepare \
  --work-dir .llmfont-work \
  --assets-dir /path/to/noto-staged \
  --glyphwiki-dump /path/to/glyphwiki/dump_newest_only.txt \
  --glyphwiki-all-versions /path/to/glyphwiki/dump_all_versions.txt \
  --flowvecfont-ckpt /path/to/flowvecfont-ref-xl/model.ckpt \
  --starvector-dir /path/to/starvector-8b-im2svg \
  --glyph-standard gb \
  --noto-pairing serif \
  --max-astra-calls 20 \
  --offline
```

> 提示：
> - `--glyph-standard` 支持 `gb`（国标简体字形）与 `traditional`（传统/康熙字形）。
> - 如需包含 CP936 欧元符号 `U+20AC`（964 个回退符号），添加 `--include-cp936-euro`。
> - 重复运行 `prepare` 会自动继承已持久化的 `max-astra-calls` 上限与 `include-cp936-euro` 配置。

### 2. 端到端自动生成完整 GBK 字体（`build`）

输入单字样本目录（或显式 `--samples-manifest` JSON），自动完成样本提取 → 缺失字生成 → 质量闭环修复 → `.ttf` 编译与回读校验：

```bash
# 全量 21,003 汉字 + 963 Noto 回退符号，输出完整 GBK TrueType 字体
llmfont build \
  --work-dir .llmfont-work \
  --samples-dir /path/to/calligraphy-samples \
  --kangxi-dir /path/to/kangxi-1716 \
  --glyph-standard gb \
  --vectorizer hybrid \
  --family-en "MyCalligraphy" \
  --family-zh "古籍楷书" \
  --style-en "Regular" \
  --style-zh "常规体" \
  --max-astra-calls 20 \
  --report-dir ./reports \
  --output ./output/MyCalligraphy.ttf
```

**常用开发/调试变体**：

```bash
# 1) 纯离线小字集冒烟测试（不调用 codex，允许输出子集字体）
llmfont build \
  --work-dir .llmfont-work \
  --samples-dir /path/to/calligraphy-samples \
  --glyph-standard gb \
  --chars "永,和,九,年,岁,在,癸,丑" \
  --allow-subset \
  --offline \
  --output ./output/preview.ttf

# 2) 使用已通过晋升门禁的 512/1024 扩展 VAE 模型
llmfont build \
  --work-dir .llmfont-work \
  --samples-dir /path/to/calligraphy-samples \
  --extended-vae .llmfont-work/vae-512/promoted-vae-512.safetensors \
  --output ./output/MyCalligraphy-512.ttf

# 3) 中断后断点续作（直接重跑同一 --work-dir 即可自动恢复；也可指定起始阶段）
llmfont build \
  --work-dir .llmfont-work \
  --samples-dir /path/to/calligraphy-samples \
  --from-stage generate \
  --output ./output/MyCalligraphy.ttf
```

### 3. 小样本算法视觉校验（`validate`）

在全量批量生成前，渲染小样本 Contact Sheet 并交由 Astra 检查生成与风格一致性（仅针对未放行样本，自动拒绝已通过的 Routine Glyph 与 Sample Glyph，避免浪费额度）：

```bash
llmfont validate \
  --work-dir .llmfont-work \
  --sample-size 8 \
  --astra-model gpt-6.3-astra \
  --sheet-out ./reports/contact-sheet.png \
  --report-out ./reports/validate-report.json
```

> 离线预检时加 `--offline`，将渲染 Contact Sheet 并返回显式离线旁路报告而不启动 `codex`。若工作区已有晋升的 `512`/`1024` 扩展 VAE，`validate` 会自动发现并加载（也可用 `--extended-vae` 显式指定）。

### 4. 从缓存字形直接重新编译字体（`compile`）

修改字体元信息、Noto 搭配风格（`serif`/`sans`）或重新验证产物时，无需重新推理：

```bash
llmfont compile \
  --work-dir .llmfont-work \
  --family-en "MyCalligraphy" \
  --family-zh "古籍楷书" \
  --noto-pairing serif \
  --offline \
  --output ./output/MyCalligraphy-v2.ttf
```

### 5. 查看工作区进度与 Astra 预算（`status`）

只读查询（不会阻塞正在写入的 `build` 进程）：

```bash
llmfont status --work-dir .llmfont-work
llmfont status --work-dir .llmfont-work --json
```

### 6. FVF-VAE 长序列微调与晋升门禁（`finetune-vae`）

在 Apple Silicon 上直接通过 MLX autograd 将 `FVF-VAE` 序列长度从 256 扩展至 `512` 或 `1024`，并通过 3 项冻结 Flow 门禁后自动注册为工作区晋升资产：

```bash
llmfont finetune-vae \
  --work-dir .llmfont-work \
  --kangxi-dir /path/to/kangxi-1716 \
  --target-max-len 512 \
  --steps 200 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --run-gate \
  --promote \
  --offline
```

> 中断后附加 `--resume` 即可从上次 checkpoint 等价续训。

### 7. 5 风格固定划分基准评测（`benchmark`）

评测双路径矢量化精度（对比 `kangxi-1716` PNG/SVG）及 5 种书体严格零泄漏留出集的生成质量：

```bash
llmfont benchmark \
  --tests-dir ./tests \
  --work-dir .llmfont-work \
  --flowvecfont-ckpt /path/to/cached-fvf.safetensors \
  --glyphwiki-index .llmfont-work/assets/glyphwiki.kidx \
  --noto-dir .llmfont-work/assets/noto \
  --report-out ./reports/benchmark.json
```

---

## 五、运行自动化测试

```bash
# 全工作区单元测试与集成测试（默认特性集）
cargo test --workspace --offline

# 启用 FontDiffuser 特性集的完整测试
cargo test --workspace --features llmfont-cli/fontdiffuser --offline

# 严格代码检查（0 警告）
cargo clippy --workspace --all-targets -- -D warnings

# Apple Silicon 实机 release 完整测试（含 MLX、StarVector-8B、FlowVecFont-REF/XL、FVF-VAE 512 与 CoreText 渲染烟测）
cargo test --release --workspace --features llmfont-cli/fontdiffuser --offline
```

---

## 六、项目文档与设计记录

- 领域术语表：[GLOSSARY.md](GLOSSARY.md)
- 技术规格书：[docs/spec/llmfont-spec.md](docs/spec/llmfont-spec.md)
- 开发实施计划：[docs/plan/llmfont-plan.md](docs/plan/llmfont-plan.md)
- 架构决策记录（ADR）：
  - [ADR-0001：Rust 原生 MLX 与唯一 Codex 例外](docs/adr/0001-rust-native-mlx-and-sole-codex-exception.md)
  - [ADR-0002：主生成器选型、分阶段 512/1024 扩展与双路径矢量化](docs/adr/0002-dual-engine-vectorization-and-staged-fvf-extension.md)
  - [ADR-0003：直接绑定 mlx-c 与纯 Rust PathOps](docs/adr/0003-mlx-c-ffi-and-pure-rust-pathops.md)
  - [ADR-0004：稀疏 Astra 调用策略](docs/adr/0004-sparse-astra-usage-for-validation-and-hard-glyphs.md)
  - [ADR-0005：1000 UPM 统一字形、GlyphWiki 变体优先级与 Noto 回退](docs/adr/0005-canonical-glyph-1000-upm-and-glyphwiki-variant-priority.md)

---

## 七、许可证

- 本项目源代码遵循 **MIT License**，详见 [LICENSE](LICENSE)。
- 外部引用的预训练权重与字体资产分别遵循其原始许可证（`FlowVecFont-REF/XL`：MIT；`Noto Fonts`：SIL OFL-1.1；`GlyphWiki`：GlyphWiki License；可选 `FontDiffuser`：仅限非商用学术研究，默认构建不包含）。
