# LLMFont 技术规范（Technical Specification）

> Status: `ready-for-agent`
> 本规范使用 `GLOSSARY.md` 的领域术语，ADR-0001 至 ADR-0005 均具约束力。标注为 **Design-decision contract** 的片段用于固定决策，不是实现代码。

## Problem Statement

用户手中有 100–1,000 张来自古籍、碑帖拓片或书法数据集的单字 **Sample Image**，希望得到一套风格一致、可直接安装使用的完整中文字体。目前存在以下困难：

- **字量缺口大**：**Target Charset** 为完整 GBK（CP936），仅 **Han Character** 就有 21,003 个，样本只能覆盖其中一小部分，其余均为 **Missing Glyph**。
- **样本质量参差**：**Sample Image** 常带有噪点、印章、界格、边框、邻字残墨和倾斜，同一字还可能有多张质量不一的样本。
- **真迹容易丢失**：用户希望真实字迹被忠实保留，而不是被模型重新生成的版本替换。
- **生成结果不可靠**：AI 生成的轮廓可能缺笔、并笔、断笔、自交或部件错位，人工逐字检查两万余字并不现实，逐字调用视觉模型成本过高。
- **字形标准易混淆**：GlyphWiki 的许多裸码位指向日本字形（`-j`），未经显式处理会悄悄混入目标字体。
- **工具链与许可复杂**：常见方案依赖 Python、第三方字体二进制和许可不一的模型权重，难以在本地稳定复现，也难以确认能否商用。
- **长任务脆弱**：全字库处理耗时长，中断后若需从头计算，代价不可接受。

## Solution

LLMFont 是运行于 Apple Silicon macOS 的 Rust 原生命令行工具，将一组 **Sample Image** 转换为覆盖完整 **Target Charset** 的标准跨平台 `.ttf`。

1. **预处理**：分割单字墨迹，去除噪点、印章、界格和邻字残墨，并对同字多样本自动排序，允许用户通过 manifest 指定首选。
2. **矢量化**：通过 `StarVector-8B` 与原生几何轮廓拟合两条路径得到 **Sample Glyph**，忠实保留于最终字体。
3. **生成**：以 `FlowVecFont-REF/XL` 为默认引擎，用 4 个 **Style Reference** 和 4 个 **Content Reference** 生成每个 **Missing Glyph**。
4. **清理与审核**：所有轮廓经纯 Rust 几何清理，再由 **Quality Gate** 依据几何规则与 **Structural Skeleton** 在本地审核。
5. **修复**：先应用 **Common Rule Fix**，再对个别缺陷执行 **Local Glyph Repair**。Astra 仅用于 **Algorithmic Validation** 和 **Hard Glyph**。
6. **补全与编译**：以 Noto 轮廓填充 **Fallback Symbol**，将三次曲线转换为二次曲线，输出并校验 `.ttf`。

全部阶段共享唯一的矢量表示 **Canonical Glyph**。进度与产物保存在 `.llmfont-work/`，支持暂停、恢复和局部重跑。`--offline` 下无需 `codex` 即可端到端完成。

## User Stories

### 输入与预处理

1. 作为字体创作者，我希望一次导入 100–1,000 张 **Sample Image**，以便用现有素材启动整套字体制作。
2. 作为字体创作者，我希望直接使用 PNG、JPG、GIF、TIFF 和 BMP 文件，以便无需预先转换格式。
3. 作为字体创作者，我希望通过 manifest 声明每张 **Sample Image** 对应的字符，以便字符身份明确可查。
4. 作为字体创作者，我希望无法读取、缺少字符标注或不属于 **Target Charset** 的输入被逐项报告，以便修正素材而不必猜测原因。
5. 作为字体创作者，我希望自动去除纸张噪点和拓片斑驳，以便轮廓只反映真实笔画。
6. 作为字体创作者，我希望自动去除红色印章，以便印文不会成为字形的一部分。
7. 作为字体创作者，我希望自动去除界格与边框，以便格线不会被识别为笔画。
8. 作为字体创作者，我希望自动去除邻字残墨，以便每张 **Sample Image** 只保留目标字。
9. 作为字体创作者，我希望图像经过纠偏、紧致裁切与归一化，以便不同来源的样本具有一致的尺度和姿态。
10. 作为字体创作者，我希望同字多样本按清晰度、完整性、居中度、笔画清晰度和噪声水平自动排序，以便默认采用最佳样本。
11. 作为字体创作者，我希望在 manifest 中固定首选 **Sample Image**，以便我的审美判断优先于自动排序。
12. 作为字体创作者，我希望首选样本矢量化失败时依次尝试同字的其他样本，以便尽量保留真迹。

### 矢量化与 Sample Glyph

13. 作为字体创作者，我希望 **Sample Glyph** 忠实保留原迹形态，以便最终字体留存书家的真实笔意。
14. 作为字体创作者，我希望已有 **Sample Glyph** 的字符不会被生成结果静默替换，以便信任真迹保留承诺。
15. 作为字体创作者，我希望某字全部样本均不可用时转为 **Missing Glyph** 并记录原因，以便字库仍然完整且来源透明。
16. 作为流水线操作者，我希望能选择几何路径、`StarVector-8B` 路径或混合路径，以便按素材质量取舍。
17. 作为流水线操作者，我希望混合模式先走几何路径，并仅对低 IoU 或退化的 **Sample Image** 升级到 `StarVector-8B`，以便减少不必要的模型推理。
18. 作为算法工程师，我希望两条路径在同一 `kangxi-1716` PNG/SVG ground truth 上按统一划分、配准和回渲染分辨率比较，以便依据数据决定默认策略。
19. 作为算法工程师，我希望两条路径均输出 **Canonical Glyph**，以便下游无需区分矢量化来源。
20. 作为流水线操作者，我希望 `StarVector-8B` 的无效或截断输出被识别并拒绝，且权重加载时校验实际 `49,157` 行 embedding 与 SVG 特殊 token，以便残缺轮廓或词表越界不会进入字体。

### 资产、索引与许可

21. 作为流水线操作者，我希望一次性编译 GlyphWiki `dump_newest_only` 的 GBK 递归闭包索引（并对闭包中的固定 `@<version>` 引用按需补取 `dump_all_versions`），以便后续离线进行毫秒级且版本忠实的查询。
22. 作为简体字体创作者，我希望使用 `--glyph-standard gb`，以便在顶层、整字别名链和未加后缀子部件上统一优先采用 `-g` 字形。
23. 作为传统字形创作者，我希望使用 `--glyph-standard traditional`，以便在顶层、整字别名链和未加后缀子部件上统一优先采用 `-t`/`-k` 字形。
24. 作为字体创作者，我希望任何回退到 `-j` 的字符（含别名链指向 `-j` 和子部件解析至 `-j`）都被记录，以便不会无意混入日本字形。
25. 作为流水线操作者，我希望 `llmfont prepare` 校验并缓存固定版本与 SHA-256 的 Noto 及其他本地资产，且缺失或损坏在运行前被发现，以便离线长任务不会中途失败。
26. 作为安全审查者，我希望 `.ckpt`/`.pth` 通过被动 pickle AST 解析仅读取受限 `state_dict` 张量元数据与字节偏移并拒绝任意构造器执行与越界偏移，以便显著降低反序列化风险。
27. 作为流水线操作者，我希望转换后的权重及多分片原生 `.safetensors` 均按完整内容身份校验和缓存，以便后续加载无需重复转换且不会错读分片。
28. 作为发布负责人，我希望默认构建不包含 `FontDiffuser`，以便非商业许可不会影响默认产物。
29. 作为研究人员，我希望通过显式 Cargo feature 启用 `FontDiffuser`，以便在许可允许的研究场景中进行比较。
30. 作为发布负责人，我希望构建报告列出实际使用的模型、数据、版本和许可，以便发布前完成合规核查。

### 生成

31. 作为字体创作者，我希望所有 **Missing Glyph** 自动生成，以便得到符合版本化 GBK/GB 18030-2022 映射表的全部 21,003 个 **Han Character**。
32. 作为字体创作者，我希望每个 **Missing Glyph** 按 GlyphWiki KAGE 递归部件树、共享根部件、200×200 空间布局与笔画数/密度匹配 4 个 **Style Reference**，以便生成结果贴近相关真迹。
33. 作为算法工程师，我希望 4 个 **Content Reference** 分别来自 `Noto Serif SC`、`Noto Sans SC`、`kangxi-1716` 和 KAGE 渲染轮廓，以便结构条件互为补充。
34. 作为流水线操作者，我希望某个 **Content Reference** 来源缺字时按确定规则补足槽位并记录，以便生成不会中断。
35. 作为字体创作者，我希望可用 **Style Reference** 不足 4 个时得到明确错误，以便补充合格样本。
36. 作为算法工程师，我希望仅在固定 `FlowVecFont-REF/XL`（且不依赖缺失 `Character ID` 映射表的 `STR/XL`）下复现默认生成路径，以便离线构建开箱可用。
37. 作为算法工程师，我希望生成记录随机种子、模型和参考字形，以便复现任一 **Canonical Glyph**。
38. 作为算法工程师，我希望在任何截断前分别统计输入轮廓、参考轮廓和生成输出的 `max_len=256` 截断率及压缩误差，以便判断是否需要扩展序列。
39. 作为算法工程师，我希望在 Rust+MLX 上将 FVF-VAE 微调到 `512` 或 `1024`，以便容纳复杂书法轮廓。
40. 作为算法工程师，我希望未经微调或未通过冻结 Flow Transformer 兼容性门禁的长序列 VAE 被拒绝，以便避免分布漂移破坏轮廓。
41. 作为算法工程师，我希望 VAE 微调可从检查点恢复，以便中断后不丢失训练进度。
42. 作为字体创作者，我希望仍超出序列上限且具备可靠 KAGE 部件结构的 **Han Character** 通过拆分与重组生成，其余走笔刷回退，以便极端复杂字也有确定结果。

### 几何清理、审核与修复

43. 作为字体创作者，我希望自交与重叠笔画被合并，以便字形在不同渲染器中正确填充。
44. 作为字体工程师，我希望轮廓具有极值点、正确方向和精简节点，以便得到高质量 TrueType 轮廓。
45. 作为字体工程师，我希望几何清理保留内部字腔，以便复杂字不会被填实。
46. 作为质量负责人，我希望每个生成字形接受笔画、部件、比例和碎片检查，以便发现缺笔、并笔、断笔和错位。
47. 作为质量负责人，我希望 **Routine Glyph** 完全由本地规则放行，以便不产生 Astra 调用。
48. 作为质量负责人，我希望草书化连笔与真实缺陷分别判定，以便行书不会因合理并笔被大量误判。
49. 作为算法工程师，我希望在批量 **Routine Glyph** 放行前用预先选定且数量有界的小样本 **Contact Sheet** 执行 **Algorithmic Validation**，以便在全量生成前发现系统性问题。
50. 作为算法工程师，我希望 `llmfont validate` 汇总的重复缺陷驱动操作者修改版本化配置或规则（**Common Rule Fix**），以便避免逐字处理同一问题。
51. 作为流水线操作者，我希望更新 **Common Rule Fix** 配置后内容寻址缓存自动只使受影响产物失效，以便无需重算全部字形。
52. 作为质量负责人，我希望本地重试失败或复杂度超限的字符标记为 **Hard Glyph**，以便集中使用有限预算。
53. 作为质量负责人，我希望 **Hard Glyph** 获得 Astra 的结构化诊断，以便修复动作可被确定性解析。
54. 作为质量负责人，我希望每个 **Hard Glyph** 最多修复 3 轮，以便成本有界。
55. 作为字体创作者，我希望较差的新版本不会覆盖历史最佳版本，以便修复不会造成退化。
56. 作为字体创作者，我希望 **Local Glyph Repair** 使用风格一致的部件，以便修复后的字不显突兀。
57. 作为字体创作者，我希望最终回退笔画按 **Style Reference** 校准，以便字体中不会出现原始 KAGE 明朝体笔画。
58. 作为质量负责人，我希望仍未解决的字形被明确列出，以便在发布前人工决定。

### 离线与 Astra 预算

59. 作为离线用户，我希望 `--offline` 在未安装 `codex` 时也能完成全流程，以便不依赖外部服务。
60. 作为流水线操作者，我希望用 `--max-astra-calls` 设定硬上限，以便控制调用成本。
61. 作为流水线操作者，我希望恢复任务时沿用已消耗的预算，以便重启不会绕过上限。
62. 作为流水线操作者，我希望 `codex` 超时、失败或返回无效 JSON 时回到本地流程，以便外部故障不会阻断交付。
63. 作为审计人员，我希望查看每次 Astra 调用的目的、对象和结论，以便核实调用符合规则。

### 编译与交付

64. 作为字体用户，我希望字体覆盖完整 GBK，以便日常文本不会出现缺字。
65. 作为字体用户，我希望 ASCII、数字、标点、假名和符号与汉字的字重和度量协调，以便混排自然。
66. 作为字体用户，我希望获得标准 `.ttf`，以便在主流平台安装使用。
67. 作为字体工程师，我希望 `cmap` 同时包含 Format 4 与 Format 12，以便兼顾 BMP 和完整 Unicode 查询。
68. 作为字体工程师，我希望发布前校验表结构、校验和与 GBK 覆盖，以便无效字体不会被标记为成功。
69. 作为 macOS 用户，我希望产物通过 CoreText 渲染检查，以便确认系统能实际加载和显示。
70. 作为字体创作者，我希望设置字体名称与版本，以便区分不同作品和迭代。

### 运行、恢复与基准

71. 作为流水线操作者，我希望暂停后从已完成的字形继续，以便安全运行长任务。
72. 作为流水线操作者，我希望进程崩溃后自动恢复未完成项，以便无需手工清理状态。
73. 作为字体创作者，我希望替换一张 **Sample Image** 后只重算受影响内容，以便快速迭代。
74. 作为流水线操作者，我希望按字符或阶段局部重跑，以便针对性排查问题。
75. 作为流水线操作者，我希望查看各阶段进度、失败项和预算余额，以便了解任务状态。
76. 作为流水线操作者，我希望内存压力下自动清理缓存并缩小批次，以便降低长任务被系统终止的风险。
77. 作为流水线操作者，我希望两个进程不能同时写入同一工作区，以便状态不会损坏。
78. 作为算法工程师，我希望 Rust MLX 实现与参考权重输出做数值比对，以便区分移植错误与模型质量问题。
79. 作为算法工程师，我希望在宋体、楷书、行书、隶书和魏碑的 held-out 样本上评测，以便了解各风格的泛化能力。
80. 作为算法工程师，我希望 held-out 字符不进入 **Style Reference** 或微调数据，以便评测结果不受泄漏影响。
81. 作为维护者，我希望基准报告包含配置、资产版本和逐字结果，以便比较不同版本。
82. 作为审计人员，我希望追溯任一字形的样本、模型、参考字形、修复轮次或 Noto 来源，以便解释最终字体内容。

## Implementation Decisions

### 1. 总体约束

- 全部流水线逻辑以 Rust 实现，不含 Python 运行时、Python 复用代码或第三方字体/C++ 二进制工具。
- MLX 通过 Homebrew `mlx-c 0.8.0`（MLX 0.33.0）直接 FFI 调用，是明确的系统库依赖。
- `codex` CLI 是唯一允许调用的外部可执行程序，且不是完成流水线的必要条件。
- 目标平台为 Apple Silicon macOS，目标机型为 Apple M5 Max 128 GB 统一内存。

### 2. Cargo workspace（5 层无环 DAG）

| 层级 | Crate | 职责 | 主要边界 |
|---|---|---|---|
| Tier 0 | `llmfont-core` | **Canonical Glyph**、清理前 `RawOutline`、版本化 **Target Charset**、provenance、只读 TTF/OTF/SVG → `RawOutline` 加载器、确定性 2D 光栅化 | 不依赖其他业务 crate |
| Tier 1 | `llmfont-mlx` | `mlx-c` 安全封装、原生分片/转换 `.safetensors`、被动 `.ckpt`/`.pth` AST 读取、autograd、AdamW、内存控制 | 唯一允许接触 MLX FFI 的 crate |
| Tier 1 | `llmfont-pathops` | 布尔清理、极值点、方向与受约束曲线重拟合 | `RawOutline` → **Canonical Glyph** |
| Tier 1 | `llmfont-kage` | GlyphWiki 索引、固定版本补取、递归变体解析、KAGE `RawOutline` 渲染与 **Structural Skeleton**（不含审核判定） | 字符与标准 → **Structural Skeleton** / `RawOutline` |
| Tier 1 | `llmfont-img` | 墨迹分割、清理、归一化、质量排序 | **Sample Image** → 归一化光栅与质量分 |
| Tier 2 | `llmfont-vec` | 组合 `img`、`mlx`、`pathops`，提供 `StarVector-8B` 与几何双路径矢量化 | **Sample Image**(s) → **Sample Glyph**（**Canonical Glyph**） |
| Tier 2 | `llmfont-gen` | 组合 `core`、`mlx`、`kage`、`pathops`（及 `fontdiffuser` feature 下的 `vec`），参考检索、FlowVecFont 与序列扩展 | 条件输入 → 已清理 **Canonical Glyph** |
| Tier 3 | `llmfont-qa` | 全部确定性几何与 **Structural Skeleton** **Quality Gate** 审核、**Contact Sheet** 渲染、修复决策，接受注入的 `AstraReviewer` trait 端口 | **Canonical Glyph** 与参考 → 判定与修复动作 |
| Tier 3 | `llmfont-ttf` | **Fallback Symbol** 适配、`cu2qu`、字体表编译与反读校验 | 字形集合 + Noto 资产 → 已校验 `.ttf` |
| Tier 4 | `llmfont-cli` | 命令、编排、SQLite 阶段检查点、内容寻址缓存、带预算预留的 `CodexAstraAdapter`（实现 `qa` 端口）、报告 | 唯一负责全局流程与持久化状态的 crate |

依赖严格从高层指向低层（禁止 `qa ↔ cli`、`gen ↔ ttf`、`kage ↔ qa` 反向或拆分依赖）。后端使用有限枚举选择，不设通用插件框架。

### 3. Canonical Glyph 与 Target Charset

**Design-decision contract：**

```text
RawOutline        // 清理前内部轮廓（仅 Tier 0/1/2 间流转，不代表已验证交付态）
CanonicalGlyph {
  codepoint
  contours: closed cubic Bézier contours (post-pathops invariants guaranteed)
  advance_width
  provenance:
      SampleGlyph(source_id, rank)
    | Generated(model, refs, repair_round)
    | ComponentAssembled(parts)
    | BrushFallback
    | NotoFallback
}
```

- 坐标系为 `1000 UPM`、Y-up，`ascender = 880`，`descender = -120`。
- 所有轮廓闭合，使用 Non-Zero 填充，外轮廓 CW，内轮廓 CCW。
- **Han Character** 的 `advance_width` 固定为 `1000`，并进行光学居中。
- **Fallback Symbol** 使用与目标字体匹配后的 Noto 步进宽度（空格允许无轮廓，但必须保留合法步进宽度）。
- 坐标必须为有限数值。退化轮廓在清理阶段删除，空的 **Han Character** 轮廓视为失败。
- SVG 仅可作为模型输出、ground truth 或调试格式，不得成为第二种内部表示。

**Target Charset 精确契约（GBK / GB 18030-2022 映射，版本化清单 + SHA-256）：**

- **21,003 个 Han Character**：`GBK/2`（`0xB0A1..0xF7FE`，排除 `0xD7FA..0xD7FE`：6,763）+ `GBK/3`（`0x8140..0xA0FE`，`b2 != 0x7F`：6,080）+ `GBK/4`（`0xAA40..0xFEA0`，`b2 != 0x7F`：8,160）。
- `0xFE51..0xFEA0` 中 14 个遗留 PUA 槽位按 **GB 18030-2022** 标准 Unicode 映射（`U+9FB4..U+9FBB`、`U+20087`、`U+20089`、`U+200CC`、`U+215D7`、`U+2298F`、`U+241FE`），可实现 `21,003/21,003` GlyphWiki 覆盖，并避免严格 CP936 缺失 80 字或 legacy PUA 在 GlyphWiki/Noto 中零命中；可选在 `cmap` 中将旧版 `U+E816..U+E864` 别名为同一 glyph ID。其中 6 个 Plane-2 码位必须由 `cmap` Format 12 覆盖。
- **Fallback Symbol**：可打印 ASCII `0x20..0x7E`（95）+ 已分配非 PUA 的 `GBK/1`（`0xA1A1..0xA9FE`）与 `GBK/5`（`0xA840..0xA9A0`，`b2 != 0x7F`）（868，若含 CP936 欧元 `0x80 → U+20AC` 则共 964；清单逐码固定 `U+3007`、兼容汉字、空格、控制字符与 `0x80` 归属）。
- 未分配的 GBK 用户自定义 PUA 区（`U+E000..U+F8FF`）排除在 **Target Charset** 之外。严禁通过补入任意 Unicode 扩展区字符凑满 21,003。

### 4. 输入与预处理

- manifest 将每张 **Sample Image** 映射到一个 Unicode 字符，并可标记首选项。文件名推断不作为隐式行为。
- 非 **Han Character** 的 manifest 条目明确拒绝进入 **Sample Glyph** 路径（避免与强制 Noto **Fallback Symbol** 来源冲突）。
- 处理顺序为：解码、印章去除、降噪与墨迹分割、界格/边框去除、邻字残墨去除、纠偏、紧致裁切、归一化。
- 去除连通域时优先保护目标字的离散点画。无法可靠区分时保留墨迹并标记低置信度。
- 质量排序综合清晰度、完整性、居中度、笔画清晰度和噪声水平，分项得分写入状态库。
- 用户固定的首选样本始终排在第一。只有其**源样本本身不可用**时才尝试后续样本，并在报告中说明。

### 5. 双路径矢量化

- **Path A**：Rust+MLX `StarVector-8B`，使用 `siglip_384` 图像编码器与 `starcoder2-7b` causal LM。基础 `config.json` 为 `vocab_size=49152`，但实际 `safetensors` `embed_tokens.weight` 为 `[49157, 4608]`（BF16），含 5 个新增 token（`[PAD]=49152`、`<svg-start>=49153`、`<image-start>=49154`、`<caption-start>=49155`、`<svg-end>=49156`）；加载时必须交叉校验 tokenizer、特殊 token 与实际张量形状。
- **SVG 子集契约**：仅接受封闭的填充路径子集，固定 `viewBox`、Y 轴翻转、复合路径、`fill-rule` 和仿射变换语义；遇到不支持特性、外部资源、截断或无法闭合输出时直接拒绝。
- **Path B**：原生 Rust 轮廓追踪与三次 Bézier 拟合，保留角点、孔洞和离散笔画。
- 两条路径均在 `llmfont-vec` 内部经 `llmfont-pathops` 产出 **Canonical Glyph**，并在统一素材划分、配准、回渲染分辨率和失败统计下评测（同时报告对原始 PNG 与 `kangxi-1716` SVG 的误差，注明后者源于描摹且披露了残余误差与划痕）。
- 支持 `geometric`、`starvector`、`hybrid` 三种模式。基准冻结前以 `hybrid` 为工作默认值。
- `hybrid` 先执行 Path B；若 Path B 无效或退化（结合预处理置信度、拓扑完整度与回渲染 IoU），再执行 Path A。**先淘汰无效候选**，再按几何有效 → 拓扑/笔画完整（护住笔锋、离散点画和微小字腔）→ IoU 比较保留最佳者；两条路径均无效时切换同字下一张 **Sample Image**。
- 升级阈值由基准确定并写入版本化配置，不在本规范中预设数值。
- **Sample Glyph** 也须接受本地 **Structural Skeleton** 审核，但结构分歧仅记警告（古代异体写法可合理偏离现代骨架）。**区分“源样本不可用”与“后续清理/编译失败”**：已确认的 **Sample Glyph** 禁止被生成结果静默替换；若后续处理或编译失败，须保留来源并显式报错，而不是退化为 **Missing Glyph**。

### 6. 生成引擎

- 默认（且唯一内置）生成模型为 `FlowVecFont-REF/XL`（MIT），输入 4 个 **Style Reference** 和 4 个 **Content Reference**，调度器为 `FlowMatchEulerDiscreteScheduler`（`num_train_timesteps=1000`，默认 `num_inference_steps=32`、`guidance_scale=3.0`）。
- **`Canonical Glyph ↔ FVF-VAE` 双向契约**（对齐 `torchfont 0.13.13`）：嵌入的 14M FVF-VAE 为 `d_model=192`、`nhead=3`、`dim_feedforward=768`、`num_layers=12`、`max_len=256`、`num_latent_tokens=32`、`latent_dim=16`，`ElementType` 含 7 类 token（`END`、`PAD`、`MOVE_TO`、`LINE_TO`、`QUAD_TO`、`CURVE_TO`、`CLOSE`），`coord_head` 输出 6 个坐标槽位。编码前须执行与参考一致的 `QuadToCubic(merge_curves=True) → NormalizeWinding → NormalizeSubpathStartPoints → NormalizeSubpathOrder` 及 UPM 坐标缩放；解码后按 `END`/`PAD` 规则终止并逆变换回 `1000 UPM` Y-up **Canonical Glyph**。
- `FlowVecFont-STR/XL` 移出默认范围（见 Out of Scope）：checkpoint 中 `character_embedding` 为 `num_characters=108,651`，但仓库与权重内均无 `Unicode codepoint → character_idx` 映射表。
- **Style Reference** 从合格 **Sample Glyph** 中确定性检索，依据 **GlyphWiki KAGE 递归部件树与 `200×200` 放置框（`99:...` 记录）、共享根部件、空间布局类型及笔画数/密度** 的接近程度。相同输入必须得到相同排序。
- 合格 **Style Reference** 少于 4 个时，在生成前终止并说明缺口，不以重复样本掩盖素材不足。
- 4 个 **Content Reference** 的标准来源为 `Noto Serif SC`、`Noto Sans SC`、`kangxi-1716` 和 Rust KAGE+GlyphWiki 渲染轮廓（均经 `llmfont-core` 只读加载）。
- 某来源缺少目标字时，按 `Noto Serif SC`、KAGE 渲染轮廓、`Noto Sans SC`、`kangxi-1716` 的顺序，以首个可用来源补足空槽，并将替代情况写入 provenance。
- KAGE 轮廓仅用作条件输入或结构依据，不得直接进入最终字体。
- `FontDiffuser` 仅在启用 Cargo feature 且用户显式选择时可用。其 96×96 栅格输出必须经过矢量化和同一 **Quality Gate**。
- `CompVecFont` 只提供部件拆分与重组的设计思路，不导入或分发其权重。

### 7. FlowVecFont 序列扩展

基线 FVF-VAE 使用 `max_len=256`、`num_latent_tokens=32`、`latent_dim=16`，`max_position_embeddings = 32 + max_len`，全层 full attention，RoPE 的 `rope_theta=10000.0`。注意：RoPE 可按公式外推新位置，风险在于**训练分布偏移与泛化退化**（而非存在未训练的独立位置权重）。扩展 full attention 矩阵规模相对 `256`（seq len `288`）约为：`512`（`544`）`3.57×`、`1024`（`1056`）`13.44×`（仅二次项理论值）。

扩展分三阶段进行：

1. **Stage 1（超限判定与拓扑保持压缩）**：严格区分三类事件——(a) 已知输入轮廓在**任何截断前**的原始 token 长度（含路径命令与 `END`）；(b) **Style Reference** / **Content Reference** 超限；(c) 生成输出缺少合法 `END`、子路径未闭合或含非法命令（直接判失败）。分别统计输入超限率、压缩后超限率与生成截断失败率。拓扑保持压缩仅允许合并/重拟合相邻曲线，必须保留闭合路径、孔洞、连通分量和重要角点，并限定最大几何偏差；压缩失败则转入已验证的长模型或部件路径。
2. **Stage 2（Rust+MLX 微调与兼容性门禁）**：根据 Stage 1 结果选择 `512` 和/或 `1024`，使用 `kangxi-1716` 与开源 CJK 矢量数据微调 FVF-VAE。每个候选长 VAE 启用前必须通过三项验收：(1) 短序列重建回归；(2) 长序列重建误差、拓扑完整率与峰值内存；(3) **冻结 `FlowVecFont-REF/XL` Transformer 下的端到端生成回归**（固定条件与 seed）。未通过者不得进入生产生成，继续使用 `256` 与部件回退。
3. **Stage 3（部件回退）**：对仍超限且具备可靠 KAGE 组件分解的 **Han Character**，按递归组件拆分、分别生成后重组；无可靠分解的直接笔画字形进入笔刷回退。

- 禁止仅扩大 decoder `mask_tokens` 就启用更长序列。运行时必须校验权重元数据与 `max_len` 匹配。
- 微调检查点包含模型、AdamW 状态、步数、随机状态和数据版本。

### 8. MLX、权重读取与 safetensors 生命周期

- `llmfont-mlx` 以引用计数所有权封装数组与 stream，将 `mlx-c` 错误转换为 Rust 错误，`unsafe` 仅存在于 FFI 边界。
- **ZIP/ZIP64 + 被动 Pickle AST 读取器**（覆盖实际带 ZIP64 尾记录的 FVF `.ckpt` 与不同根目录布局的 `FontDiffuser` `.pth`）：校验归档条目边界，将 pickle 流被动解析为惰性 AST（绝不导入或执行 `GLOBAL`/`REDUCE`）。仅对 `state_dict` 强制执行张量/存储构造器白名单（如 `_rebuild_tensor_v2`、`FloatStorage`），校验 `storage` 引用、offset、shape、stride、整数溢出与字节范围；允许 `hyper_parameters` 中的基础字面量，忽略 `state_dict` 外无害的 PyTorch Lightning 训练循环元数据。明确支持的 dtype（FP32/FP16/BF16/整数）与 byteorder 策略；共享 storage 正确解析，非连续 stride 须正确物化为连续布局或明确拒绝；对元数据体积、递归深度、张量元素数和解压规模设置资源上限。
- **原生与转换后 `.safetensors`**：原生支持 `model.safetensors.index.json + weight_map` 多分片资产（如 `StarVector-8B` 的 4 个 BF16 分片），加载时校验分片完整性、tensor 名称、dtype、shape、offset 范围与地址对齐（不对齐时复制）。写出转换缓存时保证连续布局与合法 header padding，原子替换。多分片缓存键覆盖完整索引及全部关联文件的内容哈希。
- 大模型按阶段加载。`StarVector-8B`、FlowVecFont 与 VAE 微调默认不同时驻留内存。
- 阶段切换时先完成求值，再释放数组并清理 Metal 缓存。内存池上限可配置；内存不足时清理缓存、缩小批次并重试，最小批次仍失败则标为可恢复失败。

### 9. Structural Skeleton、固定版本引用与递归变体解析

- 一次性索引器将 GlyphWiki `dump_newest_only`（实际为 `name | related | data` KAGE 表，**不含 Unicode IDS 字符或部首列**）编译为包含递归依赖的紧凑 GBK 索引，不提交 Git。
- **区分两类结构数据**：必备的 KAGE **Structural Skeleton** 与 `99:sx:sy:x1:y1:x2:y2:component_name`（`200×200` 放置框 + 笔画原语）组件依赖，以及有明确来源时才选用的语义 IDS/部首数据。无可靠分解的纯笔画字形（如 `u6c38-g`）允许跳过部件重组，进入笔刷回退。
- **固定版本 `@<N>` 组件引用**：闭包中出现的 `<component>@<N>`（如 `u566c → u7b6e-j@2`）须从本地 `dump_all_versions` **精确补取所需条目**（不索引整份历史库），默认不得静默去掉 `@<N>` 篡改笔画依据；若缺失 `dump_all_versions` 或指定版本不存在，显式标记该字结构依据不可用。
- **KAGE 变换与递归安全**：固定支持的 KAGE 语法、stretch 与嵌套 `200×200` 坐标映射；使用带循环检测的递归/迭代展开，限制最大展开深度与规模。
- **变体解析顺序与全链路 `-j` 防护**：

| `--glyph-standard` | 优先级 |
|---|---|
| `gb` | `-g` → bare → `-t` → `-j` |
| `traditional` | `-t`/`-k` → bare → `-g` → `-j`（同级先 `-t` 后 `-k`） |

  1. 对**所有候选名称**（不仅是 bare，也包括可能整字指向 `-j` 的 `-k` 等，例如 `u6c38` → `u6c38-j` 与 `u6c38-k` → `u6c38-j`）执行整字别名链解析，以最终实际区域变体决定优先级，记录请求名、别名链和最终名。
  2. 展开 `99:...` 中的**未加后缀 bare Unicode 子部件 `uXXXX`** 时，同样应用当前 `--glyph-standard` 优先级（防止 `174` 个 GBK 字形通过子部件泄漏 `-j`），同时保留带显式后缀的专用部件名（如 `-01`、`-g`、`-t`、`-var-NNN`）。
  3. 区分整字等价别名与一般部件复用，不因某个汉字复用某一日文风格子部件就把整个汉字误归为 `-j`。
- 循环引用、缺失部件、缺失固定版本与无效 KAGE 数据在建索引时报告。
- 审核项（由 `llmfont-qa` 执行）包括笔画数、部件层级、包围盒比例，以及缺失、合并、断裂和离散碎片；行书等风格允许合理连笔，须结合部件、拓扑与同风格 **Sample Glyph** 统计特征判定。

### 10. 几何清理

`llmfont-pathops` 基于 `kurbo` 将 `RawOutline` 清理为满足不变量的 **Canonical Glyph**，依次执行：

1. 单调三次曲线拆分；
2. 扫描线求交（明确处理共线重叠区间、反向重合边、切点、同点多边与零长边）；
3. 平面图构建；
4. Non-Zero union（布尔运算期间保留输入 winding 语义，完成后统一方向）；
5. 水平与垂直极值点插入；
6. 轮廓方向校正（外 CW / 内 CCW）；
7. 受约束平滑与三次曲线重拟合（限定最大几何误差、保留尖角与微小字腔）。

**重拟合后必须再次验证**零自交、孔洞、方向和极值点；若重拟合重新引入错误，自动回退至最近的有效版本。数值退化时保留清理前信息并返回明确失败，由 **Quality Gate** 决定后续处理，不得输出部分结果。

### 11. Quality Gate、修复与反退化

- **Routine Glyph** 仅由 `llmfont-qa` 中的确定性几何规则与 **Structural Skeleton** 审核放行，绝不调用 Astra。
- 生成失败先在本地重试。**仅极端复杂度超限，或本地重试耗尽后的几何/拓扑失败**，才升级为 **Hard Glyph**。
- **Common Rule Fix 为操作者/开发工作流**（不做运行时自主规则合成）：`llmfont validate` 在小样本 **Contact Sheet** 上识别 `common_rule` 重复缺陷后，由操作者修改版本化配置或代码，借助内容寻址缓存自动只使受影响字形失效。
- **Common Rule Fix** 用尽后执行 **Local Glyph Repair**，顺序为：
  1. **受控条件重采样**（更换随机种子、调整 CFG `guidance_scale` / 步数、用 KAGE 或 `kangxi-1716` 强化 4 个 **Content Reference** 槽位，或切换次优 **Style Reference**）；
  2. 若存在可靠 KAGE 组件分解，使用风格一致部件重组；
  3. 按 **Style Reference** 校准的笔刷笔画合成（`BrushFallback` + `pathops`）。因全部 21,003 个 **Han Character** 均具备有效 KAGE 骨架，Step 3 保证产出几何合法的非空 **Canonical Glyph**。
- 每个 **Hard Glyph** 最多修复 3 轮。**候选比较采用字典序确定性规则**：`几何合法且非空 > 通过本地 Quality Gate > 确定性综合质量分（结构 + 形状）`；平分保留旧/既有版本。
- 3 轮后仍未通过本地审核时保留历史最佳有效版本并标为 `Unresolved`（不中断整库构建）。`Failed` 仅用于不可恢复的 I/O、资产缺失或内部不变量损坏。

### 12. Astra 边界

- 仅通过 `codex exec -m gpt-6.3-astra --output-schema <schema>` 调用（默认模型 ID `gpt-6.3-astra`，允许 `--astra-model` 显式覆盖有效模型 ID；严禁硬编码裸 `astra`）。
- 两条**互斥**用途（所有命令共享统一预算入口，包括 `validate`）：
  1. **Algorithmic Validation**：仅在**批量 Routine Glyph 放行之前**，对**预先选定、数量有界**的代表性验证样本渲染 **Contact Sheet**，输出仅用于驱动 **Common Rule Fix**；**已放行的 Routine Glyph 不得通过 `validate` 绕过门禁进入 Astra**。
  2. **Hard Glyph 诊断**：仅允许极端复杂度超限，或本地重试耗尽后的 **Hard Glyph**。
- `--offline` 禁止启动 `codex`。`--max-astra-calls` 是整个工作区运行的硬上限，恢复任务不重置已用次数。
- 每次启动 `codex` 前先在 SQLite 持久化预留预算事务；**崩溃后不返还已预留预算**。失败、超时和无效响应同样计为一次调用；已提交的诊断结果恢复时直接复用，调用中崩溃但未提交的项按本地降级/待审语义安全恢复。
- Astra 只返回诊断与建议，不直接写入轮廓。所有修复均由本地代码执行并重新经过 **Quality Gate**。

**Design-decision contract：Astra 响应的最小结构**

```text
{
  verdict: pass | defect,
  items: [{
    codepoint,
    defect_type,
    region?,
    severity,
    suggested_action: regenerate | reassemble | brush_fallback | common_rule
  }]
}
```

### 13. 状态机、缓存与恢复

**Design-decision contract：持久化阶段检查点状态机**

```text
Sample path:   Pending → SampleExtracted (Accepted | FallbackToMissing)
Missing path:  Pending → GeneratedAudited (Accepted | Hard)
Hard path:     Hard → Repaired(1..=3) → Accepted | Unresolved | Failed
Terminal:      Accepted | Unresolved | Failed
```

- 亚毫秒级的几何清理（`pathops`）在 `vec`/`gen` 内存中随产物一并完成，不再为 `Cleaned` 或 963 个 **Fallback Symbol** 单独落库微事务；**Fallback Symbol** 在 `compile` 阶段确定性物化。
- 所有源样本本身均不可用的字符从 Sample path 转入 Missing path 并保留失败记录；已确认 **Sample Glyph** 遇后续处理错误不静默降级。
- SQLite 保存检查点状态、输入哈希、产物引用、评分、provenance、错误和 Astra 预留/审计记录，大型产物存于内容寻址缓存。
- 缓存键由输入内容、上游产物、模型权重（多分片含索引与全部关联文件）、算法版本及相关配置的哈希组成。
- 产物先写临时文件再原子提交，随后更新状态事务。恢复时，未提交的进行中项目回到上一个稳定检查点（已预留的 Astra 预算不退还）。
- 更换 **Sample Image** 会使该字以及引用该 **Sample Glyph** 的生成结果失效。检索结果未变化的字形继续复用。
- 同一工作区只允许一个写进程，只读状态查询可并行进行。

### 14. Noto 资产、字体编译与反读验证

- **21,003 个 Han Character** 必须来自 **Sample Glyph** 或生成/修复路径，不得以 Noto 汉字轮廓静默填充。
- **Noto 资产预置（`llmfont prepare`）**：在线模式（或离线配合 `--assets-dir`）拉取、校验 SHA-256 并本地缓存固定版本与 OFL-1.1 许可声明的 Noto 字体包——含 `Noto Serif SC`、`Noto Sans SC`（源自 `notofonts/noto-cjk` / Google Fonts OFL）及配套 `Noto Serif` / `Noto Sans` / `Noto Sans Symbols`（源自 `https://github.com/notofonts/notofonts.github.io/tree/main/fonts`），覆盖全部 963/964 个 **Fallback Symbol**（ASCII、拉丁、希腊、西里尔、平/片假名、注音、CJK 标点、带圈字符、制表符等）。`prepare` 阶段实读 `cmap` 校验覆盖，缺任何必要符号即在计算前报错；明确 Serif/Sans 族与补充字体回退顺序、字重/基线/UPM/advance 匹配规则。
- 三次曲线通过 Rust 实现的 `cu2qu` 算法转换为二次曲线并量化为整数 `glyf` 坐标。
- **最终 `.ttf` 必须反读二进制文件校验**：
  - `glyf`：二次轮廓、int16 坐标、相对 cubic 最大误差界、CW/CCW 方向、零自交、孔洞完整、边界合法（空格允许合法空轮廓）；
  - `loca` / `head`：偏移递增、`indexToLocFormat` 一致、`1000 UPM`；
  - `maxp` / `hhea` / `hmtx` / `OS/2`：glyph 数、最大点数/轮廓数、advance、LSB 与声明度量一致；
  - `cmap`：Format 4 的 16 位子表长度合法且含终止段，Format 12 与 BMP 映射完全一致，全部 **Target Charset**（含 21,003 个 **Han Character** 与 **Fallback Symbol**）不落入 `.notdef`；
  - `name` / `post` 与全局表校验和、`head.checkSumAdjustment` 正确；
  - **Sample Glyph** 反读确认来源、拓扑与转换误差，未被生成结果替换。

### 15. CLI 契约

**Design-decision contract：**

| 命令 | 行为 |
|---|---|
| `llmfont prepare` | 拉取/校验并缓存固定版本 Noto 资产包与权重、转换 `.ckpt`/`.pth`、构建 GlyphWiki 闭包索引（支持 `--assets-dir` 离线预置） |
| `llmfont build` | 执行或恢复端到端流水线 |
| `llmfont status` | 显示进度、失败项与 Astra 预算 |
| `llmfont validate` | 在有界预选验证样本上生成 **Contact Sheet** 并执行 **Algorithmic Validation**（共享全局预算，禁止绕过扫 Routine Glyph） |
| `llmfont finetune-vae` | 执行或恢复 FVF-VAE 微调与冻结 Transformer 兼容性门禁 |
| `llmfont benchmark` | 执行矢量化、序列长度与固定划分 5 风格基准 |
| `llmfont compile` | 从已有 **Canonical Glyph** 与缓存 Noto 资产确定性物化 **Fallback Symbol** 并编译/反读校验 `.ttf` |

- 关键选项包括 `--glyph-standard gb|traditional`、`--offline`、`--max-astra-calls`、`--astra-model`（默认 `gpt-6.3-astra`）、`--vectorizer`、`--assets-dir`、`--seed`、`--chars` 和 `--from-stage`。
- `--glyph-standard` 在首次构建时必须指定，并固化于工作区配置。更改时使相关产物失效。
- `build` 默认恢复现有任务，不要求单独的恢复命令。
- `--offline` 同时禁止资产下载。缺少必要资产（含固定 Noto 包与 GlyphWiki 索引）时，在计算开始前报错。
- 退出码区分成功、带 `Unresolved` 字形完成、输入/配置错误和运行失败。
- 每次构建输出机器可读报告与简明终端摘要，包含覆盖率、来源统计、`-j` 回退记录、未解决字形、预算使用和资产许可。

## Testing Decisions

### 测试原则

- 测试验证外部可观察行为：输入、输出、状态、错误与几何结果，不断言私有函数调用或内部数据布局。
- 栅格与曲线结果使用有依据的容差，不要求逐字节相同。缓存键、状态转换、变体优先级和字符覆盖使用精确断言。
- 模型移植正确性与生成质量分别测试。数值一致不代表字形质量合格，反之亦然。
- 常规测试使用小型固定素材且不访问网络。完整权重、MLX 与全字库测试单独标记。
- 阈值先由基准确立，再作为版本化回归门槛。不得为通过测试而事后放宽。

### 测试接缝

优先使用以下三个高层接缝，不为每个内部步骤建立 mock：

1. **CLI 端到端接缝**：输入 **Sample Image**、manifest 与配置，检查 `.ttf`、报告、退出码和恢复行为。仅在 `codex` 进程边界使用替代程序。
2. **Canonical Glyph 接缝**：向矢量化、生成、清理或审核提供固定输入，检查渲染结果、拓扑、不变量与 provenance。
3. **MLX 数值接缝**：向 Rust MLX 模型提供固定张量，与预先记录的参考输出比较。参考数据生成不属于产品运行时。

### 模块覆盖矩阵

| Crate | 必须验证的行为 | 主要接缝 |
|---|---|---|
| `llmfont-core` | 度量、闭合、有限坐标、GBK/GB 18030-2022 **Target Charset** 精确集合、只读字体/SVG 加载、光栅化、序列化往返 | Canonical Glyph |
| `llmfont-img` | 五种格式、印章/界格/邻字去除、离散点画保留、排序与 manifest 覆盖（通过 `llmfont-vec` 端到端，或直接验证归一化光栅与排序） | Canonical Glyph（经 `llmfont-vec`） |
| `llmfont-mlx` | 前向数值一致性、梯度、AdamW、ZIP64 + 被动 pickle AST（Lightning 元数据、恶意 opcode、越界、溢出、共享/非连续 storage）、多分片 safetensors 校验与资源释放 | MLX 数值 |
| `llmfont-vec` | 两条路径的 SVG 子集语义、孔洞、节点数、无效候选剔除、hybrid 失败回退与次优样本切换 | Canonical Glyph |
| `llmfont-gen` | 参考选择确定性、槽位补足、`Canonical Glyph ↔ FVF-VAE` 双向固定样本（直线/三次曲线/孔洞/离散笔画）、三类截断统计、冻结 Transformer 兼容性门禁 | Canonical Glyph / MLX 数值 |
| `llmfont-kage` | 两种变体顺序、全链路别名链（含 `-k → -j`）、未加后缀子部件递归变体、`@<N>` 固定版本补取与缺失标记、嵌套 stretch、循环检测 | Canonical Glyph |
| `llmfont-pathops` | 自交、共线重叠区间、反向重合边、切点、同点多边、零长边、嵌套孔洞、微小字腔、重拟合后自交回退与极值点 | Canonical Glyph |
| `llmfont-ttf` | **Fallback Symbol** 全覆盖、空格步进、`cu2qu` 与 int16 量化后反读校验、`cmap` Format 4 长度合法性与 Format 12 一致性、**Sample Glyph** 保留校验 | CLI 端到端 |
| `llmfont-qa` | **Routine Glyph** 零调用、不得通过 `validate` 绕过扫 **Routine Glyph**、CLI 参数断言不含裸 `astra`、硬预算预留不退还、3 轮上限与字典序反退化 | CLI 端到端 |
| `llmfont-cli` | 暂停、固定输入与记录响应下的恢复等价性、调用中崩溃预算安全、局部重跑、多分片缓存失效、写锁、离线完成和退出码 | CLI 端到端 |

### 关键验收场景

- 在未安装 `codex` 的环境中，使用 `prepare --assets-dir` 预置资产后以 `--offline` 从 **Sample Image** 完成 `.ttf` 构建。
- CLI 契约测试断言 `codex exec` 默认传递 `-m gpt-6.3-astra`（或显式 `--astra-model`），绝不传递裸 `-m astra`。
- 在任一稳定检查点强制终止并重启（固定模型输入、seed 与已记录外部响应），已提交产物不重算，最终字形与连续运行等价；在 `codex` 调用中崩溃时，已预留预算不退还且已提交诊断被复用。
- 替换一张样本后，只有该字及其下游依赖重新计算；已放行的 **Routine Glyph** 无法经 `validate` 绕过进入 Astra。
- 替代 `codex` 程序依次返回成功、超时、非零退出和无效 JSON，预算均准确累计。
- 修复后按字典序比较若得分下降或平分，最终字体仍保留历史最佳/既有版本；3 轮后无更好结果仍由 `BrushFallback` 输出合法 `Unresolved` 字形。
- 默认构建的依赖、命令和产物中均不包含 `FontDiffuser` 或 `FlowVecFont-STR/XL`。
- 反读最终 `.ttf`，验证 `cmap` 精确匹配版本化 **Target Charset**（21,003 个 **Han Character** + 963/964 个 **Fallback Symbol**），并确认 **Sample Glyph** 轮廓未遭替换。

### Prior art 与基准

- **`kangxi-1716` PNG/SVG ground truth**：用于矢量化、复杂轮廓清理和序列长度评测。既有源分辨率 trace 基线的 IoU median 约为 0.960，min 约为 0.932，其中 14 个字形低于 0.94。这些数值是数据集基线（且其 SVG 来自描摹并披露了残余划痕），不是 LLMFont 的性能承诺；评测须同时报告对原始 PNG 与既有 SVG 的误差。
- **5 风格 held-out benchmark**：覆盖宋体、楷书、行书、隶书和魏碑。宋体使用 `kangxi-1716` 或开源 Serif 的 held-out 样本，其余风格使用随附书法数据集。在版本化基准配置中固定随机种子划分（每风格确定 `N_style` 输入样本与互斥的 `N_eval` held-out 评估字），分别报告逐风格误报、漏报与失败率，避免总体均值掩盖失败风格。
- **数据隔离**：held-out 字符不得作为 **Style Reference**，也不得进入 VAE 微调。以 `kangxi-1716` 为目标时，还须从 **Content Reference** 中排除其目标字形，以免泄漏答案。
- **CoreText 渲染冒烟测试**：加载产物，直接从目标字体对象查询 glyph ID 并验证实际渲染字体来源（防止系统字体回退掩盖缺字），覆盖真实样本字、生成字、复杂字、Plane-2 汉字、ASCII、空格、标点与假名。

## Out of Scope

- 整页古籍版面分析、自动切字、OCR 或自动识别 **Sample Image** 的字符身份。
- GBK 之外的完整字符集交付，包括完整 CJK 扩展区。
- 可变字体、多字重字体家族、彩色字体、位图字体与 `.otf`/CFF 输出。
- 字距调整、连字、上下文替换、竖排替换等高级 OpenType 排版特性。
- 人工 TrueType hinting 指令编写。
- 图形界面、Web 服务、云端推理、多机训练或多用户协作。
- 非 Apple Silicon 平台的流水线运行支持。生成的 `.ttf` 仍须跨平台可用。
- 从零训练 FlowVecFont Transformer 或 `StarVector-8B`。
- 对 **Routine Glyph** 进行 Astra 检查，或对全字库进行视觉模型扫描。
- 在默认构建中使用或分发 `FontDiffuser`，以及导入 `CompVecFont` 权重。
- `FlowVecFont-STR/XL`（权重与仓库均缺失 `108,651` 项 `Unicode codepoint → character_idx` 映射表；仅在外部显式提供与 Google Fonts `47d54ca1` 匹配的校验映射表时才可作为研究项评估，缺失时禁用）。
- 在离线运行中自动构建全站历史版本 GlyphWiki 数据库（仅按需补取闭包引用的 `@<N>` 条目）。
- 通用插件系统、远程任务队列或面向假想后端的抽象层。
- 判定用户对 **Sample Image** 的权利，或替代正式法律审查。

## Further Notes

### 元数据

- **Status**: `ready-for-agent`
- **Triage label**: `ready-for-agent`
- **发布位置**：本地 `docs/spec/llmfont-spec.md`
- **约束来源**：`GLOSSARY.md`、ADR-0001 至 ADR-0005

### 许可矩阵

| 资产 | 已确认许可或条件 | 使用边界 |
|---|---|---|
| `mlx-c 0.8.0` / MLX 0.33.0 | MIT | 默认运行时依赖 |
| `FlowVecFont-REF/XL` | MIT | 默认生成器 |
| `FlowVecFont-STR/XL` | MIT | 移出当前交付范围（缺少 `character_idx` 映射表） |
| `StarVector-8B` | Apache-2.0 | Path A 矢量化（4 个 BF16 `.safetensors` 分片） |
| GlyphWiki `dump_newest_only` / 按需 `dump_all_versions` | GlyphWiki license，允许自由及商业使用，无担保 | 本地结构索引与 `@<N>` 固定版本补取 |
| Noto Fonts（`noto-cjk` / `notofonts.github.io`） | OFL-1.1（`prepare` 固化版本、SHA-256 与声明） | `Content Reference` 与 **Fallback Symbol** |
| `kangxi-1716` | 新贡献（字体、SVG、字形库）：SIL Open Font License 1.1（无 Reserved Font Names）；工具代码：MIT；原书与数字复制件：公有领域 | `Content Reference`、基准与 VAE 微调（保留 OFL/来源声明） |
| 随附书法数据集 | 本规范输入未提供许可 | 分发数据或衍生权重前须核实 |
| `FontDiffuser` | 仅限非商业研究 | opt-in Cargo feature，默认排除 |
| `CompVecFont` | 不导入资产 | 仅参考设计思路 |

### 已核实事实

- **`FlowVecFont-REF/XL`**：688M 参数，其中包含冻结的 14M FVF-VAE。Transformer 为 28 层、`d_model=1152`、16 heads、`dim_feedforward=4608`，在 Google Fonts 上训练 1M steps；调度器 `FlowMatchEulerDiscreteScheduler`（`num_train_timesteps=1000`，默认 `32` 步，`guidance_scale=3.0`）；`.ckpt` 含 ZIP64 尾记录与 PyTorch Lightning 训练元数据。
- **`FlowVecFont-STR/XL`**：813M 参数（含 14M FVF-VAE），`character_embedding` 为 `num_characters=108,651`，无本地码位映射表。
- **FVF-VAE**：ModernBERT encoder/decoder（`d_model=192`、`nhead=3`、`dim_feedforward=768`、`num_layers=12`、`max_len=256`、`num_latent_tokens=32`、`latent_dim=16`、`rope_theta=10000.0`），7 类 `ElementType` token（`END`/`PAD`/`MOVE_TO`/`LINE_TO`/`QUAD_TO`/`CURVE_TO`/`CLOSE`）与 6 维坐标输出，对齐 `torchfont 0.13.13`。
- **`StarVector-8B`**：`config.json` `vocab_size=49152`，实际 `safetensors` `embed_tokens.weight` 为 `[49157, 4608]`（BF16，含 5 个 SVG 特殊 token），4 个分片 + `model.safetensors.index.json`；`hidden_size=4608`、32 层、36 attention heads、4 KV heads、`image_size=384`、`max_length_train=16000`。
- **`kangxi-1716`**：47,043 条记录、46,960 个唯一字符、83 张重复图像、539 张部首标题图像，度量为 `1000 UPM`、`ascender=880`、`descender=-120`、`advance=1000`。
- **GlyphWiki `dump_newest_only`**：约 303.6 MB，格式 `name | related | data`（无 Unicode IDS 字符），含 `@<N>` 固定版本组件引用与 `174` 个经 bare 子部件泄漏 `-j` 的 GBK 字形；`dump_all_versions` 约 958 MB 用于按需精确补取。
- **ADR 说明补正**：ADR-0001 中被动 pickle AST 解析用于**显著降低**而非绝对消除反序列化风险；ADR-0002 的 “GlyphWiki IDS” 实际以 KAGE `99:...` 递归组件树落地；ADR-0004 模型 ID 已更正为 `gpt-6.3-astra`。

### 基准决定的开放项

以下事项不阻碍实现，须由基准结果关闭，并将结论写入版本化配置（基准完成前不启用缺乏可靠阈值的自动判定）：

| 决策 | 所需证据 | 决定前的行为 |
|---|---|---|
| 双矢量化的默认选择与升级阈值 | `kangxi-1716`（对原始 PNG 与既有 SVG）IoU、拓扑正确性、节点数、失败率与耗时 | 使用 `hybrid`，几何路径优先 |
| FVF-VAE 采用 `512` 还是 `1024` | Stage 1 压缩前后的三类截断率、形状误差与峰值内存 | 使用 `256`，超限字走部件/笔刷路径 |
| 扩展 VAE 是否可用于生成 | 短/长序列重建 + 冻结 `FlowVecFont-REF/XL` Transformer 端到端回归 | 不启用扩展权重 |
| **Hard Glyph** 复杂度阈值 | 5 风格固定划分上的误报率与漏报率 | 仅对本地重试耗尽项或显式保守阈值升级 |
| 各风格的本地审核阈值 | held-out 样本的缺陷检出与误报 | 异常项进入本地重试 |

### 主要风险

- FlowVecFont 在 Google Fonts 上训练，对古代书法的泛化能力尚未验证，应尽早执行 5 风格基准。
- 合理的连笔、异体与残损可能被误认为结构缺陷，因此审核须结合风格证据，且不得据此改写 **Sample Glyph**。
- 延长 VAE 序列可能改变 latent 分布，重建改善不等于生成改善。

### Anti-over-engineering 原则

- 先打通默认路径的端到端流程，再优化单个阶段。
- 只为已确定的两种矢量化路径和现有生成选项建立必要接口。
- 用 SQLite 与本地内容寻址缓存满足恢复需求，不引入额外服务。
- 仅在输入、FFI、权重文件、外部进程和字体输出等真实边界执行严格校验。
- 没有基准证据时不增加模型、规则层级或配置项。
