# BM25算法Ascend950PR支持技术方案设计(RFC)

**状态 (Status):** Draft
**作者 (Authors):** whxxkkk
**创建日期 (Created):** 2026-11-10
**更新日期 (Updated):** 2026-12-04
**相关 Issue/PR:** [Issue #208](https://gitcode.com/Ascend/IndexSDK/issues/208)

---

# 1. 概述

## 1.1 简介

BM25 用于知识库、文档库等场景的关键词检索。它根据查询词在文档中的出现次数、词在整个文档库中的稀有程度和文档长度计算相关性分数。倒排索引按词记录命中的文档和词频，检索时可直接定位查询词对应的记录。

本提案在 IndexSDK 中提供 Ascend950PR 单卡 BM25 检索。调用方可提供预构建的倒排索引，也可提交 UTF-8 原文建立托管索引，由 SDK 管理分词、批量写入、持久化和重启恢复。两种索引均通过 C++ 接口执行批量查询，返回每条查询的 Top-K 文档 ID 与 FP32 分数。

## 1.2 动机

知识库和文档搜索通常只需要返回最相关的几篇。一次查询包含多个词，或同时提交多条查询时，检索需要读取多份倒排列表、为命中的文档累加分数，再选出排名靠前的结果。

针对同一文档库上的重复查询，方案在初始化时将倒排数据上传到设备。托管语料持续写入时，以分段保存已提交的数据，避免每批重建和上传全库。每批查询在设备侧完成评分和候选归并，只把最终 Top-K 回传给调用方。

## 1.3 目标

- 支持预构建倒排索引的初始化与批量检索，以及原文托管索引的批量新增、持久化和恢复。
- 返回精确 Top-K，分数降序排列，同分时按内部文档位置升序。
- 在 Ascend950PR 单卡验证批量检索的精度与时延，验收条件见[第 2.2 节](#22-性能需求)。

# 2. 用例分析

## 2.1 功能需求

| 项目 | 支持范围 |
| --- | --- |
| 数据预处理 | SDK 工具在 CPU 上从原文、词数组或词 ID 构建倒排索引。语料和查询使用同一词表。 |
| 索引初始化 | 支持校验并装载预构建 CSR，也支持从带文档 ID 的 UTF-8 原文或文件列表建立托管索引。 |
| 索引更新与恢复 | 托管索引以批次为单位提交，成功后整批可查。索引目录持久化快照和批次，重启时恢复已提交语料。 |
| 查询入口 | `Search` 接收词 ID，托管索引还提供 `SearchText` 和 `EncodeQueries`。 |
| 查询批大小 `queryCount` | 1–10,000，默认 8。 |
| 整批词容量 `maxQueryWords` | 默认 24。编码后的每条查询最多 64 个词 ID，重复词计入容量。`Search` 输入的词表外 ID 也计入容量。 |
| 返回数量 `topK` | 1–32，且不超过文档数，默认 10。 |

以 `N`、`V`、`M` 分别表示文档数、词表大小和倒排条目数，三者均至少为 1。同一词的倒排文档 ID 严格递增。输入字段见[倒排索引结构体](#倒排索引结构体)，容量约束见[API 参考](../../zh/api/08_sparse_retrieval/01_AscendIndexBm25.md#ascendindexbm25)。

每个检索对象使用固定的设备批大小、整批词容量和 Top-K。`Search` 使用固定批大小，`SearchText` 可接收不超过该批大小的非空文本查询批次。两种查询入口均支持单条空查询，重复词按出现次数计分，词表外的词贡献零分。

## 2.2 性能需求

### 精度验收标准

| 场景 | 通过条件 |
| --- | --- |
| 设备示例基线 | 使用 `TestAscendIndexBm25` 内置的索引和查询。每条查询的 Top-3 文档 ID 和顺序与示例预设结果一致，分数绝对误差 ≤ `2e-6`。 |
| 冻结 A/B 查询 | 对照输入包内的参考结果，逐条核对 Top-K 文档 ID 和顺序。参考分数为 `s_ref` 时，分数绝对误差 ≤ `1e-6 + 2e-6 × abs(s_ref)`。同一批查询重复执行，结果逐位一致。 |
| 真实数据集全量质量回归 | 使用 SDK 检索 SciFact、TREC-COVID 和 MS MARCO Passage 的冻结语料，覆盖全部有相关性标注的测试查询。逐条比较 Top-10 文档 ID、顺序和 FP32 分数位，并用相同标注复算 nDCG@10、Recall@10、MRR@10。上述结果须与全量回归基线一致。 |
| 批次可见性与全库评分 | 分别查询主库已有词和写入批次带来的词。批次提交后，与同一完整语料一次建库的 Top-K 文档 ID、顺序和分数对照，同时比对原文查询和编码后的 `Search`。 |
| 恢复与重试 | 在独立进程验证快照和批次回放，幂等重试保持词 ID 和检索结果一致。检查损坏的提交记录及快照、批次前缀不匹配时的错误。 |
| 后台合入 | 合入期间使用已提交视图检索。快照切换后保留在构建期间提交的批次，构建、自检或发布失败时原视图继续可查。 |

全量回归基线来自原验收工程中已通过验收的独立 BM25 实现（`split`），由该实现在 Ascend950PR 上运行并归档。SDK 使用同一份冻结索引、查询和文档 ID 映射，与归档结果逐条对照，核验检索精度及质量指标。

### 性能验收标准

| 项目 | 验收口径 |
| --- | --- |
| 测试配置 | Ascend950PR 单卡，使用已安装的 IndexSDK。分别使用 SciFact、TREC-COVID 和 MS MARCO Passage 的固定语料与查询进行性能测试。每个数据集使用 A、B 两批自然查询，每批 8 条，每条返回 Top-10。三套数据分别与同机运行的原版 BM25S 比较，A、B 各自判定是否通过。 |
| 对照基线 | 在同一台测试机上运行原版 BM25S，使用其原生 Numba 检索实现。每轮绑定同一组 CPU 核，分别测量 1、8、32 个查询 worker 的配置。中位时延和 P95 各取三种配置中的最低值。BM25S 版本随复测报告记录。 |
| 采样方法 | 测 6 轮。每轮每批预热 5 次，计时 30 次。时延单位为 ms/批。 |
| 计时范围 | SDK 从调用 `Search` 开始，BM25S 从调用其批量检索接口开始，均计时到 CPU 获得文档 ID 和分数。模型生成、索引构造、预热、正确性检查和资源释放在计时范围外。 |
| **中位时延通过条件** | **A、B 分别判定。SDK 每轮中位时延均严格低于同轮 BM25S 基线，两批都须达到 6/6。** |
| **P95 通过条件** | **A、B 分别判定。SDK 的六轮 P95 中位数严格低于 BM25S 基线的六轮 P95 中位数，两批均须通过。** |

# 3. 方案设计

## 3.1 总体方案

### BM25 评分公式

对文档 `d`，将查询中的各词项按出现顺序做 FP32 累加，其中 `tf(t,d)` 为词频，`idf(t)` 为逆文档频率，`norm(d)` 为文档长度归一化项。

```text
score(q,d) = Σ(t ∈ q) [idf(t) × (tf(t,d) × 2.2) / (tf(t,d) + norm(d))]
norm(d)    = 1.2 × (1 − 0.75 + 0.75 × len(d) / avgdl)
idf(t)     = log(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
```

`len(d)` 为分词后的文档长度，`avgdl` 为全库平均长度，`N` 为文档数，`df(t)` 为包含该词的文档数。上式的 `norm` 和 `idf` 由 SDK 建库工具或托管索引预计算。直接传入倒排索引时，设备使用调用方提供的 FP32 权重。托管索引在每次新增提交后使用同一份全库统计为主库和增量评分。

### 技术架构

```text
调用方
├─ 预构建索引：CPU 预处理工具生成倒排数组、词表和文档 ID 对照表
└─ 托管索引：提供 UTF-8 原文或文件列表，或打开已有索引目录
    ↓
Host 公开层  faiss::ascend::AscendIndexBm25
├─ Search / GetLastError
└─ 托管索引操作：Add / EncodeQueries / SearchText
    ↓
Host 实现层
├─ AscendIndexBm25Impl：校验和装载 CSR，匹配离线 OM 句柄
└─ ManagedIndex：维护词表、主库与增量视图，管理快照和批次日志
   └─ ManagedSearch：上传分段并准备 ACLNN 执行器
    ↓
Ascend950PR 算子层
├─ Bm25FusedScoreTopK：分组评分并筛选组内 Top-K
├─ Bm25TopKMerge：合并同一分段内的各组候选
└─ Bm25MergeSections：归并托管索引主库和增量的候选
```

`bm25_prepare_dataset.py` 支持从原文或词数组建库并编码查询。应用已有词 ID 时，可使用 `bm25_build_index.py` 构建同样的倒排数组。预构建索引通过 ACL 单算子接口执行离线 OM，托管索引通过 ACLNN 调用 `mxIndex` 算子包中的预编译算子。

### 核心流程

```text
初始化  AscendIndexBm25 构造
├─ 使用调用方激活的 context，准备设备执行资源
├─ 预构建索引：校验 CSR → 生成分组目录并上传 → 匹配 OM → 自检
└─ 托管索引：读取原文或恢复快照及已提交批次 → 校验容量
   └─ 上传主库与增量 → 构建并自检设备视图 → 建库时保存初始快照

检索  Search / SearchText
├─ 校验词 ID 并打包，原文查询先按已提交词表编码，再补齐固定批大小
├─ 预构建索引：执行离线评分和多级候选归并
├─ 托管索引：使用同一视图的全库权重，对主库及增量分别评分并归并
└─ 同步并校验 Top-K，托管索引将内部位置映射为原始文档 ID

提交  Add
└─ 校验批次及容量 → 构建和上传增量 → 准备并自检候选视图
   → 持久化批次 → 切换生效视图

释放  AscendIndexBm25 析构
└─ 托管索引等待后台任务退出 → 同步专用 stream
   → 按依赖释放执行器或 OM 句柄、内存及 stream
```

预构建索引部署时，调用方一同保存倒排数组、词表、文档 ID 对照表和配套 OM。重启后可从文件重建 `Index`，重新上传并匹配设备资源。托管索引从最新快照恢复主库，校验并按文档位置回放之后的已提交批次，恢复全库统计而无需重新分词。

## 3.2 技术选型

采用 Ascend C 的分组评分与多级 Top-K 合并。每组覆盖最多 8,192 篇文档。评分算子以查询和文档组为并行任务，直接输出组内 Top-K。合并算子每级最多归并 32 份有序列表。

各组、各级及各分段使用相同的排序规则，按分数降序、同分按内部文档位置升序。全库前 K 名必然属于各自分组和分段的前 K 名。分段归并将各段文档位置转换为全库位置，并排除填充文档。

## 3.3 功能与性能设计

### 功能实现与优化

- **倒排访问**。Host 为每个词建立分组目录，评分时直接定位该词在当前文档组内的倒排记录。
- **评分融合**。在同一个算子中累加查询词的 BM25 分数并选出组内 Top-K。每次词出现的贡献为 `idf × (tf × 2.2) / (tf + norm)`。
- **执行开销**。预构建索引复用 OM 句柄与查询缓冲区。托管索引复用已有分段的设备倒排数据，为新视图生成全库 FP32 IDF 和归一化项并准备执行器。各分段按自身词表范围读取倒排条目，中间候选留在设备侧。
- **持久化与视图发布**。快照保存格式版本、配置、倒排数组、词表、原始文档 ID、正文、文档长度和校验值。批次记录文档、词数据及提交前的语料前缀指纹。待发布视图通过设备自检后，SDK 同步批次文件并持久化目录，再切换整批可见的语料及设备视图。恢复时只读取已提交批次，校验连续性、校验值和前缀指纹。未提交的临时文件不参与回放。
- **后台合入**。增量达到 `compactionThreshold` 时，使用已提交语料构建并自检新主库。发布前补齐构建期间提交的增量，保留对应日志。快照发布后切换视图。合入期间查询使用已提交视图，发布失败时该视图继续可用。

### 原版 BM25S 配对复测

2026-11-16 在 Ascend950PR 单卡上使用已安装的 IndexSDK 完成六组冻结 A/B 查询的配对复测。SDK 侧以公开接口 `AscendIndexBm25::Search` 为计时入口。表中时延单位为 ms/批，中位时延和 P95 均取各指标六轮结果的中位数。原版 BM25S 保留自身的同分排序。中位时延比为 BM25S 中位时延除以 SDK 中位时延。

| 数据组 | 查询 | SDK 中位时延 | SDK P95 | BM25S 中位时延 | BM25S P95 | SDK 中位时延胜出轮次 | BM25S/SDK 中位时延比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 篇 | A | 0.027619 | 0.038042 | 0.080351 | 0.095533 | 6/6 | 2.91 |
| 8,192 篇 | B | 0.028663 | 0.034081 | 0.080007 | 0.095959 | 6/6 | 2.79 |
| 65,536 篇 | A | 0.040686 | 0.049450 | 0.217486 | 0.247236 | 6/6 | 5.35 |
| 65,536 篇 | B | 0.041004 | 0.046575 | 0.215320 | 0.241431 | 6/6 | 5.25 |
| 1,000 万篇 | A | 1.740047 | 1.756420 | 59.211148 | 94.495713 | 6/6 | 34.03 |
| 1,000 万篇 | B | 1.725213 | 1.743796 | 60.506355 | 94.726649 | 6/6 | 35.07 |
| SciFact | A | 0.062421 | 0.067997 | 0.116442 | 0.124762 | 6/6 | 1.87 |
| SciFact | B | 0.048989 | 0.051271 | 0.104444 | 0.114652 | 6/6 | 2.13 |
| TREC-COVID | A | 0.172258 | 0.178277 | 0.390058 | 0.480345 | 6/6 | 2.26 |
| TREC-COVID | B | 0.141230 | 0.145213 | 0.354279 | 0.421547 | 6/6 | 2.51 |
| MS MARCO | A | 1.940283 | 1.970696 | 43.192056 | 61.286511 | 6/6 | 22.26 |
| MS MARCO | B | 2.112301 | 2.138593 | 40.392787 | 64.235384 | 6/6 | 19.12 |

性能验收场景的 A、B 两批均满足第 2.2 节的中位时延和 P95 门槛。六组数据的 12 个场景均完成冻结查询的分数和排名核对。真实数据集全量查询质量按第 2.2 节独立验收。

### 影响范围

交付 BM25 公开接口、Host 检索及托管索引实现、分组评分与合并所需的 Ascend C 算子、CPU 预处理及 OM 生成工具、定向测试和设备示例。

## 3.4 安全隐私与DFX设计

| 项目 | 设计 |
| --- | --- |
| 安全隐私 | 文本在 CPU 侧处理。托管索引将正文和文档 ID 映射保存在调用方指定的目录，应用负责该目录的访问权限与备份。 |
| 兼容性 | BM25 公开头与 `libascendfaiss.so` 随 Host SDK 交付，设备算子随 mxIndex 算子包交付。Ascend950PR 安装选项为 `--platform=Ascend950PR`。 |
| 可维护性 | 公开接口、Host 资源管理和设备算子分别维护。错误详情包含 SDK 错误码、原始 ACL 错误码及消息。 |
| 可测试性 | 模拟 ACL 用例覆盖构造失败、故障注入和资源释放。Ascend950PR 设备回归核对分叶边界、多级合并、分数及排名、非法查询恢复和 OM 匹配。批次可见性、恢复和后台合入与检索正确性一并验收。 |
| 可靠性 | 校验索引、查询和设备结果。设备执行故障后停止复用发生故障的检索视图。托管索引由单个对象独占持久化目录。写入结果无法确认时保留已生效的查询视图，并要求重开目录后再继续写入。析构先同步专用 stream，再按依赖顺序释放资源，无法安全释放时记录错误并保留剩余资源。 |

## 3.5 编程与调用设计

### 3.5.1 编程模型基本设计

- 构造、写入、检索及析构时，调用线程应保持绑定的 ACL context 有效且已激活。SDK 管理检索专用 stream，调用方继续管理自己的 context 和 stream。
- 进程在首次初始化离线算子前通过 `MX_INDEX_MODELPATH` 配置完整的 OM 目录。默认使用当前工作目录下的 `modelpath`。模型由张量规格和算子属性共同匹配。托管索引从 `ASCEND_CUSTOM_OPP_PATH` 或 `ASCEND_OPP_PATH` 查找配套 `mxIndex` 算子包的 ACLNN 接口，在构建视图时按实际分段准备执行器。

### 3.5.2 接口定义与设计

#### 倒排索引结构体

`::ascend::bm25::Index` 保存 CPU 侧已建好的底库。调用方读取预处理生成的五个二进制文件，按下表组装此结构体。[CPU 数据预处理说明](../../zh/05_user_guide.md#section_bm25_preprocessing)

```cpp
struct Index
{
    std::vector<int64_t> offsets;
    std::vector<int32_t> docs;
    std::vector<float> tf, norm, idf;
    Index(std::vector<int64_t> termOffsets, std::vector<int32_t> postingIds, std::vector<float> termFrequencies,
          std::vector<float> documentNorms, std::vector<float> inverseFrequencies);
};
```

令 `N = norm.size()`、`V = idf.size()`、`M = docs.size()`，分别表示文档数、词表大小和倒排记录数。

| 字段 | C++ 类型 | 用途 | 默认值 | 长度 | 合法范围与约束 | 预处理文件（小端） |
| --- | --- | --- | --- | --- | --- | --- |
| `offsets` | `std::vector<int64_t>`（INT64） | 词 ID 为 t 的倒排区间是 `[offsets[t], offsets[t + 1])` | 由调用方提供 | `V + 1` | 各项在 `[0, M]` 内，首项为 0，末项为 M，单调不减。相邻偏移相等表示该词无倒排记录 | `term_offsets.bin` |
| `docs` | `std::vector<int32_t>`（INT32） | 每条倒排记录对应的内部文档 ID | 由调用方提供 | M | 取值为 `[0, N)`，同一词的倒排区间内严格递增 | `posting_doc_ids.bin` |
| `tf` | `std::vector<float>`（FP32） | 与 `docs` 逐项对应，表示词在对应文档中的出现次数 | 由调用方提供 | M | 取值为 `[1, 16777216]` 内的整数 | `posting_tf.bin` |
| `norm` | `std::vector<float>`（FP32） | 按内部文档 ID 存储预计算的文档长度归一化项 | 由调用方提供 | N | 各项为有限正数 | `doc_norm.bin` |
| `idf` | `std::vector<float>`（FP32） | 按词 ID 存储逆文档频率 | 由调用方提供 | V | 各项为有限非负数 | `idf.bin` |

单个词可以没有倒排记录。`Index` 本身允许 `M = 0`，创建检索对象时整个索引至少要有一条倒排记录。

#### 配置结构体

```cpp
struct Bm25Config
{
    int deviceId = 0;
    uint64_t queryCount = 8;
    uint64_t maxQueryWords = 24;
    uint64_t topK = 10;
    std::string vendorDirectory;
    aclrtContext context = nullptr;
    std::shared_ptr<::ascend::AscendResourcesProxy> resources;
    uint64_t maxDocuments = 65536;
    uint64_t maxVocabulary = 262144;
    uint64_t maxPostings = 8388608;
    uint64_t compactionThreshold = 4096;
};
```

| 字段 | C++ 类型 | 用途 | 默认值 | 长度或形状 | 合法范围与约束 |
| --- | --- | --- | --- | --- | --- |
| `deviceId` | `int` | 执行检索的设备 ID | `0` | 标量 | 非负，构造时须与调用线程当前设备及绑定 context 所属设备一致 |
| `queryCount` | `uint64_t` | 每批固定查询条数 Q，空查询也计入 | `8` | 标量 | `[1, 10000]`，每次 `Search` 恰好提交 Q 条查询 |
| `maxQueryWords` | `uint64_t` | 整批查询的词 ID 数上限 W | `24` | 标量 | `[0, 16777216]`。单条最多 64 词，重复词和词表外词均计入 W。`W = 0` 时只接收 Q 条空查询 |
| `topK` | `uint64_t` | 每条查询返回的文档数 K | `10` | 标量 | `[1, min(32, N)]`，`K > N` 时构造失败 |
| `vendorDirectory` | `std::string` | 兼容字段，OM 目录通过 `MX_INDEX_MODELPATH` 配置 | 空字符串 | 0 字节 | 只接受空字符串 |
| `context` | `aclrtContext` | 调用方拥有的 ACL context | `nullptr` | 单个句柄 | 为 `nullptr` 时构造函数读取当前 ACL context。绑定的 context 必须有效，且在构造、查询和析构的调用线程上激活 |
| `resources` | `std::shared_ptr<::ascend::AscendResourcesProxy>` | 可选的 SDK 资源代理 | 空共享指针 | 单个共享指针 | 可为空。提供代理时 SDK 保留共享引用，安全清理完成后释放。调用方保持绑定 context 有效 |
| `maxDocuments` | `uint64_t` | 托管索引的文档数上限 | `65536` | 标量 | `[topK, INT32_MAX]`，包含所有已提交文档 |
| `maxVocabulary` | `uint64_t` | 托管索引的词表大小上限 | `262144` | 标量 | `[1, INT32_MAX)` |
| `maxPostings` | `uint64_t` | 托管索引的倒排条目数上限 | `8388608` | 标量 | `[1, INT32_MAX]`，包含主库和已提交增量 |
| `compactionThreshold` | `uint64_t` | 触发后台合入的增量文档数 | `4096` | 标量 | `0` 表示禁用后台合入 |

两种索引的文档数、词表大小及倒排条目数均满足设备规格。创建对象时，`1 ≤ N ≤ INT32_MAX`、`1 ≤ M ≤ INT32_MAX`、`1 ≤ V < INT32_MAX`。每 8192 篇文档为一组，组数 `S = ceil(N / 8192)`，补齐后的文档数 `P = 8192 × S`。组合约束为 `S ≤ 65536`、`P ≤ INT32_MAX`、`Q × P ≤ INT32_MAX`。超过组合上限时构造失败。

预构建索引准备资源时通过 `aclrtGetMemInfo(ACL_HBM_MEM, ...)` 查询设备内存，要求返回的设备总内存大于 0，且索引、各级 Top-K 候选及查询缓冲区等所需的计划设备内存不超过当时空闲设备内存的 80%。托管索引在上传分段和准备视图时分别检查所需设备内存。写入、后台合入期间还需为并存的视图预留内存。

#### 查询、结果和错误详情

| 数据类型 | 字段或组成 | C++ 类型 | 用途 | 默认值 | 长度或形状 | 合法范围与约束 |
| --- | --- | --- | --- | --- | --- | --- |
| `Queries` | 每条查询的词 ID 数组 | `std::vector<std::vector<int32_t>>`（二维 INT32 数组，各行长度可不同） | 按查询顺序组织各条查询，每行保存该条查询的词 ID | 由调用方提供 | 外层恰好 Q 条，每条 0–64 个词 ID | 词 ID 取值为 `[0, INT32_MAX)`。ID 大于等于 V 时按词表外词处理。全批词 ID 数不超过 W，重复词和词表外词均计入。`W = 0` 时只接收 Q 条空查询 |
| 文本查询 | UTF-8 问题文本 | `std::vector<std::string>` | 用于托管索引的 `SearchText` 和 `EncodeQueries` | 由调用方提供 | 1–Q 条 | 编码过滤词表外的词，保留已知词的顺序和重复词。编码后每条最多 64 词，整批不超过 W |
| `Bm25SearchResult` | `scores` | `std::vector<float>`（FP32） | 按查询顺序展开的文档得分 | 空数组 | `Search` 成功时 `Q × K`，`SearchText` 成功时为实际输入条数乘 K | 各项为有限非负数 |
| `Bm25SearchResult` | `labels` | `std::vector<int64_t>`（INT64） | 与 `scores` 逐项对应的文档 ID | 空数组 | 与 `scores` 相同 | 预构建索引返回 `[0, N)` 的内部位置，可通过对照表回查原始 ID。托管索引直接返回应用提交的原始 ID |
| `ErrorInfo` | `aclCode` | `int64_t`（INT64） | 记录 ACL 原始返回码 | `0` | 标量 | 保存实际取得的 ACL 返回码，未取得时为 0 |
| `ErrorInfo` | `message` | `std::array<char, 1024>` | 记录错误消息 | 全部字节为 `'\0'` | 1024 字节 | 消息内容最多 1023 字节，以 `'\0'` 结尾 |

第 q 条查询的结果位于 `[q × K, (q + 1) × K)`。结果按分数降序排列，同分时按内部文档位置升序。托管索引的内部位置按首次提交顺序分配。`Search` 和 `SearchText` 成功时替换两个字段，失败时保留原结果。

#### 主要类接口

公开类为 `faiss::ascend::AscendIndexBm25`。

```cpp
AscendIndexBm25(const ::ascend::bm25::Index& index, const Bm25Config& config);
AscendIndexBm25(const std::vector<Bm25Document>& documents, const std::string& indexDirectory,
                const Bm25Config& config);
AscendIndexBm25(const Bm25FileCorpus& corpus, const std::string& indexDirectory, const Bm25Config& config);
explicit AscendIndexBm25(const std::string& indexDirectory);
AscendIndexBm25(const std::string& indexDirectory, const Bm25Config& config);
~AscendIndexBm25();
::ascend::APP_ERROR Add(const std::vector<Bm25Document>& documents);
::ascend::APP_ERROR EncodeQueries(const std::vector<std::string>& queries, ::bm25search::Queries& encoded);
::ascend::APP_ERROR SearchText(const std::vector<std::string>& queries, Bm25SearchResult& result);
::ascend::APP_ERROR Search(const ::bm25search::Queries& queries, Bm25SearchResult& result);
::ascend::bm25::ErrorInfo GetLastError() const;
```

索引模式由调用的构造函数决定。传入预构建的 `Index` 时使用只读模式，传入原文、文件列表或已有索引目录时使用托管模式。

| 构造方式 | 调用方已有的数据 | SDK 执行的操作 |
| --- | --- | --- |
| `AscendIndexBm25(index, config)` | 预构建的 CSR 倒排索引 `Index` | 重新校验并复制索引，按 `config` 装载到设备并自检。调用方用建库时的词表编码查询，再调用 `Search`。 |
| `AscendIndexBm25(documents, indexDirectory, config)` | 内存中的 `std::vector<Bm25Document>`，每项包含文档 ID 和 UTF-8 正文 | SDK 对原文分词，使用传入的配置建库并完成设备自检，在 `indexDirectory` 保存首次快照。 |
| `AscendIndexBm25(fileCorpus, indexDirectory, config)` | `Bm25FileCorpus` 文件列表，每项包含文档 ID 和原文路径 | SDK 逐个读取 UTF-8 正文，随后按内存原文的流程建库，在 `indexDirectory` 保存首次快照。 |
| `AscendIndexBm25(indexDirectory)` | 已保存的托管索引目录 | 使用快照保存的配置恢复索引，并回放快照之后已提交的批次。 |
| `AscendIndexBm25(indexDirectory, config)` | 已保存的托管索引目录和本次打开时使用的配置 | 读取快照并回放已提交批次，按传入的配置恢复。新快照发布前，新增文档仍须同时满足当前配置和快照保存的容量限制。 |

首次建库时，文档 ID 须为非负整数，`indexDirectory` 须无已有索引。文件列表中的路径用于读取原文，`indexDirectory` 用于保存并重新打开索引。托管索引可通过 `SearchText` 直接传入查询文本。构造失败抛出 `Bm25Exception`。

| 操作 | 行为 |
| --- | --- |
| `Add` | 提交一批文档，成功后整批可查。同 ID、同正文可幂等重试。同 ID 不同正文或超容量时整批报错。 |
| `EncodeQueries`、`SearchText` | 按同一已提交词表编码问题或检索。已分配的词 ID 在写入、合入和恢复后保持不变。 |
| `Search` | 提交固定批大小的词 ID 查询。成功时更新 `result`，失败时保留原结果。 |
| 析构 | 停止后台任务，同步 BM25 专用 stream，按依赖顺序释放对象持有的资源。 |
| `GetLastError` | 获取最近一次公开操作的错误详情。 |

#### 析构与资源生命周期

调用方先等待所有使用该对象的线程退出，再在绑定的 ACL context 有效且已激活时销毁对象，最后释放自有 stream 和 context。需要提前释放 BM25 资源时，让对象提前退出作用域。析构若无法安全同步或释放，SDK 记录失败步骤和可取得的 ACL 错误码，并保留剩余设备资源及其所有者引用至进程退出。

同一对象的公开操作使用互斥锁串行执行，托管索引在已提交视图上完成查询及结果映射。参数校验失败可修正重试。设备执行、同步或结果校验失败后，继续使用故障视图会返回 `APP_ERR_ILLEGAL_OPERATION`（2009）。调用方应记录首次失败的错误详情，再销毁并重建对象。

完整参数、返回码及调用示例见[BM25 API 参考](../../zh/api/08_sparse_retrieval/01_AscendIndexBm25.md#ascendindexbm25)。

### 算子设计

| 算子 | 功能 |
| --- | --- |
| `Bm25FusedScoreTopK` | 使用倒排数据、评分权重和查询词 ID 计算分组得分，输出各组的 Top-K。 |
| `Bm25TopKMerge` | 合并同一分段各组的有序候选列表，逐级得到分段 Top-K。预构建索引的单个分段覆盖全库。 |
| `Bm25MergeSections` | 合并托管索引的累计候选与下一分段候选，按分段的真实文档范围换算文档位置并排除填充项，得到全库 Top-K。 |

#### OM 输入输出规格

设 `S = ceil(N / 8192)`，`P = 8192 × S`，分别为文档组数和填充后的文档数。`Q` 为批大小，`W` 为整批词容量，`T = max(W, 1)`，`K` 为返回数量。张量采用 ND 格式，按普通多维数组组织。

| 评分算子张量 | 方向 | dtype | shape |
| --- | --- | --- | --- |
| `term_offsets`，Host 生成的分组目录 | 输入 | int64 | `[V * (S + 1)]` |
| `posting_doc_ids` | 输入 | int32 | `[M]` |
| `posting_tf` | 输入 | float32 | `[M]` |
| `doc_norm` | 输入 | float32 | `[P]` |
| `idf` | 输入 | float32 | `[V]` |
| `query_offsets` | 输入 | int64 | `[Q + 1]` |
| `query_term_ids` | 输入 | int32 | `[T]` |
| `partial_scores` | 输出 | float32 | `[Q, S, K]` |
| `partial_ids` | 输出 | int32 | `[Q, S, K]` |
| `debug_scores`，普通检索模式的占位输出 | 输出 | float32 | `[1]` |

评分算子匹配整数属性 `k = K`、`shards = S` 和 `diagnostic_mode = 0`。

当本级输入包含 `L` 份候选时，合并算子的输入形状为 `[Q, L, K]`，输出为 `[Q, ceil(L / 32), K]`。分数使用 FP32，文档 ID 使用 INT32，整数属性为 `k = K`、`doc_count = P`。从 `L = S` 开始合并到 1。单组使用一份评分 OM 和一份 `1→1` 合并 OM。以 33 个文档组为例，使用一份评分 OM 和两份合并 OM，合并路径为 `33→2→1`。

上述评分和组间合并规格用于离线 OM 生成，也用于托管索引中各分段的评分与归并。分段归并由托管索引通过 ACLNN 调用，输入为左右两份候选分数、文档位置及右侧分段范围，输出同批大小的全局 Top-K。

### 3.5.3 编程手册设计

用户指南提供[安装和设备示例](../../zh/05_user_guide.md#section_bm25_example)、[CPU 数据预处理](../../zh/05_user_guide.md#section_bm25_preprocessing)和[OM 生成](../../zh/05_user_guide.md#bm25)步骤。预构建索引按索引和 OM 的配套配置执行批量检索。原文建库、批量写入和目录恢复示例见[BM25 API 参考](../../zh/api/08_sparse_retrieval/01_AscendIndexBm25.md#managed-bm25)。两种索引均要求在绑定的 ACL context 下完成构造和析构，再释放调用方的 stream 和 context。

# 4. 缺点和风险

| 风险 | 应对措施 |
| --- | --- |
| OM 与索引规模、查询配置或算子属性不匹配时，构造失败。 | 配套安装 Host SDK 和算子包，用对应版本工具按实际参数生成完整模型，并在构造时匹配和自检。 |
| 设备内存随索引和文档分组目录增长。 | 按实际索引和查询配置评估容量。评分与筛选融合，合并仅传递每组 Top-K。 |

# 5. 现有技术

原版 BM25S 提供 CPU 侧 BM25 检索，本方案以其原生 Numba 路径作为性能基线。

# 6. 未解决问题

无

---

## 附录

- [IndexSDK 安装指南](../../zh/04_installation_guide.md)
- [IndexSDK 用户指南](../../zh/05_user_guide.md)
- [BM25 API 参考](../../zh/api/08_sparse_retrieval/01_AscendIndexBm25.md#ascendindexbm25)
