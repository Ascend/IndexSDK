# 稀疏检索

## AscendIndexBm25

### 功能介绍

`faiss::ascend::AscendIndexBm25` 在 Atlas A2/A3 和 Ascend950PR 上完成 BM25 评分、分叶 Top-K 和逐级合并，返回文档 ID 和 FP32 分数。SDK 支持原文托管索引和预构建倒排索引。

| 项目 | 说明 |
| --- | --- |
| 头文件 | `faiss/ascend/AscendIndexBm25.h` |
| 命名空间 | `faiss::ascend`。索引和错误详情类型位于 `::ascend::bm25`，查询类型位于 `::bm25search` |
| 动态库 | `libascendfaiss.so`，位于已安装 SDK 的 `host/lib` |
| 平台 | Atlas A2/A3、Ascend950PR。安装时选择与设备匹配的平台和算子包 |
| 数据组织 | 每个对象固定查询批大小、全批词容量和 Top-K。原文托管对象支持批量追加 |

构造、`Add`、`Search`、`SearchText`、`ScoreTextByIds` 和析构期间，调用线程应激活对象绑定的 ACL context，并保持该 context 有效。调用方按应用的 ACL 生命周期管理方式完成初始化和设备选择。BM25 对象拥有自己的执行 stream，调用方继续管理其 context 和 stream。模型准备见[OM 准备和配置对应关系](#om-准备和配置对应关系)，调用代码见[最小使用示例](#最小使用示例)。

<a id="managed-bm25"></a>

### 原文托管索引

`Bm25Document` 包含 `int64_t id` 和 `std::string text`。`Bm25FileCorpus` 包含 `std::vector<Bm25DocumentFile> documents`，每项包含 `int64_t id` 和 `std::string path`。文档 ID 必须为非负整数。

| 接口 | 行为 |
| --- | --- |
| `AscendIndexBm25(documents, indexDirectory, config)` | 接收 `std::vector<Bm25Document>` 或 `Bm25FileCorpus`。自动读取和分词，保存词表与倒排索引，上传并自检。目录须没有现有索引，初始文档数至少为 `topK` 且至少包含一个可索引词。构造错误抛出 `Bm25Exception` |
| `AscendIndexBm25(indexDirectory)` | 读取最新快照和后续已提交批次，使用快照中的设备 ID、查询配置和容量限制恢复。调用方须激活该设备的 ACL context |
| `AscendIndexBm25(indexDirectory, config)` | 用显式配置恢复同一目录。后续快照会保存这次配置。新快照发布前，新增须同时符合当前配置和已落盘配置的容量限制。ACL context 和资源对象由调用方管理 |
| `Add(documents)` | 接收 `std::vector<Bm25Document>`。同一 ID 和完全相同的正文可幂等重试。正文冲突、输入错误、容量不足或提交失败时返回错误，当前查询视图不变。若写入与回滚均无法确认，需重新打开索引后再写入 |
| `EncodeQueries(queries, encoded)` | 接收 1 至 `queryCount` 条 UTF-8 问题，省略词表外词，保留已知词的出现顺序和重复词。已分配的词 ID 跨新增、合入和恢复保持稳定 |
| `SearchText(queries, result)` | 在同一已提交视图上完成上述编码及 `Search`。输出只包含传入问题的 Top-K 结果 |
| `ScoreTextByIds(query, ids, scores)` | 对已授权的至多 4096 个外部文档 ID 按输入顺序返回 FP32 分数。使用当前全库统计量，未命中为零，不受 Top-K 截断。未知 ID 导致调用失败并保留原输出 |

`Search()` 的词 ID 输入契约不变。托管索引返回调用方提交的文档 ID。分数相同时按文档首次提交的顺序排列。同批内按文档输入顺序。`Add()`、`EncodeQueries()`、`SearchText()` 和 `ScoreTextByIds()` 返回 `APP_ERROR`，失败详情可用 `GetLastError()` 取得。托管目录在对象存续期间由该对象独占。

首次建库、新增和问题编码共用 UTF-8 分词。字母使用小写，字母、数字及下划线组成词，汉字按单字索引。平台需要 `C.UTF-8` 或 `C.utf8` locale 以处理其他 Unicode 字母和数字。标点分隔词，前置 UTF-8 BOM 也按分隔符处理。

| `Bm25Config` 托管字段 | 默认值 | 用途 |
| --- | --- | --- |
| `maxDocuments` | `65536` | 全库文档数上限 |
| `maxVocabulary` | `262144` | 全库词表大小上限 |
| `maxPostings` | `8388608` | 全库倒排记录数上限 |
| `compactionThreshold` | `4096` | 增量文档数达到该水位时触发后台合入。设置为 `0` 时关闭自动合入 |

安装包含 BM25 ACLNN 二进制的对应平台自定义算子包，并加载 CANN 环境。SDK 从 `ASCEND_OPP_PATH` 或 `ASCEND_CUSTOM_OPP_PATH` 下的 `mxIndex` vendor 加载 `op_api/lib/libcust_opapi.so`。自定义安装时，设置 `ASCEND_CUSTOM_OPP_PATH` 指向对应的 `mxIndex` vendor 目录。主库和增量的候选结果在同一设备合并。设备内存还须容纳新增事务及后台合入期间并存的视图。

默认沿用原分片布局。在 A2 上按需设置以下选项，创建索引前完成配置。

| 环境变量 | 用途 |
| --- | --- |
| `MX_INDEX_BM25_MANAGED_SHARDS` | 仅 A2 生效，其他平台忽略该变量并采用默认分片布局。可选 1 到 8、`bounded`（限制目录开销）、`compact`（压缩补齐空间）或 `striped`（分散倒排记录）。`striped` 仅在 `config.queryCount == 1`、当前索引段的叶分片数为 2 到 32 且该段实际文档数不少于 `topK` 时重排，否则不重排。 |
| `MX_INDEX_BM25_MANAGED_PRECOMPUTE` | 1 缓存评分贡献，2 缓存高频词的词频。启用时需预留额外设备内存 |
| `MX_INDEX_BM25_OM_SHARDS`、`MX_INDEX_BM25_OM_DENSE` | 预构建索引的分片数（1 到 8）和稠密缓存模式（0、1、2），须与生成 OM 时一致 |
| `MX_INDEX_BM25_CHECK_GUARDS` | 设为 1 启用内存边界检查，仅用于诊断 |

### Index

索引数据类型位于 `::ascend::bm25` 命名空间。

```cpp
struct Index {
    std::vector<int64_t> offsets;
    std::vector<int32_t> docs;
    std::vector<float> tf, norm, idf;

    Index(std::vector<int64_t> termOffsets,
          std::vector<int32_t> postingIds,
          std::vector<float> termFrequencies,
          std::vector<float> documentNorms,
          std::vector<float> inverseFrequencies);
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

文档 ID 是 `norm` 的下标，词 ID 是 `idf` 的下标。索引和查询使用同一份词表。安装包提供从原文、已分词文档和已编码词 ID 构建倒排索引的工具。

评分对查询中的每次词出现累加 `idf[t] * (tf[t,d] * 2.2f) / (tf[t,d] + norm[d])`。例如使用 `k1 = 1.2`、`b = 0.75` 时，调用方预计算 `norm[d] = k1 * (1 - b + b * documentLength[d] / averageDocumentLength)`。

`Index` 构造检查数据长度、倒排边界、文档 ID 顺序和数值合法性，失败抛出 `std::runtime_error` 的派生异常。其字段公开可写，`AscendIndexBm25` 构造会再次校验并复制数据。

单个词可以没有倒排记录。`Index` 本身允许 `M = 0`，创建检索对象时整个索引至少要有一条倒排记录。

### 准备语料和查询

[BM25 CPU 数据预处理工具](../../../../feature_retrieval/src/ascendfaiss/tools/bm25_prepare_dataset.py)的参数可通过 `build --help` 和 `encode-queries --help` 查看。

安装包中的 `tools/bm25_prepare_dataset.py` 在 CPU 上读取 UTF-8 JSONL，生成词表、原始文档 ID 对照表和倒排索引。文档可以是 `{"_id":"d1","title":"标题","text":"正文"}`，也可以由业务分词后提供 `{"_id":"d1","tokens":["红色","苹果"]}`。查询对象使用 `text`、`query` 或 `tokens`。文档和查询也可直接使用 JSON 字符串或词字符串数组。

英文原文使用正则分词。含汉字的原文使用结巴搜索模式，运行前在 Python 环境安装 `jieba==0.42.1`。业务自行分词时，文档和查询应使用同一套规则，工具保留词数组中的顺序和重复词。

```bash
python3 "$MXINDEX_HOME/tools/bm25_prepare_dataset.py" build \
    --documents corpus.jsonl --queries queries.jsonl --output prepared
```

`prepared/index/` 包含五个倒排索引文件。`vocabulary.json` 的数组下标就是词 ID，`document_ids.jsonl` 按 SDK 文档 ID 顺序记录原始文档 ID。`--queries` 可省略。提供查询文件时，`query_ids.jsonl` 按输入顺序输出整数词 ID 数组，过滤词表外的词，每条最多 64 个入词表的词。

索引建好后，可以用保存的词表继续编码新查询。

```bash
python3 "$MXINDEX_HOME/tools/bm25_prepare_dataset.py" encode-queries \
    --queries new_queries.jsonl --vocabulary prepared/vocabulary.json \
    --output new_query_ids.jsonl
```

### 从词 ID 构建倒排索引

将分词后的文档保存为 UTF-8 JSONL，每行是一个整数词 ID 数组，例如 `[0, 3, 3]`。保留重复词以计算词频，空数组表示空文档。词 ID 取值为 `[0, vocab-size)`，文档 ID 是输入文件的行序号，从 0 开始。建库工具在 CPU 上运行，仅依赖 Python 标准库。

```bash
python3 "$MXINDEX_HOME/tools/bm25_build_index.py" \
    --corpus corpus_ids.jsonl --vocab-size 10000 --output index
```

输出目录使用新路径。工具以 `k1 = 1.2`、`b = 0.75` 计算文档归一化项，使用 `log1p((N - df + 0.5) / (df + 0.5))` 计算 IDF，其中 `df` 是词出现过的文档数。生成的文件与 `Index` 的字段一一对应。

| 文件 | 字段 | 小端类型 |
| --- | --- | --- |
| `term_offsets.bin` | `offsets` | INT64 |
| `posting_doc_ids.bin` | `docs` | INT32 |
| `posting_tf.bin` | `tf` | FP32 |
| `doc_norm.bin` | `norm` | FP32 |
| `idf.bin` | `idf` | FP32 |

读取这些数组后可传给 `ascend::bm25::Index`。仓库里的 `TestAscendIndexBm25Performance.cpp` 展示了文件读取和构造方式。

### Bm25Config

类型位于 `faiss::ascend` 命名空间。

```cpp
struct Bm25Config {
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

创建检索对象时，`1 ≤ N ≤ INT32_MAX`、`1 ≤ M ≤ INT32_MAX`、`1 ≤ V < INT32_MAX`。每 8192 篇文档为一组，组数 `S = ceil(N / 8192)`，补齐后的文档数 `P = 8192 × S`。组合约束为 `S ≤ 65536`、`P ≤ INT32_MAX`、`Q × P ≤ INT32_MAX`。超过组合上限时构造失败。

构造时通过 `aclrtGetMemInfo(ACL_HBM_MEM, ...)` 查询设备内存，要求返回的设备总内存大于 0，且索引、各级 Top-K 候选及查询缓冲区等所需的计划设备内存不超过当时空闲设备内存的 80%。实际内存分配和 OM 句柄创建也须成功。

### Bm25SearchResult

```cpp
struct Bm25SearchResult {
    std::vector<float> scores;
    std::vector<int64_t> labels;
};
```

| 字段 | C++ 类型 | 用途 | 默认值 | 长度或形状 | 合法范围与约束 |
| --- | --- | --- | --- | --- | --- |
| `scores` | `std::vector<float>`（FP32） | 按查询顺序展开的文档得分 | 空数组 | 每条实际查询 `K` 项 | 各项为有限非负数 |
| `labels` | `std::vector<int64_t>`（INT64） | 与 `scores` 逐项对应的文档 ID | 空数组 | 每条实际查询 `K` 项 | 托管索引返回原始 ID，预构建索引返回 `[0, N)` 内的内部 ID |

第 q 条查询的结果位于 `[q × K, (q + 1) × K)`，每条查询按分数降序排列，同分时按内部文档 ID 升序。`Search` 成功后替换两个字段，失败时保留调用前的结果。

<a id="ascendindexbm25-构造函数"></a>

### AscendIndexBm25接口

| 项目 | 说明 |
| --- | --- |
| API定义 | `AscendIndexBm25(const ::ascend::bm25::Index& index, const Bm25Config& config);` |
| 功能描述 | 校验并复制索引，绑定调用方 context，准备内存、专用 stream 和评分及全部合并 OM 句柄，执行一次同步空查询自检。构造成功后即可调用 Search |
| 输入 | 调用方以只读引用传入已建好的 CPU 倒排索引 `index`，并提供固定检索配置和资源绑定 `config` |
| 输出 | 无 |
| 返回值 | 无。失败抛出公开 `faiss::ascend::Bm25Exception`，通过 `GetCode()`、`GetErrorInfo()` 和 `what()` 获取详情 |
| 约束说明 | 首次离线算子初始化前准备并配置全部 OM。绑定 context 须有效且激活。复制构造、复制赋值、移动构造和移动赋值均禁用 |

原始 `index` 和 `config` 在构造后可释放或修改，对象使用自身的数据副本和固定配置。缺失或不匹配的 OM、资源准备失败和自检执行失败均在构造时报告。构造抛异常时，已构造成员负责同步并清理已取得的资源。创建异常对象自身分配失败时，`std::bad_alloc` 可能传播。

<a id="search"></a>

### Search接口

查询类型为 `::bm25search::Queries`，定义为 `std::vector<std::vector<int32_t>>`（二维 INT32 数组，各行长度可不同）。按查询顺序组织各条查询，每行保存该条查询的词 ID。

| 项目 | 说明 |
| --- | --- |
| API定义 | `::ascend::APP_ERROR Search(const ::bm25search::Queries& queries, Bm25SearchResult& result);` |
| 功能描述 | 校验查询，传输查询输入，在专用 stream 上执行分叶评分与逐级 Top-K 合并，回传并检查结果 |
| 输入 | `queries` 由调用方提供，保存在 CPU 内存中。外层恰好 Q 条，每条 0–64 个词 ID |
| 输出 | `result` 为本批 Top-K 结果，见 Bm25SearchResult |
| 返回值 | 成功返回 `::ascend::APP_ERR_OK`，失败返回下表中的 SDK 错误码 |
| 约束说明 | 对象须处于可检索状态，当前 context 与绑定 context 一致。词 ID 取值为 `[0, INT32_MAX)`。ID 大于等于 V 时按词表外词处理。全批词 ID 数不超过 W，重复词和词表外词均计入。`W = 0` 时只接收 Q 条空查询 |

词表外词贡献零分。重复词每次出现分别贡献分数。空查询以及全部词表外的查询返回零分文档，文档 ID 按升序排列。

返回成功时，评分、全部合并、D2H 和专用 stream 同步均已完成，调用方可读取结果。输入和 context 校验在提交本批任务前完成，失败后可修正并重试。H2D、算子执行、D2H、同步或内部结果检查失败后，对象进入执行失败状态，后续 Search 返回 `APP_ERR_ILLEGAL_OPERATION`。此时先保存首次失败的错误详情，再销毁对象，后续检索使用新对象。

### 析构函数

| 项目 | 说明 |
| --- | --- |
| API定义 | `~AscendIndexBm25();` |
| 功能描述 | 先同步 BM25 专用 stream，依次释放 OM 句柄及描述符、DataBuffer 和 Host/Device 内存，再销毁专用 stream，最后释放资源代理引用 |
| 输入 | 无 |
| 输出 | 无 |
| 返回值 | 无 |
| 约束说明 | 等待使用对象的线程退出，在已激活的绑定 ACL context 下销毁对象，最后释放调用方自有的 stream 和 context |

需要提前释放 BM25 资源时，让对象提前退出作用域。析构若无法安全同步或释放资源，SDK 会记录失败步骤和可取得的 ACL 错误码，并保留剩余资源及其所有者引用到进程退出。

<a id="getlasterror-和-bm25exception"></a>

### GetLastError接口

| 项目 | 说明 |
| --- | --- |
| API定义 | `::ascend::bm25::ErrorInfo GetLastError() const;` |
| 功能描述 | 取得最近一次 `Search`、`SearchText`、`ScoreTextByIds`、`EncodeQueries` 或 `Add` 的错误详情副本 |
| 输入 | 无 |
| 输出 | 无 |
| 返回值 | `ErrorInfo`，包含原始 ACL 返回码和错误消息 |
| 约束说明 | 本接口保留错误记录。下一次操作会更新记录，成功时清空。请在重试或销毁对象前保存所需详情 |

同一对象的公开操作使用互斥锁串行执行。多线程使用同一对象时，应用应协调错误详情的读取顺序。

### ErrorInfo和Bm25Exception

```cpp
namespace ascend {
namespace bm25 {
struct ErrorInfo {
    int64_t aclCode = 0;
    std::array<char, 1024> message{};
    void Set(const char* errorMessage, int64_t aclStatusCode = 0) noexcept;
};
}
}

// 位于 faiss::ascend 命名空间。
class Bm25Exception : public std::runtime_error {
public:
    Bm25Exception(::ascend::APP_ERROR code, const ::ascend::bm25::ErrorInfo& error);
    ::ascend::APP_ERROR GetCode() const noexcept;
    const ::ascend::bm25::ErrorInfo& GetErrorInfo() const noexcept;
};
```

| 字段 | C++ 类型 | 用途 | 默认值 | 长度或形状 | 合法范围与约束 |
| --- | --- | --- | --- | --- | --- |
| `ErrorInfo::aclCode` | `int64_t`（INT64） | 记录 ACL 原始返回码 | `0` | 标量 | 保存实际取得的 ACL 返回码，未取得时为 0 |
| `ErrorInfo::message` | `std::array<char, 1024>` | 记录错误消息 | 全部字节为 `'\0'` | 1024 字节 | 消息内容最多 1023 字节，以 `'\0'` 结尾 |

| 接口 | 说明 |
| --- | --- |
| `ErrorInfo::Set` | 替换消息和 ACL 返回码，使用默认参数时 ACL 码为 0 |
| `Bm25Exception::GetCode()` | 返回构造失败对应的 SDK 错误码 |
| `Bm25Exception::GetErrorInfo()` | 返回异常持有的错误详情常量引用，该引用的生命周期随异常对象 |
| `Bm25Exception::what()` | 返回构造失败的错误消息 |

| SDK 错误码 | 数值 | 典型情况 |
| --- | --- | --- |
| `::ascend::APP_ERR_OK` | 0 | Search 成功 |
| `::ascend::APP_ERR_INVALID_PARAM` | 2001 | 索引、配置或查询非法，绑定 context 与当前 context 不一致 |
| `::ascend::APP_ERR_ILLEGAL_OPERATION` | 2009 | 对象已进入执行失败状态 |
| `::ascend::APP_ERR_INNER_ERROR` | 2010 | ACL 返回错误，内存或句柄创建失败，内部执行或校验失败 |

ACL 返回码独立保存在 `aclCode`，消息中保留操作上下文和 ACL recent error。描述符、属性或 DataBuffer 创建 API 通过空指针报告失败时，`aclCode` 为 0。校验错误及其他未取得 ACL 返回码的错误也使用 0。SDK 通用错误码见[接口调用返回值参考](../07_return_code_reference/01_return_code_reference.md)。

<a id="contextstream-和并发调用"></a>

### 调用流程与资源生命周期

```text
安装 SDK 与 mxIndex 算子包
    ↓
生成与索引和查询配置匹配的 OM，设置 MX_INDEX_MODELPATH
    ↓
调用方激活设备的 ACL context
    ↓
AscendIndexBm25(index, config)
    ↓
Search(queries, result)，按需重复
    ↓
等待使用对象的线程退出
    ↓
在绑定的 ACL context 下析构对象，释放 BM25 资源
    ↓
调用方释放自有 stream 和 context
```

### OM 准备和配置对应关系

使用安装目录中的 `tools/bm25_generate_model.py` 生成 OM。首次离线算子初始化前设置 `MX_INDEX_MODELPATH`，使用可读的真实模型目录路径。未设置时从当前工作目录的 `modelpath` 加载。SDK 在进程内一次性初始化模型目录，同一进程所需模型应在首次初始化前准备齐全。

| 模型工具参数 | 来源 |
| --- | --- |
| `--docs` | `index.norm.size()` |
| `--vocab-size` | `index.idf.size()` |
| `--posting-count` | `index.docs.size()`，与 `index.tf.size()` 相等 |
| `--query-count` | `config.queryCount` |
| `--max-query-words` | `config.maxQueryWords`，全批词容量 |
| `--top-k` | `config.topK` |
| `-t Ascend950PR` | 目标 SoC。A2/A3 请按实际型号指定，例如 910B2 或 910_9382。运行设备测试时通过 `BM25_DT_NPU_TYPE` 传入相同型号 |

工具生成单算子 JSON，并调用 ATC `--singleop` 产生评分及全部合并 OM。单叶索引也需要一个合并 OM。使用按完整签名命名输出的新版工具时，多组配置可生成到同一模型目录。同一 padded shape 的模型能否复用取决于输入输出 shape、dtype、format 和全部属性是否一致。完整参数见[BM25 模型生成工具](../../../../feature_retrieval/src/ascendfaiss/tools/bm25_generate_model.py)，命令见[最小使用示例](#最小使用示例)。

升级应用时清空 `vendorDirectory` 并使用 `MX_INDEX_MODELPATH`，取消设置 `MX_INDEX_USE_ONLINEOP`。评分属性从 `6036e7e` 起使用 `diagnostic_mode = 0`，升级时配套使用 Host 库、算子包和生成工具，在新目录生成模型。

### 最小使用示例

以下函数在调用方已初始化 ACL 并激活设备 7 的 context 后执行。BM25 对象随函数内作用域退出而析构，调用方可在函数返回后释放自有 stream 和 context。示例使用三篇文档、两个词和三条倒排记录，与后面的模型命令一一对应。

```cpp
#include <faiss/ascend/AscendIndexBm25.h>
#include <iostream>

int RunBm25()
{
    try {
        const ascend::bm25::Index data(
            {0, 2, 3}, {0, 2, 1}, {1, 2, 1}, {1, 1, 1}, {1, 0.5F});
        faiss::ascend::Bm25Config config;
        config.deviceId = 7;
        config.queryCount = 2;
        config.maxQueryWords = 3;
        config.topK = 2;
        faiss::ascend::AscendIndexBm25 index(data, config);
        faiss::ascend::Bm25SearchResult result;
        const auto status = index.Search({{0}, {1, 1}}, result);
        if (status != ascend::APP_ERR_OK) {
            const auto error = index.GetLastError();
            std::cerr << status << " " << error.aclCode << " " << error.message.data() << '\n';
        } else {
            for (size_t rank = 0; rank < result.labels.size(); ++rank)
                std::cout << result.labels[rank] << " " << result.scores[rank] << '\n';
        }
        return status;
    } catch (const faiss::ascend::Bm25Exception& error) {
        std::cerr << error.GetCode() << " " << error.GetErrorInfo().aclCode << " " << error.what() << '\n';
        return error.GetCode();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return ascend::APP_ERR_INNER_ERROR;
    }
}
```

在新建的模型工作目录中为此函数生成 OM，设置环境变量后再启动调用该函数的应用。

```bash
python3 "$MXINDEX_HOME/tools/bm25_generate_model.py" \
    --docs 3 --vocab-size 2 --posting-count 3 \
    --query-count 2 --max-query-words 3 --top-k 2 -t Ascend950PR
export MX_INDEX_MODELPATH="$PWD/op_models"
unset MX_INDEX_USE_ONLINEOP
```

| 查询 | labels | scores，约值 |
| --- | --- | --- |
| `{0}` | `{2, 0}` | `{1.466667, 1.100000}` |
| `{1, 1}` | `{1, 0}` | `{1.100000, 0.000000}` |

完整可执行示例 [TestAscendIndexBm25.cpp](../../../../examples/TestAscendIndexBm25.cpp) 使用另一组两叶数据。为该示例生成 OM 时，将上述命令的模型参数改为 N=8193、V=2、M=5、Q=4、W=8、K=3。
