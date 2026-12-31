# AscendIndexIVFRaBitQ<a name="ZH-CN_TOPIC_0000002513157720"></a>

## 功能介绍<a name="ZH-CN_TOPIC_0000002544797635"></a>

AscendIndexIVFRaBitQ利用IVF进行加速，是二级近似检索算法。当前支持L2距离计算。

启用 `needRefine` 时，精排按 ID 读取原文第 ID 行，ID 必须完整覆盖 `[0, ntotal)`。
`loadRefineSources(x, n)` 深拷贝原文，`attachRefineSources(x, n)` 零拷贝挂载原文，二者均要求 `n == ntotal`，且互斥使用。
通过 `copyFrom` 导入索引后，须先装载或挂载对应原文再执行精排搜索；原文未就绪或行数不匹配时搜索会报错。
保存了深拷贝原文后禁止 `update` 和 `remove_ids`；仍可通过 `add` 或连续 ID 的 `add_with_ids` 追加向量及原文，新 ID 必须从当前 `ntotal` 开始。
挂载原文后禁止 `add`、`update` 和 `remove_ids`；调用方须保证全部原文行在挂载期间有效，库不持有外部内存的所有权。
`reset` 和 `copyFrom` 会清除上述原文状态。未启用精排且未装载原文的普通检索不受连续 ID 约束。

## AscendIndexIVFRaBitQ接口<a name="ZH-CN_TOPIC_0000002513317654"></a>

<a name="table7235918388"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>AscendIndexIVFRaBitQ(int dims, faiss::MetricType metric, int nlist, AscendIndexIVFRaBitQConfig config)</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">AscendIndexIVFRaBitQ的构造函数，创建Ascend上的检索Index。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>int dims</code></strong>：底库检索向量的维度。<br><strong><code>faiss::MetricType metric</code></strong>：距离类型，支持faiss::METRIC_L2和faiss::METRIC_IP。<br><strong><code>int nlist</code></strong>：IVF分桶数。<br><strong><code>AscendIndexIVFRaBitQConfig config</code></strong>：Device侧资源配置。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">● dims目前仅支持128。<br>● nlist ∈ {1024, 2048, 4096, 8192, 16384, 32768}。</td></tr>
</tbody></table>

<a name="table663150151113"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>AscendIndexIVFRaBitQ&amp; operator=(const AscendIndexIVFRaBitQ&amp;) = delete;</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">声明此index拷贝构造函数为空，即不可拷贝类型。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>const AscendIndexIVFRaBitQ&amp;</code></strong>：常量AscendIndexIVFRaBitQ。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">无</td></tr>
</tbody></table>

## \~AscendIndexIVFRaBitQ接口<a name="ZH-CN_TOPIC_0000002544837623"></a>

<a name="table7235918388"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>~AscendIndexIVFRaBitQ()</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">AscendIndexIVFRaBitQ的析构函数，销毁AscendIndexIVFRaBitQ对象，释放资源。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">无</td></tr>
</tbody></table>

## operate = 接口<a name="ZH-CN_TOPIC_0000002513157724"></a>

<a name="table7235918388"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>AscendIndexIVFRaBitQ&amp; operator=(const AscendIndexIVFRaBitQ&amp;) = delete;</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">声明此Index赋值构造函数为空，即不可拷贝类型。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>const AscendIndexIVFRaBitQ&amp;</code></strong>：常量AscendIndexIVFRaBitQ。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">无</td></tr>
</tbody></table>

## train接口<a name="ZH-CN_TOPIC_0000002544797639"></a>

<a name="table7235918388"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>void train(idx_t n, const float *x) override;</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">对AscendIndexIVFRaBitQ执行训练，继承AscendIndex中的相关接口并提供具体实现。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>idx_t n</code></strong>：训练集中特征向量的条数。<br><strong><code>const float *x</code></strong>：特征向量数据。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">● 训练采用k-means进行聚类，训练集比较小可能会影响查询精度。<br>● 此处“n”的取值范围：0 &lt; n &lt; 1e9。<br>● 此处指针“x”需要为非空指针，且长度应该为dims * <strong><code>n</code></strong>，否则可能出现越界读写错误并引起程序崩溃。<br>● “useKmeansPP”参数设置为“true”代表启用NPU聚类，否则采用CPU聚类。精度问题参考<a href="../../07_faq.md#浮点数计算精度问题">浮点数计算精度问题</a>。</td></tr>
</tbody></table>

## remove\_ids接口<a name="ZH-CN_TOPIC_0000002513157728"></a>

<a name="table7235918388"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>void remove_ids(size_t n, const idx_t* ids);</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">对提供的索引序号对应在AscendIndexIVFRaBitQ中的已训练向量进行删除，调用AscendIndexIVFRaBitQImpl中的相关接口实现。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>size_t n</code></strong>：准备删除的 集中特征向量的条数。<br><strong><code>const idx_t *ids</code></strong>：准备删除的特征向量ID。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">● 此处“n”的取值范围：0 &lt; n &lt; 1e9。<br>● 此处指针“ids”需要为非空指针，且长度应该为<strong><code>n</code></strong>，否则可能出现越界读写错误并引起程序崩溃。</td></tr>
</tbody></table>

## copyFrom接口<a name="ZH-CN_TOPIC_0000002557609263"></a>

<a name="table7235918388"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>void copyFrom(const faiss::IndexIVFRaBitQ *index)</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">提供一个cpu侧IndexIVFRaBitQ索引，从训练好的索引中加载数据到device侧供后续检索，调用AscendIndexIVFRaBitQImpl中的相关接口实现。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>const faiss::IndexIVFRaBitQ *index</code></strong>：训练好的cpu侧IndexIVFRaBitQ索引。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">● 此处指针“index”需要为非空指针，且应为已训练好的IndexIVFRaBitQ索引。<br>● 调用此接口读取数据前应按照正常流程配置AscendIndexIVFRaBitQConfig并创建AscendIndexIVFRaBitQ对象。<br>● 对 1-bit 索引，本接口按 FAISS 的 <code>dp_multiplier</code> 约定读取数据，并将 L1 因子乘以 2。旧版本直接写入 NPU L1 因子的 1-bit 索引载体没有格式版本标记，本版本加载时会再次放大该因子并导致距离失真；请用匹配版本从原始 CPU <code>IndexIVFRaBitQ</code> 重新导出，或重建/重新导入索引。</td></tr>
</tbody></table>

## copyTo接口<a name="ZH-CN_TOPIC_0000002557689209"></a>

<a name="table7235918388"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>void copyTo(faiss::IndexIVFRaBitQ *index) const</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">提供一个cpu侧IndexIVFRaBitQ索引，将device侧已训练好的数据下载到cpu索引中以持久化，调用AscendIndexIVFRaBitQImpl中的相关接口实现。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>const faiss::IndexIVFRaBitQ *index</code></strong>：训练好的cpu侧IndexIVFRaBitQ索引。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">● 此处指针“index”需要为非空指针。<br>● 调用此接口持久化数据前应按照正常流程创建AscendIndexIVFRaBitQ对象并训练入库。<br>● 对 1-bit 索引，本接口将 L1 因子乘以 0.5，转换回 FAISS 的 <code>dp_multiplier</code> 约定；在此约定变更前导出的载体没有版本标记，兼容性说明见 <code>copyFrom</code>。</td></tr>
</tbody></table>

## search接口<a name="ZH-CN_TOPIC_IVFRABITQ_SEARCH"></a>

<a name="table_ivfrabitq_search"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>void search(idx_t n, const float *x, idx_t k, float *distances, idx_t *labels, const SearchParameters *params = nullptr) const override;</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">实现AscendIndexIVFRaBitQ特征向量查询。支持通过Faiss SearchParameters.sel传入IDSelector，在查询阶段按ID过滤（多卡场景下各卡对本地候选做同一全局ID语义过滤后合并）。</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>idx_t n</code></strong>：查询特征向量条数。<br><strong><code>const float *x</code></strong>：查询特征向量，长度 n*dim。<br><strong><code>idx_t k</code></strong>：返回最相似结果个数。<br><strong><code>const SearchParameters *params</code></strong>：可选。params-&gt;sel 支持 IDSelectorRange / IDSelectorBatch / IDSelectorArray / IDSelectorBitmap / faiss::ascend::IDSelectorRoaring，以及上述类型的 IDSelectorNot。params 为 nullptr 或 sel 为 nullptr 时不做ID过滤。IDSelectorArray.ids、IDSelectorBitmap.bitmap 与 IDSelectorRoaring 的 frozen/live 指针必须在 search 返回前保持有效（Bitmap 与 Roaring frozen 为零拷贝）。Array/Bitmap/Roaring 缓存按 payload 指针和长度命中，不比对内容；原地改写同一 buffer 不会使缓存失效，换过滤集请换指针。IDSelectorBitmap 为稠密字节位图，不会自动转成 Roaring。IDSelectorRoaring 仅接受 CRoaring frozen 序列化（与 SDK 同版本 roaring_bitmap_frozen_serialize）或 live roaring_bitmap_t*（首次 miss 时 freeze）。传入 SearchParametersIVF 时，nprobe 仅对本次查询生效（须 &gt; 0 且 &lt;= nlist），不修改 index 上的 nprobe；基类 SearchParameters 只过滤时仍使用 index 上的 nprobe。Faiss SearchParametersIVF.nprobe 默认值为 1，只过滤时请继续用基类，或显式把 nprobe 设成 index.getNumProbes()。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle"><strong><code>float *distances</code></strong>：距离结果，长度 n*k。<br><strong><code>idx_t *labels</code></strong>：ID结果，长度 n*k；不足 k 个时剩余用 -1 填充。</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">● 返回结果数量满足 0 &lt; k &lt;= 65536，普通查询与 IDSelector 过滤查询均适用。<br>● 启用精排时，内部候选数量可超过 65536，但最终仍返回 k 个结果；例如 k=65536、refineAlpha=2 时检索 131072 个候选。调用方须为 distances 和 labels 各提供 n*k 个元素的输出空间，并保证候选缓冲区所需内存充足。<br>● IDSelector过滤阶段可通过环境变量 IVFRABITQ_SELECTOR_FILTER_STAGE 配置，取值为 auto、pre、post、both；默认 auto，在支持L2前置过滤的普通kernel路径使用pre，在SIMT路径（Ascend 950）自动使用post。<br>● pre表示仅在L2距离阶段执行前置过滤；post表示仅在AICPU TopK阶段执行后置过滤；both表示前后两阶段均执行，主要用于对比验证。<br>● SIMT路径（Ascend 950）暂不支持L2前置过滤，设置为pre时会返回参数错误；如需在SIMT路径使用IDSelector，请设置为auto或post。<br>● IDSelectorRoaring 不走L2前置过滤，默认 auto 时在AICPU TopK阶段后置过滤。<br>● 多卡检索时同一 IDSelector 按全局ID语义应用到每张卡，再在Host侧合并 top-k。<br>● Array/Bitmap/Roaring 查询期缓存按 buffer 指针与长度命中，不扫描内容；原地修改 ids/bitmap/frozen 后仍传入同一指针会复用旧过滤结果。</td></tr>
</tbody></table>

## update接口<a name="ZH-CN_TOPIC_0000002566242121"></a>

<a name="table962730101715"></a>

<table><tbody>
<tr><td width="140" align="center" valign="middle">API定义</td><td valign="middle"><strong><code>std::vector&lt;idx_t&gt; update(idx_t n, float* x, idx_t* ids)</code></strong></td></tr>
<tr><td width="140" align="center" valign="middle">功能描述</td><td valign="middle">将AscendIndexIVFRaBitQ底库中ids对应的向量批量更新为x，对于不存在于底库的id不做更新处理，并返回不存在的id列表</td></tr>
<tr><td width="140" align="center" valign="middle">输入</td><td valign="middle"><strong><code>idx_t n</code></strong>：准备更新的集中特征向量的条数。<br><strong><code>idx_t *x</code></strong>：准备更新的特征向量列表。<br><strong><code>idx_t *ids</code></strong>：准备更新的特征向量ID列表。</td></tr>
<tr><td width="140" align="center" valign="middle">输出</td><td valign="middle">无</td></tr>
<tr><td width="140" align="center" valign="middle">返回值</td><td valign="middle"><strong><code>std::vector&lt;idx_t&gt; noExistIds</code></strong>：返回不存在的向量ID列表。</td></tr>
<tr><td width="140" align="center" valign="middle">约束说明</td><td valign="middle">● 此处“n”的取值范围：0 &lt; n &lt; 1e9。<br>● 此处指针“x”需要为非空指针，且长度应该为<strong><code>n</code></strong>，大小为<strong><code>n*dim，</code></strong>否则可能出现越界读写错误并引起程序崩溃。<br>● 此处指针“ids”需要为非空指针，且长度应该为<strong><code>n</code></strong>，否则可能出现越界读写错误并引起程序崩溃。</td></tr>
</tbody></table>

## 单发射检索与算子烘焙<a name="ZH-CN_TOPIC_IVFRABITQ_SINGLE_LAUNCH"></a>

默认检索按核数逐波发射距离算子。设置 `IVFRABITQ_SINGLE_LAUNCH=1` 后，若模型目录中存在匹配 `(batch, totalSlots)` 的静态 `DistanceIVFRabitqL2FP32` 模型，则一次发射全部 block。缺模型时检索结果仍正确，只是回退到多波次。当前单发射模型按 1-bit、L2 烘焙；仅 1-bit、L2 且非 SIMT 路径启用单发射，其他量化位宽、IP 度量或 SIMT 架构会自动回退到多波次。批量检索的距离结果超过 2GiB 上限时会按 query 自动分批，单条 query 仍超限时返回参数错误。

在 `feature_retrieval/src/ascendfaiss/tools/` 下按下面步骤生成模型。脚本将 `.om` 输出到当前工作目录下的 `./op_models`（在该目录执行时即 `tools/op_models`），`MX_INDEX_MODELPATH` 指向该生成的模型目录。

1. 先生成基础模型。检索 batch 若包含 512，先设置 `SEARCH_BATCH_SIZES`：

    ```bash
    export SEARCH_BATCH_SIZES=512,64,32,16,8,4,2,1
    python3 ivfrabitq_generate_model.py -d 128 -c <nlist> --cores <core_num> -t <npu_type> -m L2 --quant-bits 1
    ```

   `SEARCH_BATCH_SIZES` 用于烘焙基础模型（未设置时烘焙脚本回退读取 `IVFRABITQ_SEARCH_BATCH`）；运行时检索 batch 列表通过 `IVFRABITQ_SEARCH_BATCH` 设置（例如 `512,64,32,16,8,4,2,1`，默认 `64,32,16,8,4,2,1`）。两个变量均接受逗号分隔的正整数；存在非法项时告警并回退默认列表。默认尺寸 `64,32,16,8,4,2,1` 总会去重后追加，以便剩余 query 仍可分批。烘焙与运行时列表应保持一致。

2. 若 `IVFRABITQ_BLOCK_SLOT` 不是默认 32768，再烘焙对应槽宽、行宽为核数的距离模型。`SLOT_NUM` 必须与 `IVFRABITQ_BLOCK_SLOT` 一致（脚本与运行时均将大于等于 64 的值向上取整到 64 的倍数，未设置、小于 64 或格式非法时使用 32768），`LIST_NUM` 必须等于索引的 nlist。`DIM`（默认 128，须能被 8 整除，与 `-d` 一致）、`QUANT_BITS`（1、2 或 4，默认 1）和 `METRIC`（默认 `L2`，可选 `IP`）必须与索引配置一致，非法值会使脚本失败。缺该模型时，索引在构造阶段加载距离算子会失败。

    ```bash
    export CORE_NUM=<core_num>
    export LIST_NUM=<nlist>
    export DIM=128
    export QUANT_BITS=1
    export METRIC=L2
    export SLOT_NUM=<block_slot>
    export SOC=<soc_version>
    python3 ivfrabitq_generate_block_slot_model.py
    ```

3. 在同一目录烘焙单发射模型。`CORE_NUM` 必须与设备核数一致：910B3/910B4/910_9372/910_9362 为 40，910B1/910B2/910_9392/910_9382 为 48，Ascend950 为 56。`SLOT_NUM` 与 `IVFRABITQ_BLOCK_SLOT` 一致；未设置槽宽时默认 32768。`DIM` 默认 128 且必须能被 8 整除；单发射模型固定按 1-bit、L2（非 SIMT）烘焙。基础组合由 `IVFRABITQ_SINGLE_LAUNCH_BATCHES`（默认 `1,2,4,8,16,32,64,512`）和 `IVFRABITQ_SINGLE_LAUNCH_PROBES`（默认 `16,32,64`）推导，两者均接受逗号分隔的正整数，非法值会使脚本失败。额外 `(batch, totalSlots)` 组合可通过 `IVFRABITQ_SINGLE_LAUNCH_COMBOS_FILE` 或 `--combos-file` 导入，每行一个 `batch totalSlots`（可由 `ivfrabitq_extract_missing_single_launch_shapes.py` 生成），格式非法时脚本会报告文件名和行号并失败。单发射行数默认按 480 对齐，可用 `IVFRABITQ_SINGLE_LAUNCH_BUCKET` 调整；值 `<= 0` 关闭档位对齐，非法值告警并回退 480。烘焙与运行时必须使用同一档宽。float32 距离结果达到 2GiB 运行时上限的组合会告警并跳过，不会烘焙。

    ```bash
    export CORE_NUM=<core_num>
    export LIST_NUM=<nlist>
    export DIM=128
    export SLOT_NUM=<block_slot>
    export SOC=<soc_version>
    python3 ivfrabitq_generate_single_launch_model.py
    ```

4. 运行时设置：

    ```bash
    export IVFRABITQ_SINGLE_LAUNCH=1
    export MX_INDEX_MODELPATH=<model_dir>
    ```

   运行时调优与调试环境变量：

   - `IVFRABITQ_BLOCK_SLOT`：距离计算块槽宽，默认 `32768`，大于等于 `64` 的值向上取整到 `64` 的倍数，未设置、小于 64 或格式非法时使用 `32768`（格式非法会打印告警）。
   - `IVFRABITQ_LIST_CHUNK_ROWS`：正值将长 list 按每块最多该行数切分（向上取整到 `64` 的倍数，且不超过 `IVFRABITQ_BLOCK_SLOT`）；未设置或 `<= 0` 不额外切分，格式非法时告警并忽略。
   - `IVFRABITQ_BLOCK_DESC_CACHE`：默认关闭；设置为非空且不为 `0` 的值时启用按 list 缓存的块描述符，list 版本或存储源变化时缓存失效。
   - `IVFRABITQ_PHASE_TIMERS`：仅调试用；设置为非空且不为 `0` 的值时，在每次检索结束时向 stderr 打印线程累计的阶段耗时（`l1_total`、`l2_fill`、`l2_dist`、`l2_topk`、`l2_d2h`）。
   - `IVFRABITQ_DBG_DIST_ITER`：仅调试用；按批打印 `[DISTITER]` 日志，命中单发射时包含 `iters=1(single)`。

5. 设置 `IVFRABITQ_DBG_DIST_ITER=1` 后，日志出现 `iters=1(single)` 表示单发射已命中。若出现 `single-launch om missing for (batch=...,rowSlots=...)`，从日志收集缺失形状后补烘：

    ```bash
    python3 ivfrabitq_extract_missing_single_launch_shapes.py run.log --core-num <core_num> --output missing_shapes.txt
    python3 ivfrabitq_generate_single_launch_model.py --combos-file missing_shapes.txt
    ```

`--dry-run` 仅 `ivfrabitq_generate_single_launch_model.py` 支持，用于先查看将要烘焙的 `(batch, totalSlots)` 组合；`ivfrabitq_generate_block_slot_model.py` 不支持 `--dry-run`。
