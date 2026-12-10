# API参考<a name="ZH-CN_TOPIC_0000001456534960"></a>

<table><tbody>
<tr><td width="180" align="center" valign="middle"><strong>分类</strong></td><td align="center" valign="middle"><strong>导航链接</strong></td></tr>
<tr><td width="180" align="center" valign="middle">全量检索</td><td valign="middle"><a href="./01_full_retrieval">01_full_retrieval</a></td></tr>
<tr><td width="180" align="center" valign="middle">近似检索</td><td valign="middle"><a href="./02_approximate_retrieval">02_approximate_retrieval</a></td></tr>
<tr><td width="180" align="center" valign="middle">属性过滤检索</td><td valign="middle"><a href="./03_attribute_filtering-based_retrieval">03_attribute_filtering-based_retrieval</a></td></tr>
<tr><td width="180" align="center" valign="middle">多Index批量检索</td><td valign="middle"><a href="./04_multi-index_batch_retrieval">04_multi-index_batch_retrieval</a></td></tr>
<tr><td width="180" align="center" valign="middle">其他功能</td><td valign="middle"><a href="./05_more_functions">05_more_functions</a></td></tr>
<tr><td width="180" align="center" valign="middle">未使用接口</td><td valign="middle"><a href="./06_unused_apis">06_unused_apis</a></td></tr>
<tr><td width="180" align="center" valign="middle">接口调用返回值参考</td><td valign="middle"><a href="./07_return_code_reference">07_return_code_reference</a></td></tr>
</tbody></table>

## 接口变更说明<a name="ZH-CN_TOPIC_0000001691057326"></a>

本章节的接口变更说明包括新增、修改、删除和退出声明。接口变更只体现代码层面的修改，不包含文档本身在语言、格式、链接等方面的优化改进。

- 新增：表示此次版本新增的接口。
- 修改：表示本接口相比于上个版本有修改。
- 删除：表示该接口在此次版本已经删除。
- 退出声明：表示该接口自作出退出声明的版本起停止演进，且在声明一年后退出并删除。

<table><tbody>
<tr><td align="center" valign="middle"><strong>类名/API原型</strong></td><td width="100" align="center" valign="middle"><strong>变更类别</strong></td><td align="center" valign="middle"><strong>变更说明</strong></td><td width="90" align="center" valign="middle"><strong>变更版本</strong></td></tr>
<tr><td><a href="./01_full_retrieval/08_AscendIndexFlat.md#search-with-selector"><code>AscendIndexFlat::search_with_selector</code></a></td><td>新增</td><td>支持批内共享IDSelector过滤，优化Bitmap接入；支持单设备及多设备完整副本。</td><td>26.3.0</td></tr>
<tr><td><a href="./01_full_retrieval/09_AscendIndexFlatConfig.md#flat-shard-mode"><code>AscendIndexFlatConfig</code></a></td><td>修改</td><td>构造函数新增默认参数<code>bool isShard = true</code>及成员<code>shard</code>，false启用完整副本；多设备副本依赖已有<code>MX_INDEX_MULTITHREAD=1</code>开关。修改配置结构后需重新编译使用方。</td><td>26.3.0</td></tr>
<tr><td valign="middle"><code>AscendIndexIVFConfig</code> / <code>AscendIndexIVFPQConfig</code></td><td width="100" align="center" valign="middle">修改</td><td valign="middle">将 large-nlist 训练相关字段（<code>trainSamplesPerList</code>、<code>maxTrainSamples</code>、<code>pqNiter</code>、<code>useDistributedCoarse</code>）从 <code>AscendIndexIVFConfig</code> 下沉到 <code>AscendIndexIVFPQConfig</code> 末尾，恢复派生 IVF config（IVFFlat / IVFSQ / IVFRaBitQ）的公开 POD 布局。Fixes #133。</td><td width="90" align="center" valign="middle">26.2.0</td></tr>
<tr><td valign="middle">AscendIndexCluster的<a href="./01_full_retrieval/02_AscendIndexCluster.md#init接口">Init</a></td><td width="100" align="center" valign="middle">修改</td><td valign="middle">AscendIndexCluster算法Init接口resourceSize变量使用默认值128MB。</td><td width="90" align="center" valign="middle">6.0.RC2</td></tr>
<tr><td valign="middle">AscendIndexBinaryFlat的AscendIndexBinaryFlat构造函数</td><td width="100" align="center" valign="middle">修改</td><td valign="middle">AscendIndexBinaryFlat构造函数新增参数usedFloat，用于设置入库为二进制、检索特征为float类型的检索方式（search接口）的性能提升。</td><td width="90" align="center" valign="middle">6.0.RC2</td></tr>
<tr><td valign="middle">AscendIndexBinaryFlat的<a href="./02_approximate_retrieval/01_AscendIndexBinaryFlat.md#search接口">search接口</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">AscendIndexBinaryFlat新增入库特征为二进制特征，检索特征为float类型的检索方式。</td><td width="90" align="center" valign="middle">6.0.RC2</td></tr>
<tr><td valign="middle">AscendIndexInt8Flat的<a href="./01_full_retrieval/07_AscendIndexInt8FlatConfig.md#ascendindexint8flatconfig">AscendIndexInt8FlatConfig</a>（表2）</td><td width="100" align="center" valign="middle">修改</td><td valign="middle">“resourceSize”配置的值不超过16 \* 1024MB（16 \* 1024 \* 1024 \* 1024 Byte）。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexInt8Flat的<a href="./01_full_retrieval/07_AscendIndexInt8FlatConfig.md#ascendindexint8flatconfig">AscendIndexInt8FlatConfig</a>（表3）</td><td width="100" align="center" valign="middle">修改</td><td valign="middle">“resourceSize”配置的值不超过16 \* 1024MB（16 \* 1024 \* 1024 \* 1024 Byte）。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/01_AscendIndexTS.md#init接口">Init</a></td><td width="100" align="center" valign="middle">修改</td><td valign="middle">修改“maxFeatureRowCount”参数约束。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexInt8Flat的<a href="./01_full_retrieval/06_AscendIndexInt8Flat.md#setpagesize接口">setPageSize</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">设置该AscendIndexInt8Flat在search时一次性连续计算底库的block数量。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/01_AscendIndexTS.md#initwithextraval接口">InitWithExtraVal</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">实例带附加属性的初始化函数。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/01_AscendIndexTS.md#addwithextraval接口">AddWithExtraVal</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">添加附加属性特征接口。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/01_AscendIndexTS.md#getbasebyrangewithextraval接口">GetBaseByRangeWithExtraVal</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">基于范围查询带附加属性的底库。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/01_AscendIndexTS.md#getextravalattrbylabel接口">GetExtraValAttrByLabel</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">获取指定Label特征的属性。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/03_ExtraValAttr.md#extravalattr">ExtraValAttr</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">附加属性信息。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/04_ExtraValFilter.md#extravalfilter">ExtraValFilter</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">附加属性过滤器。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexBinaryFlat的<a href="./02_approximate_retrieval/01_AscendIndexBinaryFlat.md#setremovefast接口">setRemoveFast</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">AscendIndexBinaryFlat设置是否快速删除底库中的向量。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle"><a href="./02_approximate_retrieval/11_AscendIndexVStar.md#ascendindexvstar">AscendIndexVStar</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">新增AscendIndexVStar新算法。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle"><a href="./02_approximate_retrieval/12_AscendIndexGreat.md#ascendindexgreat">AscendIndexGreat</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">新增AscendIndexGreat新算法。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexIVFSQT的<a href="./02_approximate_retrieval/09_AscendIndexIVFSQT.md#setsearchparams接口">setSearchParams</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">设置影响检索精度和性能的参数。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexIVFSQT的<a href="./02_approximate_retrieval/09_AscendIndexIVFSQT.md#setnumprobes接口">setNumProbes</a></td><td width="100" align="center" valign="middle">退出声明</td><td valign="middle">预计2025年9月废除，请使用setSearchParams。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexIVFSQT的<a href="./02_approximate_retrieval/09_AscendIndexIVFSQT.md#updatetparams接口">updateTParams</a></td><td width="100" align="center" valign="middle">退出声明</td><td valign="middle">预计2025年9月废除，请使用setSearchParams。</td><td width="90" align="center" valign="middle">6.0.RC3</td></tr>
<tr><td valign="middle">AscendIndexTS的<a href="./03_attribute_filtering-based_retrieval/01_AscendIndexTS.md#setsavehostmemory接口">SetSaveHostMemory</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">设置使用节约host内存模式的接口。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
<tr><td valign="middle">AscendIndex的<a href="./01_full_retrieval/01_AscendIndex.md#add接口">add</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">Flat算法新增支持FP16数据底库入库函数。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
<tr><td valign="middle">AscendIndex的<a href="./01_full_retrieval/01_AscendIndex.md#add_with_ids接口">add_with_ids</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">Flat算法新增支持FP16数据底库带id入库函数。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
<tr><td valign="middle">AscendIndex的<a href="./01_full_retrieval/01_AscendIndex.md#search接口">search</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">Flat算法新增支持FP16数据检索函数。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
<tr><td valign="middle">AscendIndexFlat<a href="./01_full_retrieval/08_AscendIndexFlat.md#search_with_masks接口">search_with_masks</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">Flat算法新增支持FP16数据带mask检索函数。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
<tr><td valign="middle">AscendIndexIVFSP的<a href="./02_approximate_retrieval/05_AscendIndexIVFSP.md#ascendindexivfsp">AscendIndexIVFSP</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">共享码本的构造函数。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
<tr><td valign="middle">AscendIndexIVFSP的<a href="./02_approximate_retrieval/05_AscendIndexIVFSP.md#savealldata接口">saveAllData</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">存储IVFSP数据至内存中。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
<tr><td valign="middle">AscendIndexIVFSP的<a href="./02_approximate_retrieval/05_AscendIndexIVFSP.md#loadalldata接口">loadAllData</a></td><td width="100" align="center" valign="middle">新增</td><td valign="middle">从内存中恢复IVFSP。</td><td width="90" align="center" valign="middle">6.0.0</td></tr>
</tbody></table>

## 调用流程与继承关系<a name="ZH-CN_TOPIC_0000001506615153"></a>

> [!NOTE]
>Index SDK特征检索组件的C++接口遵循开源的Faiss接口的异常处理机制，故用户必须在**try**/**catch**语句块内进行调用以及异常处理，具体的处理范例请参见[代码参考](../09_appendix.md#代码参考)中的处理方式，防止在使用的过程中出现异常抛出导致程序退出的情况。

检索接口调用的基本流程如[图1 检索接口调用的基本流程](#fig7270141171511)所示。

**图 1**  检索接口调用的基本流程<a id="fig7270141171511"></a>

![检索接口基本调用流程示意图：构造Index后判断是否需要train，训练数据（若需），接着Add底库数，最后search检索数据再析构Index对象](../figures/8-3-2-2-图片编码接口调用流程.png)

特征检索继承Faiss中的Index，并支持多种检索Index，提供建库、查询、删库等接口，对于各个对象间的继承关系如[图2 部分AscendIndexConfig间继承关系](#fig1028942114236)、[图3 部分AscendIndex间继承关系](#fig13557318153512)所示。

**图 2**  部分AscendIndexConfig间继承关系<a id="fig1028942114236"></a>
![AscendIndexConfig配置类继承关系图：AscendIndexIVFConfig、AscendIndexIVFPQConfig等配置类由公共基类派生并复用公共字段](../figures/部分AscendIndexConfig间继承关系.png "部分AscendIndexConfig间继承关系")

**图 3**  部分AscendIndex间继承关系<a id="fig13557318153512"></a>
![AscendIndex子类继承关系图：AscendIndex继承Faiss的Index基类，AscendIndexFlat、AscendIndexIVF等检索类由此派生](../figures/部分AscendIndex间继承关系.png "部分AscendIndex间继承关系")

> [!NOTE]
>
>- 由于部分特征检索的输入为指针类型的输入，请用户确保此类指针为合法值，以防止特征检索的运行过程中可能产生的越界读写等潜在风险和问题。此外，特征检索是助力昇腾AI处理器完成向量检索计算，因此输入的Device ID需要用户确保为合法值，否则可能因为连接设备侧失败导致功能失效。
>- [Faiss](https://github.com/facebookresearch/faiss)是在业界使用非常广泛的向量检索加速库，为了便于生态用户将向量检索聚类业务快速从CPU/GPU平台迁移到昇腾平台，昇腾平台众多算法的基类AscendIndex继承自faiss::Index类，faiss::Index类中d、ntotal等成员变量为public，在使用AscendIndex和AscendIndexInt8各子类过程中，请勿直接修改此类public成员变量。
>- 本文档不再描述基类faiss::Index的成员函数和变量。
>- 关于Config类中的resourceSize变量，其作用是预留特征检索过程存储中间结果的内存大小，单位为Byte，当底库特征较大（如超过300万）且查询请求数较大时需要调大，避免检索过程中因申请临时内存导致性能抖动（衰退），建议设置为1024 \* 1024 \* 1024Byte。
> 创建新的Index时，将会与已申请的resources进行对比，如存在差异则会释放原有内存资源并参照最新Index的resources重新申请，建议保持Index整体的resources值一致。
>- 用户可以通过设置“MX\_INDEX\_SYNCHRONIZE\_STREAM\_TIME”环境变量设置算子执行的超时时间，单位为“ms”，取值范围\[60000, 1800000\]，默认为“300000”。

## 头文件列表说明<a name="ZH-CN_TOPIC_0000001698168801"></a>

**表 1**  头文件列表

<table><tbody>
<tr><td align="center" valign="middle"><strong>头文件名称</strong></td><td align="center" valign="middle"><strong>所在目录</strong></td><td align="center" valign="middle"><strong>用途</strong></td></tr>
<tr><td valign="middle">AscendCloner.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">该头文件提供了将NPU上的检索Index资源拷贝到CPU侧Faiss的操作，拷贝过程发生在内存中，原始NPU的Index上加载的数据会被拷贝到CPU侧的内存中，方便用户在CPU上使用相同的底库执行检索。</td></tr>
<tr><td valign="middle">AscendClonerOptions.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">AscendClonerOptions提供配置选项。</td></tr>
<tr><td valign="middle">AscendIndex.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">AscendIndex作为特征检索组件中的大部分检索的Index的基类，向上承接Faiss，向下为特征检索中的其他Index定义接口。</td></tr>
<tr><td valign="middle">AscendIndexBinaryFlat.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">AscendIndexBinaryFlat.h是汉明距离的接口类，定义汉明距离对外接口。</td></tr>
<tr><td valign="middle">AscendIndexCluster.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">AscendIndexCluster对外接口。</td></tr>
<tr><td valign="middle">AscendIndexFlat.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">该类主要提供Flat-FP16的对外接口。</td></tr>
<tr><td valign="middle">AscendIndexIVF.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">AscendIndexIVF是近似检索的基类，不能直接使用。</td></tr>
<tr><td valign="middle">AscendIndexIVFSP.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">该类提供IVFSP的对外接口，核心接口包括add、add_with_ids、search和search_with_filter。</td></tr>
<tr><td valign="middle">AscendIndexIVFSQ.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">IVFSQ对外接口，包括train、copyto、copyfrom、构造函数。</td></tr>
<tr><td valign="middle">AscendIndexInt8.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">AscendIndex作为特征检索组件中的int8类型的Index的基类，向上承接Faiss，向下为特征检索中的IndexInt8Flat定义接口。</td></tr>
<tr><td valign="middle">AscendIndexInt8Flat.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">该类主要提供Flat-Int8的对外接口。</td></tr>
<tr><td valign="middle">AscendIndexSQ.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">SQ检索的对外接口定义。</td></tr>
<tr><td valign="middle">AscendIndexTS.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">时空库对外接口，包括了汉明、Int8Flat、FP16Flat三种算法。</td></tr>
<tr><td valign="middle">AscendMultiIndexSearch.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">提供多Index检索的对外接口。</td></tr>
<tr><td valign="middle">AscendNNInference.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">神经网络降维对外接口。</td></tr>
<tr><td valign="middle">AscendIndexIVFSQT.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/custom</td><td valign="middle">包含降维算法带有模糊聚类功能的三级近似检索IVFSQ算法，将每个聚类簇再进行聚类，先根据一级聚类结果选出nprobe个簇，再在这些簇的所有二级聚类簇中选出l2nprobe个簇，再进行精搜。</td></tr>
<tr><td valign="middle">IReduction.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/custom</td><td valign="middle">IReduction是特征检索组件中降维方法的统一接口，目前支持<strong>PCAR</strong>和<strong>NN</strong>两种降维算法。</td></tr>
<tr><td valign="middle">AscendIndexCagra.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle"><a href="./02_approximate_retrieval/18_AscendIndexCagra.md">CAGRA构图与检索接口及配置</a>，提供Init、Train/Add、Search、Reset和图导出，兼容已有图检索入口。</td></tr>
<tr><td valign="middle">Version.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/utils</td><td valign="middle">获取版本信息接口。</td></tr>
<tr><td valign="middle">ErrorCode.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/device/include</td><td valign="middle">包含Index SDK错误码信息。</td></tr>
<tr><td valign="middle">IndexILFlat.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/device/include</td><td valign="middle">IndexILFlat对外接口定义。</td></tr>
<tr><td valign="middle">IndexIL.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/device/include</td><td valign="middle">IndexILFlat的基类，不能直接使用。</td></tr>
<tr><td valign="middle">AscendIndexGreat.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">Great检索的对外接口定义。</td></tr>
<tr><td valign="middle">AscendIndexVStar.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">VStar检索的对外接口定义。</td></tr>
<tr><td valign="middle">AscendIndexMixSearchParams.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">VStar和Great检索所需的参数结构体对外头文件。</td></tr>
<tr><td valign="middle">AscendIndexIVFFlat.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">IVFFlat检索的对外接口，核心接口包括train、add、search和search_with_filter。</td></tr>
<tr><td valign="middle">AscendIndexIVFPQ.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">IVFPQ检索的对外接口，核心接口包括train、add、search和search_with_filter。</td></tr>
<tr><td valign="middle">AscendIndexIVFRaBitQ.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">IVFRaBitQ检索的对外接口，核心接口包括train、add、search和search_with_filter。</td></tr>
<tr><td valign="middle">AscendIDSelectorRoaring.h</td><td valign="middle">${mxIndex_install_path}/mxIndex/include/faiss/ascend/</td><td valign="middle">基于Roaring Bitmap的IDSelector对外头文件，用于批内共享ID过滤。</td></tr>
</tbody></table>

> [!NOTE]
>$\{mxIndex\_install\_path\}表示Index SDK的安装路径。
