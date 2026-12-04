# 简介<a name="ZH-CN_TOPIC_0000001668092436"></a>

## Index SDK 简介

**产品背景<a name="section10853119102920"></a>**

随着近些年人工智能技术的发展，可以通过先进的算法模型有效地提取出图像、文本、语音等非结构化数据中的特征表示，即结构化的向量特征。在实际应用场景下，如何快速准确地找出与待查询向量相似的向量已经成为各种智能化应用的重要诉求，这就需要提供一个高效的基于向量特征的检索系统，该系统的核心之一便是高效的检索引擎。

在此背景下，基于华为昇腾平台Index SDK实现了一个高效的向量特征检索引擎，用户可以在此引擎上实现面向应用场景的检索系统。

**产品定义<a name="section0743249122915"></a>**

特征检索（FeatureRetrieval）是基于Faiss开发的昇腾NPU异构检索加速框架，针对高维空间中的海量数据，提供高性能的检索，采用与Faiss风格一致的C++语言结合TBE算子开发，支持ARM和x86\_64平台。特征检索支持的检索库类型分为<b>小库搜索（全量检索）</b>和<b>大库搜索（近似检索）</b>，小库规模通常在30万\~100万条的量级，而大库规模可达到千万甚至亿级别，覆盖支持的特征向量维度从64维到512维等（具体算法略有不同）。

- <b>小库搜索（全量检索）</b>主要实现了Flat、SQ、INT8等暴力检索算法，对于底库中的特征向量采取全量搜索并返回TopK个距离排序结果。
    - INT8算法在特征量化的基础上进行暴力检索，因此也叫“int8flat”（如：算子生成脚本，int8flat\_generate\_model.py）。
    - SQ算法在内部进行量化，因使用8位整型进行量化，因此也叫“SQ8”（如：sq8\_generate\_model.py）。

- <b>大库搜索（近似检索）</b>在Ascend平台基于Faiss特征检索框架和IVF的思路实现了IVFSQ算法，此处IVF与传统的“倒排索引”有所区别，其基本思想是对特征先做聚类，然后通过聚类中心缩小检索范围，是一种用精度换性能的方法。

各算法底层通过Ascend平台加速的TBE或Ascend C算子实现。

除此之外，特征检索还支持属性过滤检索、多Index批量检索和BM25稀疏检索。

- **属性过滤检索**可在底库向量数据入库时添加时间、空间等属性标签，检索时通过指定属性条件，仅对符合条件的底库数据进行检索，实现精准过滤。
- **多Index批量检索**支持用户使用多个Index进行分库并在执行检索时，通过统一的接口，一次检索多个Index底库。

- **BM25 稀疏检索**支持在 Ascend950PR 上执行相关性评分与 Top-K 检索。应用可传入预构建的倒排索引和查询词 ID，也可使用支持批量新增和恢复的原文托管索引。[使用指导](./05_user_guide.md#bm25-稀疏检索)与[API 参考](./api/08_sparse_retrieval/01_AscendIndexBm25.md)提供数据约束和调用步骤。

## 软件架构<a name="ZH-CN_TOPIC_0000001698142841"></a>

Index SDK软件架构如[图1](#fig883164172512)所示，架构图中的关键模块介绍如[表1](#table3548152713258)。

**图 1**  软件架构<a id="fig883164172512"></a>

![](figures/软件架构.png "软件架构")

**表 1** Index SDK模块介绍<a id="table3548152713258"></a>

|模块|说明|
|--|--|
|Index SDK API层|提供兼容Faiss的C++接口，上层应用可以实现入库、查询、删除特征以及训练功能。|
|算法逻辑层|实现检索算法的逻辑流程，当前支持的算法主要包括暴力检索、近似检索以及属性过滤算法等。|
|算子层|基于昇腾平台实现检索算法的加速算子，包括距离计算算子、TopK排序算子以及过滤Mask属性算子等。|

## 学习向导<a name="ZH-CN_TOPIC_0000001698062121"></a>

推荐学习课程：[IndexSDK特征检索入门课程](https://www.hiascend.com/edu/growth/details/310d161ab02c45958f9bc3d8fbbec51e)

**使用流程<a name="section57646464414"></a>**

如[图2](#fig15421350143413)所示，使用Index SDK进行特征检索可分为以下环节。

**图 2** Index SDK使用流程<a id="fig15421350143413"></a>

![](figures/zh-cn_image_0000002148233552.png)

1. 安装部署。
    1. 了解Index SDK支持的产品硬件形态和系统，可参见“[支持的硬件和操作系统](#支持的硬件和操作系统)”。
    2. 了解相关依赖的部署安装，可参见“[安装依赖说明](./04_installation_guide.md#安装依赖说明)”。
    3. 了解并完成Index SDK的安装部署，可参见“[安装Index SDK](./04_installation_guide.md#离线安装)”。

2. 确定检索类型与算法。

    了解Index SDK支持的检索类型和每种检索类型包含的算法，包括各个算法的使用场景，需要生成的算子以及样例介绍。根据自身实际业务分析确定需要使用的检索类型和算法。可参见“[算法介绍](./05_user_guide.md#算法介绍)”。

3. 生成算子。

    生成算法所需要的算子，可参见“[生成算子](./05_user_guide.md#生成算子)”。

4. 调用接口实现算法，得到检索结果，可参见“[API参考](./api/README.md)”。

**使用须知<a name="section46981890503"></a>**

- 当前的Index SDK特征检索（FeatureRetrieval）基于昇腾AI处理器以及开源相似性检索框架Faiss开发和适配，对于任何其他硬件或者异构计算平台的兼容性不在本文档或产品的范围内。
- 现有特征检索资源管理流程在内部调用 aclInit。BM25 绑定调用方已激活的 ACL context，应用按其已有资源管理流程完成 ACL 初始化和设备选择，并保持 context 有效直到 BM25 对象清理完成。具体约束见[BM25 资源生命周期](./api/08_sparse_retrieval/01_AscendIndexBm25.md#调用流程与资源生命周期)。
- 当前单个Index（底库）支持最大库容视具体昇腾AI处理器Device侧内存大小而定，业务侧需要根据实际需求规划Index个数，防止内存超限情形发生。建议单次调用add接口创建Index的数量小于10000个，超过10000个后所产生的内存碎片较多，可能会导致add操作的容量小于预期值。

## 支持的硬件和操作系统<a name="ZH-CN_TOPIC_0000001649663880"></a>

<table><tbody>
<tr><th valign="middle" width="450">产品系列</th><th valign="middle" width="250">产品型号</th><th valign="middle">操作系统版本（仅支持64位的操作系统）</th></tr>
<tr><td rowspan="5" valign="middle" width="450">Atlas推理系列产品</td><td valign="middle" width="250">Atlas 300I Pro推理卡</td><td valign="middle">● CentOS 7.6<br>● openEuler 20.03<br>● openEuler 22.03<br>● openEuler 24.03<br>● Ubuntu 18.04<br>● Ubuntu 20.04<br>● EulerOS 2.12<br>● EulerOS 2.15<br>● KylinOS V10 SP3 2403<br>● KylinOS V11<br>● CTyunOS 23.01<br>● UOS V20</td></tr>
<tr><td valign="middle" width="250">Atlas 300V视频解析卡</td><td valign="middle">● CentOS 7.6<br>● openEuler 20.03<br>● openEuler 22.03<br>● Ubuntu 18.04<br>● Ubuntu 20.04<br>● EulerOS 2.12<br>● UOS V20</td></tr>
<tr><td valign="middle" width="250">Atlas 300V Pro视频解析卡</td><td valign="middle">● CentOS 7.6<br>● openEuler 20.03<br>● openEuler 22.03<br>● openEuler 24.03<br>● Ubuntu 18.04<br>● Ubuntu 20.04<br>● EulerOS 2.12<br>● CTyunOS 23.01<br>● UOS V20</td></tr>
<tr><td valign="middle" width="250">Atlas 300I Duo推理卡</td><td valign="middle">● CentOS 7.6<br>● Ubuntu 18.04<br>● Ubuntu 20.04<br>● EulerOS 2.12<br>● EulerOS 2.15<br>● KylinOS V10 SP3 2403<br>● KylinOS V11<br>● openEuler 24.03<br>● CTyunOS 23.01<br>● UOS V20<br>● UOS V25</td></tr>
<tr><td valign="middle" width="250">Atlas 200I SoC A1核心板</td><td valign="middle">● CentOS 7.6<br>● openEuler 20.03<br>● EulerOS 2.12</td></tr>
<tr></tr>
<tr><td valign="middle" width="450">Atlas A2推理系列产品 <br>说明：Atlas A2推理系列产品支持AscendIndexFlat，AscendIndexInt8Flat算法，AscendIndexTS-FlatIP算法，AscendIndexTS-Int8Cos算法，AscendIndexIVFFlat算法，AscendIndexIVFRaBitQ算法。</td><td valign="middle" width="250">Atlas 800I A2推理服务器</td><td valign="middle">● CentOS 7.6<br>● openEuler 20.03<br>● openEuler 22.03<br>● openEuler 24.03<br>● Ubuntu 18.04<br>● Ubuntu 20.04<br>● Ubuntu 24.04<br>● EulerOS 2.12<br>● EulerOS 2.15<br>● UOS V20<br>● UOS V25<br>● KylinOS V10 SP3<br>● KylinOS V11<br>● BC-Linux_21.10 U4</td></tr>
<tr><td valign="middle" width="450">Atlas A3推理系列产品<br>说明：当前支持AscendIndexFlat算法，AscendIndexTS-FlatIP算法，AscendIndexTS-Int8Cos算法，AscendIndexIVFFlat算法，AscendIndexIVFRaBitQ算法。</td><td valign="middle" width="250">Atlas 800I A3超节点服务器</td><td valign="middle">● Ubuntu 18.04<br>● CUlinux 3.0<br>● KylinOS V10 SP3 2403<br>● KylinOS V11<br>● CTyunOS 4<br>● UOS V25</td></tr>
<tr><td valign="middle" width="450">Ascend 950PR系列产品 <br>说明：当前支持AscendIndexFlat算法，AscendIndexInt8Flat算法，AscendIndexIVFFlat算法，AscendIndexIVFPQ算法，AscendIndexIVFRaBitQ算法，AscendIndexCagra算法。</td><td valign="middle" width="250">● Atlas 350加速卡<br>● Atlas 850超节点<br>● Atlas 650服务器</td><td valign="middle">● openEuler 24.03<br>● Ubuntu 22.04</td></tr>
</tbody></table>
