# examples

简体中文 | [English](README_en.md)

## 介绍

**本仓库提供了昇腾Index SDK组件实现的几种常见检索算法的demo**

## gtest安装教程

部分用例需要安装gtest：

```bash
wget https://github.com/google/googletest/archive/refs/tags/release-1.8.1.tar.gz && \
tar xf release-1.8.1.tar.gz && cd googletest-release-1.8.1 && \
cmake -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=/usr/local/gtest . && make -j && make install && \
cd .. && rm -rf release-1.8.1.tar.gz googletest-release-1.8.1
```

## 代码目录结构说明

```bash
.
|-- build.sh
|-- CMakeLists.txt
|-- README.md
|-- TestAscendIReduction.cpp                       # 降维算法NN降维Pcar降维demo
|-- TestAscendIndexAggressTs.cpp                   # 时空库IP距离，带属性过滤 支持组batch demo
|-- TestAscendIndexBinaryFlat.cpp                  # 二值化底库特征汉明距离BinaryFlat算法demo
|-- TestAscendIndexCagra.cpp                       # CAGRA图检索算法demo
|-- TestAscendIndexCluster.cpp                     # FP32 聚类场景AscendCluster算法demo
|-- TestAscendIndexFlat.cpp                        # FP32转FP16 Flat算法暴搜demo
|-- TestAscendIndexGreat.cpp                       # Great近似检索算法demo
|-- TestAscendIndexIVFSP.cpp                       # IVFSP近似检索算法demo
|-- TestAscendIndexIVFSQ.cpp                       # IVFSQ 近似检索算法demo
|-- TestAscendIndexIVFSQT.cpp                      # IVFSQT近似检索算法demo
|-- TestAscendIndexIVFSQTwithCpuFlat.cpp           # IVFSQT粗搜加cpu精搜demo
|-- TestAscendIndexInt8Flat.cpp                    # 底库数据为int8 int8Flat算法暴搜demo
|-- TestAscendIndexInt8FlatWithCPU.cpp             # 底库数据为int8 int8Flat算法CPU同步落盘 demo
|-- TestAscendIndexInt8FlatWithReduction.cpp       # FP32 降维量化为Int8后，int8Flat算法暴搜demo
|-- TestAscendIndexInt8FlatWithSQ.cpp              # FP32 SQ 量化为int8后， 暴搜demo
|-- TestAscendIndexSQ.cpp                          # FP32 SQ 量化为Int8后，反量化SQ算法暴搜demo
|-- TestAscendIndexSQMulPerformance.cpp            # 布控库 IP距离 SQ算法demo
|-- TestAscendIndexTS.cpp                          # 时空库，汉明距离，带属性过滤demo
|-- TestAscendIndexTS_int8Cos.cpp                  # 时空库，int8 cos距离，带属性过滤demo
|-- TestAscendIndexVStar.cpp                       # VStar近似检索算法demo
`-- TestAscendMultiSearch.cpp                      # 多Index批量检索demo
```

注：<br>
```TestAscendIndexIVFSP.cpp``` 需要根据实际情况填写数据集（特征数据、查询数据、groundtruth数据）、码本，所在的目录。<br>
```TestAscendIndexGreat.cpp``` 需要根据实际情况填写数据集（特征数据、查询数据、groundtruth数据）、码本，所在的目录。<br>
```TestAscendIndexVStar.cpp``` 需要根据实际情况填写数据集（特征数据、查询数据、groundtruth数据）、码本，所在的目录。<br>
```TestAscendIReduction.cpp``` 需要根据实际情况填写对应的NN降维模型所在的目录。<br>

## Demo使用说明

1. **请先正确安装Index SDK组件及其依赖的driver、firmware、Ascend toolkit、OpenBLAS、Faiss**

2. 执行build.sh编译demo

    ```bash
    # 查看帮助和可用测试用例
    bash build.sh -h

    # 编译所有测试用例
    bash build.sh

    # 编译指定测试用例（按名称）
    bash build.sh TestAscendIndexFlat

    # 编译指定测试用例（按编号）
    bash build.sh 1
    ```

    也可以使用命令行编译：

    ```bash
    g++ -std=c++11 -march=armv8-a -fPIC -fstack-protector-all \
        -Wno-sign-compare -D_FORTIFY_SOURCE=2 -O3 -Wall -Wextra \
        -DFINTEGER=int -fopenmp \
        -o TestAscendIndexFlat TestAscendIndexFlat.cpp \
        -I/usr/local/Ascend/mxIndex/include \
        -I/usr/local/faiss/include \
        -I/usr/local/gtest/include \
        -I/usr/local/Ascend/driver/include/dvpp/ \
        -L/usr/local/Ascend/mxIndex/host/lib \
        -L/usr/local/faiss/lib \
        -L/usr/local/gtest/lib \
        -L/usr/local/Ascend/driver/lib64/driver \
        -lopenblas -lfaiss -lascendfaiss -lascend_hal -lgtest
    ```

    > [!NOTE]
    > 编译 TestAscendIndexIVFRabitQ.cpp / TestAscendIndexIVFRaBitQSmallAdd.cpp / TestAscendIndexIVFRaBitQBoundary.cpp 需要安装 faiss1.14.1。
    >
    > 小批量入库样例：`./TestAscendIndexIVFRaBitQSmallAdd [ntotal] [nlist] [batch] [nprobe]`，默认 `100000 1024 64 32`。排查显存可设 `ASCENDFAISS_MEM_DEBUG=1`。

3. 设置环境变量与生成算子

    执行如下命令设置环境变量（根据CANN软件包的实际安装路径修改）：

    ```bash
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export LD_LIBRARY_PATH=${MXINDEX_INSTALL_PATH}/host/lib:$LD_LIBRARY_PATH
    ```

    MXINDEX_INSTALL_PATH为Index SDK实际安装路径，本例中为```/usr/local/Ascend/mxIndex```

    生成算子：

    所有算子生成的python文件均在```${MXINDEX_INSTALL_PATH}/tools/```目录下，可执行```-h```参数 查看具体参数意义

    以TestAscendIndexFlat.cpp中需要生成的Flat算子为例, 执行：

    ```bash
    cd ${MXINDEX_INSTALL_PATH}/ops/
    bash custom_opp_{arch}.run

    cd ${MXINDEX_INSTALL_PATH}/tools/
    # 生成aicpu和flat 512维的算子
    ```

    设置算子的环境变量，并将算子移动至算子目录：

    ```bash
    export MX_INDEX_MODELPATH=/usr/local/Ascend/mxIndex-{version}/modelpath/
    mv ${INDEX_INSTALL_PATH}/tools/op_models/* ${MX_INDEX_MODELPATH}
    ```

4. 在build目录中找到对应的二进制可执行文件

    以TestAscendIndexFlat.cpp为例，执行:

    ```bash
    cd examples/build/
    ./TestAscendIndexFlat
    ```

## BM25 原文新增与恢复验收

在 Ascend950PR 环境安装同版本 SDK 和包含 BM25 ACLNN 二进制的自定义算子包，并配置 CANN 运行环境。从源码单独构建算子包时，将 `feature_retrieval/src/ascendfaiss/ops` 作为 CMake 源目录，设置 `-DNPU_TYPE=Ascend950 -DASCEND_TOOLKIT_PATH="$ASCEND_HOME_PATH"`。下载 [BEIR SciFact 原始归档](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)。在仓库根目录执行以下命令。

```bash
cmake -S examples -B examples/build_bm25_managed \
    -DMXINDEX_HOME="$MXINDEX_HOME" -DFAISS_HOME="$FAISS_HOME" -DGTEST_HOME="$GTEST_HOME"
cmake --build examples/build_bm25_managed --target TestAscendIndexBm25Managed -j8
python3 -B examples/bm25_managed_test.py --archive /path/to/scifact.zip \
    --runner examples/build_bm25_managed/TestAscendIndexBm25Managed \
    --device 0 --output /path/to/new_bm25_result --pr-check --timing-rounds 7
```

脚本以 64 篇原文文件首次建库，一次提交另外 16 篇原文。查询从 SciFact 原文和包含新增词的文本开始，对照 `SearchText()` 与 `Search()` 的结果，并检查整批拒绝、幂等重试和全量建库的 Top-K ID、顺序和分数。日志恢复和后台合入分别用新进程重开索引验证。`--pr-check` 额外运行边界用例，并使用完整 SciFact 的 5,183 篇文档和 300 条测试问题，对照增量建库与全量重建的结果，重开后再次验证。

### 分阶段计时与全量重建对照

完成原有正确性验收后，先预热一轮，再计时七轮，交替执行增量和全量重建，且每轮验证 Top-K ID、顺序和分数。计时从同一份已读入内存的原文开始，包含 SDK 分词、索引构建、落盘和设备操作，语料解包、构建程序及 ACL 初始化在计时之外。日志恢复和合入后恢复测量同进程中重新打开索引的 SDK 构造耗时。后台合入等待通过每 1 毫秒检查快照，再用首条查询验证切换。

`TIMING` 行给出各环节的中位数和范围。`COMPARISON` 将以下三种总耗时与同轮的「从 80 篇原文全量重建到首批查询返回」比较，百分比为各轮配对降幅的中位数，正值代表耗时下降。

| 指标 | 时间范围 |
| --- | --- |
| `incremental_update_to_query` | 已有 64 篇底库，从 `Add()` 追加 16 篇到首批查询返回 |
| `incremental_from_empty_to_query` | 从空库开始，建 64 篇底库、追加 16 篇，到首批查询返回 |
| `compaction_update_to_query` | 已有底库，从开始追加到合入后首批查询返回 |

原始样本和汇总分别保存到 `--output` 目录下的 `timing/samples.csv` 和 `timing/timing.json`。
