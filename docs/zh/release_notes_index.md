# 版本说明

## 关键特性

- Flat算法支持IDSelector过滤检索，数据量级（10万+），向量维度（4096），TOPK=30，度量方式为内积（IP）。
- Cagra构图算法适配NPU加速。
- Flat和Int8Flat算法适配Ascend 950PR系列产品。
- IVFRabitQ算法支持检索过滤功能。

## 版本配套说明

### 产品版本信息

<table><tbody><tr><th class="firstcol" valign="top" width="25%"><p>产品名称</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p><span>Index SDK</span></p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>产品版本</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>26.3.0</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>版本类型</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>Release版本</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>维护周期</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>参考<a href="https://gitcode.com/Ascend/IndexSDK/blob/master/README.md#%E7%89%88%E6%9C%AC%E7%BB%B4%E6%8A%A4%E7%AD%96%E7%95%A5">维护策略</a></p>
</td>
</tr>
</tbody>
</table>

### 相关产品版本配套说明

**表 1** Index SDK软件版本配套表

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>产品名称</p>
</th>
<th class="cellrowborder" valign="top" width="75%"><p>版本</p>
</th>
</tr>
</thead>
<tbody><tr><td class="cellrowborder" valign="top" width="25%"><p>Index SDK</p>
</td>
<td class="cellrowborder" valign="top" width="75%"><p>26.3.0</p>
</td>
</tr>
<tr><td class="cellrowborder" valign="top" width="25%"><p>Ascend HDK</p>
</td>
<td class="cellrowborder" valign="top" width="75%"><p>26.3.0</p>
</td>
</tr>
<tr><td class="cellrowborder" valign="top" width="25%"><p>CANN</p>
</td>
<td class="cellrowborder" valign="top" width="75%"><p>9.3.0</p>
</td>
</tr>
</tbody>
</table>

## 版本兼容性说明

> [!NOTE]
>
> 本节表格中“/”表示不可配套，“Y”表示可配套。

**表 2** Index SDK与CANN版本兼容

<table style="table-layout: fixed; width: 750px; text-align:center">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">Index SDK</th>
      <th colspan="4">CANN版本</th>
    </tr>
    <tr>
      <th>9.0.0</th>
      <th>9.1.0</th>
      <th>9.2.0</th>
      <th>9.3.0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.0</td>
      <td>Y</td>
      <td>/</td>
      <td>/</td>
      <td>/</td>
    </tr>
    <tr>
      <td>26.1.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>/</td>
      <td>/</td>
    </tr>
    <tr>
      <td>26.2.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>/</td>
    </tr>
    <tr>
      <td>26.3.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

**表 3** Index SDK与Ascend HDK版本兼容

<table style="table-layout: fixed; width: 750px; text-align:center">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">Index SDK</th>
      <th colspan="4">Ascend HDK版本</th>
    </tr>
    <tr>
      <th>26.0.0</th>
      <th>26.1.0</th>
      <th>26.2.0</th>
      <th>26.3.0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.0</td>
      <td>Y</td>
      <td>/</td>
      <td>/</td>
      <td>/</td>
    </tr>
    <tr>
      <td>26.1.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>/</td>
      <td>/</td>
    </tr>
    <tr>
      <td>26.2.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>/</td>
    </tr>
    <tr>
      <td>26.3.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

## 版本使用注意事项

无。

## 更新说明

### 新增特性说明

**Index SDK**

- Flat算法支持IDSelector过滤检索，数据量级（10万+），向量维度（4096），TOPK=30，度量方式为内积（IP）。
- Cagra构图算法适配NPU加速。
- Flat和Int8Flat算法适配Ascend 950PR系列产品。
- IVFRabitQ算法支持检索过滤功能。

### 关键特性变更

**Index SDK**

- 不涉及关键特性变更。

### 业务接口变更

**Index SDK**

- 新增AscendIndexFlat::search_with_selector接口，支持批内共享IDSelector过滤，优化Bitmap接入；支持单设备及多设备完整副本。
- 修改AscendIndexFlatConfig：构造函数新增默认参数`bool isShard = true`及成员`shard`，false启用完整副本；多设备副本依赖已有的`MX_INDEX_MULTITHREAD=1`。

### 已解决的问题

- 修复FastDeleteFeatureByIndice接口调用后复用已删除位置添加特征内存上涨的问题。
- 修复TS-INT8Cos场景get接口获取结果有误的问题。

### 遗留问题

无。

## 升级影响

### 升级过程对现行系统的影响

无。

### 升级后对现行系统的影响

无。

## 版本配套文档

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>文档名称</p>
</th>
<th class="cellrowborder" valign="top" width="50%"><p>内容简介</p>
</th>
<th class="cellrowborder" valign="top" width="25%"><p>更新说明</p>
</th>
</tr>
</thead>
<tbody><tr><td class="cellrowborder" valign="top" width="25%"><p>《Index SDK 26.3.0用户指南》</p>
</td>
<td class="cellrowborder" valign="top" width="50%"><p>主要包括Index SDK的使用流程、算法介绍、算子生成说明、API接口说明以及其他常用的操作。</p>
</td>
<td class="cellrowborder" valign="top" width="25%"><p>详见《<a href="00_menu_indexsdk.md">Index SDK 26.3.0用户指南</a>》。</p>
</td>
</tr>
</tbody>
</table>

## 病毒扫描结果

病毒扫描通过。

## 漏洞修补列表

无。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-15 | 第一次正式发布。 |
