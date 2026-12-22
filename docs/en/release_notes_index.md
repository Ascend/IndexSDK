# Release Notes

## Key Features

- The Flat algorithm supports IDSelector filtering, with a data volume of 100,000+ vectors, 4096 dimensions, topK=30, and the inner product (IP) metric.
- The Cagra graph construction algorithm is adapted for NPU acceleration.
- The Flat and Int8Flat algorithms are adapted for Atlas 950PR products.
- The IVFRabitQ algorithm supports filtered retrieval.

## Version Information

### Product Version Information

<table><tbody><tr><th class="firstcol" valign="top" width="25%"><p>Product Name</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>Index SDK</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>Product Version</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>26.3.0</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>Version Type</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>Release Version</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>Maintenance Period</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>For details, see the <a href="../../README_en.md#-version-maintenance-strategy">Maintenance Policy</a>.</p>
</td>
</tr>
</tbody>
</table>

### Related Product Version Compatibility

**Table 1**  Index SDK Software Version Compatibility

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>Product Name</p>
</th>
<th class="cellrowborder" valign="top" width="75%"><p>Version</p>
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

## Version Compatibility

> [!NOTE]
>
> In the tables in this section, "/" indicates that the versions are incompatible, and "Y" indicates that the versions are compatible.

**Table 2**  Index SDK and CANN Version Compatibility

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
      <th colspan="4">CANN Version</th>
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

**Table 3**  Index SDK and Ascend HDK Version Compatibility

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
      <th colspan="4">Ascend HDK Version</th>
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

## Important Usage Notes

None.

## Update Notes

### New Features

**Index SDK**

- The Flat algorithm supports IDSelector filtering, with a data volume of 100,000+ vectors, 4096 dimensions, topK=30, and the inner product (IP) metric.
- The Cagra graph construction algorithm is adapted for NPU acceleration.
- The Flat and Int8Flat algorithms are adapted for Atlas 950PR products.
- The IVFRabitQ algorithm supports filtered retrieval.

### Key Feature Changes

**Index SDK**

- No key feature changes are involved.

### Service Interface Changes

**Index SDK**

- Added the AscendIndexFlat::search_with_selector API, which supports batch-shared IDSelector filtering and optimized Bitmap access, for both single-device and multi-device full-replica modes.
- Modified AscendIndexFlatConfig: the constructor adds a default parameter `bool isShard = true` and a member `shard`; setting it to false enables the full-replica mode. Multi-device replicas depend on the existing `MX_INDEX_MULTITHREAD=1` switch. Recompile the caller after changing the configuration structure.

### Resolved Issues

- Fixed the memory growth issue when features are added to deleted positions after the FastDeleteFeatureByIndice API is called.
- Fixed the incorrect results returned by the get API in the TS-INT8Cos scenario.

### Known Issues

None

## Upgrade Impact

### Impact on the System During the Upgrade

None

### Impact on the System After the Upgrade

None

## Documentation

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>Document Name</p>
</th>
<th class="cellrowborder" valign="top" width="50%"><p>Description</p>
</th>
<th class="cellrowborder" valign="top" width="25%"><p>Update Notes</p>
</th>
</tr>
</thead>
<tbody><tr><td class="cellrowborder" valign="top" width="25%"><p>Index SDK 26.3.0 User Guide</p>
</td>
<td class="cellrowborder" valign="top" width="50%"><p>Mainly includes the Index SDK usage process, algorithm descriptions, operator generation instructions, API descriptions, and other commonly used operations.</p>
</td>
<td class="cellrowborder" valign="top" width="25%"><p>For details, see the <a href="00_menu_indexsdk.md">Index SDK 26.3.0 User Guide</a>.</p>
</td>
</tr>
</tbody>
</table>

## Virus Scan Results

Virus scan passed.

## Vulnerability Fixes

None

## Revision History

| Document Version | Release Date | Change Description |
| --- | --- | --- |
| 01 | 2026-12-15 | First official release. |
