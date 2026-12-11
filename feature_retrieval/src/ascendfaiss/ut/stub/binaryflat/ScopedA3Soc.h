/*
 * This file is part of the IndexSDK project.
 * Copyright (c) 2026 Huawei Technologies Co.,Ltd.
 *
 * IndexSDK is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef UT_BINARYFLAT_SCOPED_A3_SOC_H
#define UT_BINARYFLAT_SCOPED_A3_SOC_H

#include "common/utils/SocUtils.h"

namespace ascend
{
class ScopedA3Soc
{
   public:
    ScopedA3Soc() : saved_(faiss::ascend::SocUtils::GetInstance().socAttr)
    {
        auto &attr = faiss::ascend::SocUtils::GetInstance().socAttr;
        attr.socType = faiss::ascend::SocUtils::SocType::SOC_910_9382;
        attr.coreNum = 48;
        attr.codeFormType = faiss::ascend::SocUtils::CodeFormatType::FORMAT_TYPE_ND;
    }

    ~ScopedA3Soc() { faiss::ascend::SocUtils::GetInstance().socAttr = saved_; }

    ScopedA3Soc(const ScopedA3Soc &) = delete;
    ScopedA3Soc &operator=(const ScopedA3Soc &) = delete;

   private:
    faiss::ascend::SocUtils::SocAttribute saved_;
};
}  // namespace ascend

#endif
