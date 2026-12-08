// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "torch_npu/csrc/toolkit/profiler/inc/report_object_pool.h"

namespace torch_npu {
namespace toolkit {
namespace profiler {

// Single definition in npu_profiler.so (see report_object_pool.h).
template class ReportObjectPool<OpRangeData>;
template class ReportObjectPool<OpMarkData>;
template class ReportObjectPool<MemoryData>;

std::unique_ptr<BaseReportData> ReportPoolAcquire(ReportPoolId id) {
  switch (id) {
    case ReportPoolId::kOpRangeData:
      return ReportObjectPool<OpRangeData>::Instance().Acquire();
    case ReportPoolId::kOpMarkData:
      return ReportObjectPool<OpMarkData>::Instance().Acquire();
    case ReportPoolId::kMemoryData:
      return ReportObjectPool<MemoryData>::Instance().Acquire();
  }
  return nullptr;
}

void ReportPoolRelease(std::unique_ptr<BaseReportData> data) {
  if (data == nullptr) {
    return;
  }
  // route by the constructor-stamped type_; non-pooled types are destroyed
  switch (data->type_) {
    case FwkDataType::OP_RANGE_DATA:
      ReportObjectPool<OpRangeData>::Instance().Release(ReportObjectPool<OpRangeData>::Downcast(std::move(data)));
      break;
    case FwkDataType::OP_MARK_DATA:
      ReportObjectPool<OpMarkData>::Instance().Release(ReportObjectPool<OpMarkData>::Downcast(std::move(data)));
      break;
    case FwkDataType::MEMORY_DATA:
      ReportObjectPool<MemoryData>::Instance().Release(ReportObjectPool<MemoryData>::Downcast(std::move(data)));
      break;
    default:
      break;
  }
}

size_t ReportPoolHeapExceedCount(ReportPoolId id) {
  switch (id) {
    case ReportPoolId::kOpRangeData:
      return ReportObjectPool<OpRangeData>::Instance().HeapExceedCount();
    case ReportPoolId::kOpMarkData:
      return ReportObjectPool<OpMarkData>::Instance().HeapExceedCount();
    case ReportPoolId::kMemoryData:
      return ReportObjectPool<MemoryData>::Instance().HeapExceedCount();
  }
  return 0;
}

void ReportPoolAbandon(ReportPoolId id) {
  switch (id) {
    case ReportPoolId::kOpRangeData:
      ReportObjectPool<OpRangeData>::Instance().Abandon();
      break;
    case ReportPoolId::kOpMarkData:
      ReportObjectPool<OpMarkData>::Instance().Abandon();
      break;
    case ReportPoolId::kMemoryData:
      ReportObjectPool<MemoryData>::Instance().Abandon();
      break;
  }
}

} // namespace profiler
} // namespace toolkit
} // namespace torch_npu
