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

#ifndef FXRT_INCLUDE_ACL_PTR_UTILS_H_
#define FXRT_INCLUDE_ACL_PTR_UTILS_H_

#include "acl/acl_rt.h"

namespace fxrt {

// True when the ACL runtime attributes the pointer to host memory: pageable
// and registered host memory (and host NUMA) all report a host location,
// while device HBM reports device. Returns false for nullptr and for pointers
// the runtime cannot attribute. Header-only so both the ABI=0 converter
// island and the ABI=1 torch bridge share one implementation.
inline bool PointerIsOnHost(const void* addr) {
  if (addr == nullptr) {
    return false;
  }
  aclrtPtrAttributes attributes{};
  if (aclrtPointerGetAttributes(addr, &attributes) != ACL_SUCCESS) {
    return false;
  }
  const auto location = attributes.location.type;
  return location == ACL_MEM_LOCATION_TYPE_HOST || location == ACL_MEM_LOCATION_TYPE_UNREGISTERED ||
      location == ACL_MEM_LOCATION_TYPE_HOST_NUMA;
}

} // namespace fxrt

#endif // FXRT_INCLUDE_ACL_PTR_UTILS_H_
