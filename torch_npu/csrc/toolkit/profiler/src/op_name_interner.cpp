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

#include "torch_npu/csrc/toolkit/profiler/inc/op_name_interner.h"

#include <cstring>
#include <mutex>
#include <new>

#if defined(__linux__)
#include <pthread.h>
#endif

namespace torch_npu {
namespace toolkit {
namespace profiler {

namespace {
#if defined(__linux__)
// Cached at construction so the atfork child handler avoids Get()'s
// function-local static guard (__cxa_guard_) after a fork.
OpNameInterner* g_interner_for_fork = nullptr;
#endif
} // namespace

OpNameInterner& OpNameInterner::Get() {
  static OpNameInterner inst;
  return inst;
}

uint32_t OpNameInterner::Intern(const char* s, size_t n) {
  if (s == nullptr || n == 0) {
    return kOverflowId;
  }
  if (forked_.load(std::memory_order_relaxed)) {
    return kOverflowId; // forked child: table may be mid-mutation
  }
  const uint64_t h = HashBytes(s, n);
  auto& cache = tls_cache();
  auto& slot = cache[h % cache.size()];
  // hash + len + memcmp rules out false hits on collisions
  if (slot.len == n && slot.hash == h && std::memcmp(slot.name, s, n) == 0) {
    return slot.id;
  }
  const uint32_t id = InternSlow(s, n);
  // long names skip the cache (rare)
  if (id != kOverflowId && n <= kNameCacheKeyMax) {
    slot.hash = h;
    slot.id = id;
    slot.len = static_cast<uint32_t>(n);
    std::memcpy(slot.name, s, n);
  }
  return id;
}

bool OpNameInterner::CopyName(uint32_t id, std::string& out) const {
  if (forked_.load(std::memory_order_relaxed)) {
    return false; // forked child: ids refer to the parent's table
  }
  std::shared_lock<std::shared_mutex> lk(mtx_);
  if (id >= names_.size()) {
    return false;
  }
  out.assign(names_[id]); // value copy, lock held for ~ns
  return true;
}

void OpNameInterner::ResetForTest() {
  {
    std::unique_lock<std::shared_mutex> lk(mtx_);
    names_.clear();
    index_.clear();
  }
  forked_.store(false, std::memory_order_relaxed);
  tls_cache().fill(NameCacheEntry{});
}

OpNameInterner::OpNameInterner() {
#if defined(__linux__)
  // Cache this so the atfork child handler avoids Get()'s __cxa_guard_.
  g_interner_for_fork = this;
  // registration failure is ignored
  pthread_atfork(nullptr, nullptr, &OpNameInterner::ForkChildReset);
#endif
}

#if defined(__linux__)
// placement-new resets the lock and flags the child, whose inherited table
// may be mid-mutation (see forked_).
void OpNameInterner::ForkChildReset() {
  auto* self = g_interner_for_fork;
  if (self == nullptr) {
    return;
  }
  new (&self->mtx_) std::shared_mutex();
  self->forked_.store(true, std::memory_order_relaxed);
}
#endif

uint32_t OpNameInterner::InternSlow(const char* s, size_t n) {
  const std::string_view key(s, n);
  // TLS-collision misses usually still hit an already-interned name: look it up
  // under the shared lock so business threads never serialize on the writer.
  {
    std::shared_lock<std::shared_mutex> lk(mtx_);
    auto it = index_.find(key);
    if (it != index_.end()) {
      return it->second;
    }
  }
  std::unique_lock<std::shared_mutex> lk(mtx_);
  auto it = index_.find(key); // another thread may have interned it meanwhile
  if (it != index_.end()) {
    return it->second;
  }
  if (names_.size() >= kInternerMaxNames) {
    return kOverflowId;
  }
  // deque nodes keep stable addresses: index_ views never dangle
  names_.emplace_back(s, n);
  const uint32_t id = static_cast<uint32_t>(names_.size() - 1); // index == id
  index_.emplace(std::string_view(names_.back()), id);
  return id;
}

uint64_t OpNameInterner::HashBytes(const char* s, size_t n) {
  return std::hash<std::string_view>{}(std::string_view(s, n));
}

// Trailing return type: NameCacheEntry is private, and a leading return type
// of an out-of-class definition is outside the class access scope.
auto OpNameInterner::tls_cache() -> std::array<NameCacheEntry, kNameCacheEntries>& {
  thread_local std::array<NameCacheEntry, kNameCacheEntries> inst;
  return inst;
}

} // namespace profiler
} // namespace toolkit
} // namespace torch_npu
