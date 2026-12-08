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

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace torch_npu {
namespace toolkit {
namespace profiler {

// Op name interner: one global copy per distinct name, 4-byte ids on the hot
// path. Bound: 65536 names (~3MB); beyond it Intern returns kOverflowId and
// the event carries the raw string.
//
// Defined in .cpp, not inline: business threads (torch_npu lib) and the
// dumper thread (npu_profiler.so) must share ONE instance or ids split.
//
// Fork: pthread_atfork resets the lock and routes the child to the overflow
// path (an inherited lock held by a dead thread would deadlock, and the table
// may be mid-mutation).
constexpr size_t kInternerMaxNames = 65536;
constexpr uint32_t kOverflowId = 0xFFFFFFFF;

class OpNameInterner {
 public:
  static OpNameInterner& Get();

  // Business threads: TLS hit lock-free, first sight takes the write lock.
  // Ids are stable for the process lifetime; kOverflowId on full table or
  // invalid input.
  uint32_t Intern(const char* s, size_t n);

  // Dumper thread: copies the name out under the shared lock (no pointer
  // escapes it). False on unknown id.
  bool CopyName(uint32_t id, std::string& out) const;

  // Test-only: keeps table-filling tests order-independent. Unsafe while
  // in-flight events hold interned ids.
  void ResetForTest();

 private:
  OpNameInterner();

#if defined(__linux__)
  static void ForkChildReset();
#endif

  uint32_t InternSlow(const char* s, size_t n);

  static uint64_t HashBytes(const char* s, size_t n);

  static constexpr size_t kNameCacheKeyMax = 48; // covers the SSO length

  // TLS direct-mapped entry (POD: no destructor overhead)
  struct NameCacheEntry {
    uint64_t hash{0};
    uint32_t id{0};
    uint32_t len{0};
    char name[kNameCacheKeyMax];
  };
  static constexpr size_t kNameCacheEntries = 256;
  static std::array<NameCacheEntry, kNameCacheEntries>& tls_cache();

  mutable std::shared_mutex mtx_;
  std::deque<std::string> names_; // index == id, grow-only, stable addresses
  std::unordered_map<std::string_view, uint32_t> index_; // views into names_
  // Set in a forked child: a fork that interrupted InternSlow leaves names_ /
  // index_ in an unknown state, so the child routes everything to the
  // overflow path instead of touching the containers.
  std::atomic<bool> forked_{false};
};

} // namespace profiler
} // namespace toolkit
} // namespace torch_npu
