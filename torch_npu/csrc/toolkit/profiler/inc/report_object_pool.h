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

#include <atomic>
#include <cassert>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#endif

#include "torch_npu/csrc/toolkit/profiler/inc/data_reporter.h"

namespace torch_npu {
namespace toolkit {
namespace profiler {

// Generic two-tier object pool for pooled report data types. T must derive
// from BaseReportData, provide kPoolGlobalCap / kPoolTlsCap /
// kPoolHeapFallbackCap and a ResetForReuse() full cleanup.
//
// Lifecycle: Acquire (business thread) -> ring -> Pop + encode -> Release
// (dumper). Acquire hands out clean objects; caller fields follow.
//
// Bound: in-flight ~ Global + HeapFallback (approximate: Acquire's load-then-add
// can transiently overshoot by the racing-thread count); idle stays <= Global.
// Beyond the bound Acquire returns nullptr (controlled drop, counted).
//
// Conservation: full-ring probe in DataDumper::Report plus TlsCache returning
// slots on thread exit; only an exception between callbacks escapes.
//
// Fork: pthread_atfork resets mtx_ and flags the child, which then bypasses the
// pool (free_list_/TLS may have been copied mid-mutation).
template <typename T>
class ReportObjectPool {
  static_assert(std::is_base_of_v<BaseReportData, T>, "T must derive from BaseReportData");

 public:
  static ReportObjectPool& Instance() {
    // Intentionally leaked (never destroyed): TlsCache destructors run when
    // threads exit, which can happen during/after static destruction; keeping
    // the singleton alive for the whole process makes those destructors safe.
    static ReportObjectPool* inst = new ReportObjectPool();
    return *inst;
  }

  // nullptr only when the hard bound is exceeded (controlled drop, counted);
  // callers must skip the event.
  std::unique_ptr<T> Acquire() {
    // Forked child: free_list_/TLS may have been copied while another thread was
    // mid-mutation, so they cannot be trusted. Bypass the pool and hand out a
    // fresh object; Release destroys it instead of returning it. This mirrors
    // OpNameInterner's child-side degrade to the overflow path.
    if (forked_.load(std::memory_order_relaxed)) {
      auto p = std::make_unique<T>();
      p->ResetForReuse();
      return p;
    }
    auto& tls = tls_pool();
    if (tls.slots.empty()) {
      std::lock_guard<std::mutex> lk(mtx_);
      for (size_t i = 0; i < kRefillBatch && !free_list_.empty(); ++i) {
        tls.slots.push_back(std::move(free_list_.back()));
        free_list_.pop_back();
      }
    }
    std::unique_ptr<T> p;
    if (!tls.slots.empty()) { // hot path: lock-free
      p = std::move(tls.slots.back());
      tls.slots.pop_back();
    } else if (outstanding_.load(std::memory_order_relaxed) < T::kPoolGlobalCap + T::kPoolHeapFallbackCap) {
      p = std::make_unique<T>(); // heap fallback, within the hard bound
    } else {
      heap_exceed_cnt_.fetch_add(1, std::memory_order_relaxed); // counted; the reporter logs the drop (rate-limited)
      return nullptr;
    }
    outstanding_.fetch_add(1, std::memory_order_relaxed);
    p->ResetForReuse();
    return p;
  }

  // Returns the object to the global pool; beyond the cap it is destroyed.
  // mtx_ only guards free_list_.
  void Release(std::unique_ptr<T> data) {
    // Forked child: never touch the inherited pool; just let data be destroyed.
    if (data == nullptr || forked_.load(std::memory_order_relaxed)) {
      return;
    }
    // Provenance guard (debug only): releasing an object that did not come
    // from Acquire would wrap outstanding_ and disable Acquire permanently.
    assert(outstanding_.load(std::memory_order_relaxed) > 0);
    outstanding_.fetch_sub(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(mtx_);
    if (free_list_.size() < T::kPoolGlobalCap) {
      free_list_.push_back(std::move(data));
    }
  }

  size_t HeapExceedCount() const {
    return heap_exceed_cnt_.load(std::memory_order_relaxed);
  }

  // Ring Push failed: the object is destroyed inside Push by its by-value
  // parameter (full ring, quit/uninit, or contention retry exhausted), so only
  // the in-flight count is given back. Must NOT be used on a live object.
  void Abandon() {
    // Forked child: Acquire did not count the object, so nothing to give back.
    if (forked_.load(std::memory_order_relaxed)) {
      return;
    }
    assert(outstanding_.load(std::memory_order_relaxed) > 0);
    outstanding_.fetch_sub(1, std::memory_order_relaxed);
  }

  // type_ <-> concrete type is a constructor-stamped invariant: no RTTI.
  static std::unique_ptr<T> Downcast(std::unique_ptr<BaseReportData> base) {
    return std::unique_ptr<T>(static_cast<T*>(base.release()));
  }

 private:
  ReportObjectPool() {
#if defined(__linux__)
    // Cache this for the atfork child handler: it must not call Instance()
    // (a function-local static with __cxa_guard_) after a fork, where the guard
    // could be held by a thread that no longer exists.
    s_fork_ptr = this;
    // registration failure is ignored
    pthread_atfork(nullptr, nullptr, &ReportObjectPool::ForkChildReset);
#endif
  }

#if defined(__linux__)
  // placement-new resets the lock, which may be held by a thread that does not
  // exist in the child; the fork flag makes Acquire/Release stop trusting the
  // inherited free_list_/TLS, which may have been copied mid-mutation.
  static void ForkChildReset() {
    auto* self = s_fork_ptr;
    if (self == nullptr) {
      return;
    }
    new (&self->mtx_) std::mutex();
    self->forked_.store(true, std::memory_order_relaxed);
  }
#endif

  // On thread exit the leftover slots go back to free_list_ WITHOUT touching
  // outstanding_: refill already decremented them when they entered
  // free_list_, so Release() here would double-decrement and wrap the counter.
  struct TlsCache {
    std::vector<std::unique_ptr<T>> slots;
    TlsCache() {
      slots.reserve(T::kPoolTlsCap);
    }
    ~TlsCache() {
      if (slots.empty() || Instance().forked_.load(std::memory_order_relaxed)) {
        return; // forked child: free_list_ is untrusted, drop the slots
      }
      auto& self = Instance();
      std::lock_guard<std::mutex> lk(self.mtx_);
      for (auto& p : slots) {
        if (self.free_list_.size() < T::kPoolGlobalCap) {
          self.free_list_.push_back(std::move(p));
        }
      }
    }
  };
  static TlsCache& tls_pool() {
    thread_local TlsCache inst;
    return inst;
  }

  static constexpr size_t kRefillBatch = 16;

  std::mutex mtx_;
  std::vector<std::unique_ptr<T>> free_list_;
  std::atomic<size_t> outstanding_{0}; // in flight (Acquire - Release)
  std::atomic<size_t> heap_exceed_cnt_{0}; // drops beyond the bound
  // Set in a forked child: free_list_/TLS/outstanding_ may be mid-mutation, so
  // the pool degrades to plain heap allocation (see Acquire/Release/Abandon).
  std::atomic<bool> forked_{false};
  // Cached at construction so the atfork child handler avoids Instance().
  inline static ReportObjectPool* s_fork_ptr = nullptr;
};

// Acquire runs on business threads (torch_npu lib) and Release on the dumper
// thread (npu_profiler.so): an inline singleton would be instantiated once
// per library (-fvisibility=hidden) and split outstanding_ -- observed in A/B
// as op_range truncated at exactly Global + HeapFallback. So all stateful
// entry points live in report_object_pool.cpp.
//
// New pooled type: add a ReportPoolId value, route it there, and keep the
// extern template + explicit instantiation in sync.
enum class ReportPoolId { kOpRangeData, kOpMarkData, kMemoryData };

// Maps a pooled data type to its pool id. Inline: it is consulted per event on
// the producer hot path, so avoid a cross-TU call. Returns false for non-pooled
// types (so callers can tell "pooled but id unknown" from "not pooled").
inline bool ReportPoolIdOfType(FwkDataType type, ReportPoolId& id)
{
  switch (type) {
    case FwkDataType::OP_RANGE_DATA:
      id = ReportPoolId::kOpRangeData;
      return true;
    case FwkDataType::OP_MARK_DATA:
      id = ReportPoolId::kOpMarkData;
      return true;
    case FwkDataType::MEMORY_DATA:
      id = ReportPoolId::kMemoryData;
      return true;
    default:
      return false;
  }
}


// nullptr = hard bound exceeded. Hand the object to the ring or return it
// via ReportPoolRelease; dropping the unique_ptr leaks the in-flight count.
std::unique_ptr<BaseReportData> ReportPoolAcquire(ReportPoolId id);

// Route an owned object back to its pool by type_; non-pooled types are
// destroyed. Safe for nullptr.
void ReportPoolRelease(std::unique_ptr<BaseReportData> data);

// Ring Push failed and destroyed the object internally: gives back only the
// in-flight count. Paired with a preceding ReportPoolAcquire of the same id.
void ReportPoolAbandon(ReportPoolId id);

size_t ReportPoolHeapExceedCount(ReportPoolId id);

// Forces direct Instance() onto the single explicit instantiation in
// report_object_pool.cpp instead of a per-library copy.
extern template class ReportObjectPool<OpRangeData>;
extern template class ReportObjectPool<OpMarkData>;
extern template class ReportObjectPool<MemoryData>;

} // namespace profiler
} // namespace toolkit
} // namespace torch_npu
