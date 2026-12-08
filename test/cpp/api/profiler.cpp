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

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "torch_npu/csrc/toolkit/profiler/inc/data_dumper.h"
#include "torch_npu/csrc/toolkit/profiler/inc/data_reporter.h"
#include "torch_npu/csrc/toolkit/profiler/inc/op_name_interner.h"
#include "torch_npu/csrc/toolkit/profiler/inc/report_object_pool.h"

namespace torch_npu {
namespace profiler {
namespace {

// ---------------------------------------------------------------------------
// TorchOp hot-path zero-allocation rework tests (interner table / object pool /
// encode restore TLV golden)
// ---------------------------------------------------------------------------

using torch_npu::toolkit::profiler::DataDumper;
using torch_npu::toolkit::profiler::DTypeTag;
using torch_npu::toolkit::profiler::FwkDataType;
using torch_npu::toolkit::profiler::kOverflowId;
using torch_npu::toolkit::profiler::MemoryData;
using torch_npu::toolkit::profiler::OpMarkData;
using torch_npu::toolkit::profiler::OpNameInterner;
using torch_npu::toolkit::profiler::OpRangeData;
using torch_npu::toolkit::profiler::OpRangeDataType;
using torch_npu::toolkit::profiler::ReportObjectPool;
using torch_npu::toolkit::profiler::ReportPoolAbandon;
using torch_npu::toolkit::profiler::ReportPoolAcquire;
using torch_npu::toolkit::profiler::ReportPoolHeapExceedCount;
using torch_npu::toolkit::profiler::ReportPoolId;
using torch_npu::toolkit::profiler::ReportPoolIdOfType;
using torch_npu::toolkit::profiler::ReportPoolRelease;

// Acquire via the production entry point: the pool singleton lives in the
// npu_profiler library, so direct Instance() use would test a different copy.
std::unique_ptr<OpRangeData> AcquirePooled() {
  return ReportObjectPool<OpRangeData>::Downcast(ReportPoolAcquire(ReportPoolId::kOpRangeData));
}

std::unique_ptr<OpMarkData> AcquirePooledMark() {
  return ReportObjectPool<OpMarkData>::Downcast(ReportPoolAcquire(ReportPoolId::kOpMarkData));
}

std::unique_ptr<MemoryData> AcquirePooledMemory() {
  return ReportObjectPool<MemoryData>::Downcast(ReportPoolAcquire(ReportPoolId::kMemoryData));
}

// Drains idle slots (free_list_ + this thread's TLS, bounded by Global + TlsCap)
// so the next Release is the only free entry and the next Acquire is
// deterministic by address. Returns the hoard; the caller must release it.
template <typename T, typename AcquireFn>
std::vector<std::unique_ptr<T>> DrainIdle(AcquireFn acquire) {
  std::vector<std::unique_ptr<T>> hoard;
  const size_t kIdle = T::kPoolGlobalCap + T::kPoolTlsCap;
  for (size_t i = 0; i < kIdle; ++i) {
    auto p = acquire();
    if (p == nullptr) {
      break;
    }
    hoard.push_back(std::move(p));
  }
  return hoard;
}

template <typename T>
void ReleaseHoard(std::vector<std::unique_ptr<T>>& hoard) {
  for (auto& p : hoard) {
    ReportPoolRelease(std::move(p));
  }
}

TEST(OpNameInternerTest, SameNameReturnsStableId) {
  auto& interner = OpNameInterner::Get();
  const std::string name = "aten::intern_stable_test";
  const uint32_t first = interner.Intern(name.data(), name.size());
  const uint32_t second = interner.Intern(name.data(), name.size());
  ASSERT_NE(first, kOverflowId);
  EXPECT_EQ(first, second);
  std::string restored;
  ASSERT_TRUE(interner.CopyName(first, restored));
  EXPECT_EQ(restored, name);
}

TEST(OpNameInternerTest, DistinctNamesReturnDistinctIds) {
  auto& interner = OpNameInterner::Get();
  std::set<uint32_t> ids;
  for (int i = 0; i < 100; ++i) {
    const std::string name = "aten::distinct_test_" + std::to_string(i);
    const uint32_t id = interner.Intern(name.data(), name.size());
    ASSERT_NE(id, kOverflowId);
    ids.insert(id);
  }
  EXPECT_EQ(ids.size(), 100U);
}

TEST(OpNameInternerTest, CopyNameRejectsOutOfRangeId) {
  auto& interner = OpNameInterner::Get();
  std::string out;
  EXPECT_FALSE(interner.CopyName(0x7FFFFFFF, out));
  EXPECT_FALSE(interner.CopyName(kOverflowId, out));
}

TEST(OpNameInternerTest, SsoBoundaryNamesNeverCorrupt) {
  auto& interner = OpNameInterner::Get();
  // SSO inner/outer boundaries (libstdc++ SSO threshold 15B): 156 names
  // interleaved 10k times (unique-name count kept below the table bound); a
  // dangling string_view would surface in the CopyName restore
  for (int iter = 0; iter < 10000; ++iter) {
    for (size_t len : {size_t{1}, size_t{15}, size_t{16}, size_t{17}, size_t{48}, size_t{64}}) {
      const std::string name(len, static_cast<char>('a' + (iter + static_cast<int>(len)) % 26));
      const uint32_t id = interner.Intern(name.data(), name.size());
      ASSERT_NE(id, kOverflowId);
      std::string restored;
      ASSERT_TRUE(interner.CopyName(id, restored));
      ASSERT_EQ(restored, name);
    }
  }
}

TEST(OpNameInternerTest, ConcurrentInternProducesUniqueIds) {
  auto& interner = OpNameInterner::Get();
  constexpr int kThreads = 16;
  constexpr int kIters = 2000;
  std::mutex result_mtx;
  // name -> id: all threads interning the same name must get the same id
  std::unordered_map<std::string, uint32_t> name_to_id;
  std::atomic<int> overflow_count{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < kIters; ++i) {
        // shared names (high contention) + thread-private names (expansion writes)
        const bool shared = (i % 2 == 0);
        const std::string name = shared ? "aten::shared_" + std::to_string(i / 2)
                                        : "aten::thread_" + std::to_string(t) + "_" + std::to_string(i);
        const uint32_t id = interner.Intern(name.data(), name.size());
        if (id == kOverflowId) {
          ++overflow_count;
          continue;
        }
        std::string restored;
        EXPECT_TRUE(interner.CopyName(id, restored));
        EXPECT_EQ(restored, name);
        std::lock_guard<std::mutex> lk(result_mtx);
        auto it = name_to_id.find(name);
        if (it == name_to_id.end()) {
          name_to_id.emplace(name, id);
        } else {
          EXPECT_EQ(it->second, id);
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(overflow_count.load(), 0);
  EXPECT_GT(name_to_id.size(), 0U);
}

TEST(OpRangeDataPoolTest, AcquireReturnsCleanObject) {
  auto data = AcquirePooled();
  ASSERT_NE(data, nullptr);
  // ResetForReuse semantics: end-only and compact/overflow/detail fields are
  // clean; caller-owned fields (start_ns etc.) are assigned right after.
  EXPECT_EQ(data->end_ns, 0);
  EXPECT_EQ(data->name_id, kOverflowId); // sentinel: a name-less encode yields an empty string, not name id=0
  EXPECT_EQ(data->scope, 0);
  EXPECT_EQ(data->input_count, 0);
  EXPECT_EQ(data->shape_overflow, 0);
  for (uint8_t tag : data->input_dtype_tags) {
    EXPECT_EQ(tag, static_cast<uint8_t>(DTypeTag::None));
  }
  for (const auto& sh : data->input_shapes_buf) {
    EXPECT_EQ(sh.rank, -1);
  }
  EXPECT_TRUE(data->stack.empty());
  EXPECT_TRUE(data->module_hierarchy.empty());
  EXPECT_TRUE(data->input_tensors.empty());
  EXPECT_TRUE(data->input_tensorlists.empty());
  EXPECT_TRUE(data->input_scalars.empty());
  EXPECT_TRUE(data->extra_args.empty());
  EXPECT_TRUE(data->input_dtypes_overflow.empty());
  EXPECT_TRUE(data->input_shapes_overflow.empty());
  EXPECT_TRUE(data->name_overflow_.empty());

  ReportPoolRelease(std::move(data)); // return the in-flight slot for later cases / --gtest_repeat
}

TEST(OpRangeDataPoolTest, PooledObjectIsActuallyReused) {
  // A released object must be handed out again by address (recycle, not
  // re-heap-allocate). Drain first: 2500 > global cap (2048) plus TLS
  // residue, so free list and TLS are empty regardless of --gtest_shuffle.
  std::vector<std::unique_ptr<OpRangeData>> hoard;
  hoard.reserve(2500);
  for (int i = 0; i < 2500; ++i) {
    hoard.push_back(AcquirePooled());
    ASSERT_NE(hoard.back(), nullptr);
  }

  auto p1 = AcquirePooled();
  ASSERT_NE(p1, nullptr);
  auto* raw = p1.get();
  ReportPoolRelease(std::move(p1));

  auto p2 = AcquirePooled();
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(p2.get(), raw);

  // Return everything so the in-flight count is restored: a destroyed pooled
  // object keeps its slot, and leaking this hoard would permanently shrink
  // Acquire capacity across --gtest_repeat / later cases.
  ReportPoolRelease(std::move(p2));
  for (auto& p : hoard) {
    ReportPoolRelease(std::move(p));
  }
}

TEST(OpRangeDataPoolTest, ResetForReuseClearsDirtyState) {
  // Fill every field category, Release, then re-Acquire the SAME object and
  // check it was cleaned by ResetForReuse. The pool keeps no fitness filter, so
  // a dirty object is recycled. Drain the pool to exhaustion (bound derived from
  // OpRangeData's caps, no hardcoded count) so that after Release(p1) the next
  // Acquire is guaranteed to hand back p1 itself -- otherwise a lingering
  // free_list/TLS entry could return a different object and mask a missing
  // ResetForReuse field.
  std::vector<std::unique_ptr<OpRangeData>> hoard;
  for (;;) {
    auto p = AcquirePooled();
    if (p == nullptr) {
      break; // pool bound reached: TLS and free_list are empty
    }
    hoard.push_back(std::move(p));
  }
  // Release the hoard on any early return (e.g. ASSERT failure) so a failed
  // case cannot permanently shrink Acquire capacity and cascade into later ones.
  struct HoardGuard {
    std::vector<std::unique_ptr<OpRangeData>>& hoard;
    ~HoardGuard() {
      for (auto& p : hoard) {
        ReportPoolRelease(std::move(p));
      }
    }
  } guard{hoard};

  ASSERT_GE(hoard.size(), 1U); // must own at least one object to reuse
  auto p1 = std::move(hoard.back());
  hoard.pop_back();
  OpRangeData* raw = p1.get();
  p1->end_ns = 777;
  p1->input_count = static_cast<uint8_t>(torch_npu::toolkit::profiler::kOpInputsMax);
  p1->shape_overflow = 1;
  for (auto& tag : p1->input_dtype_tags) {
    tag = static_cast<uint8_t>(c10::ScalarType::Float);
  }
  for (auto& sh : p1->input_shapes_buf) {
    sh.rank = static_cast<int8_t>(torch_npu::toolkit::profiler::kOpShapeMaxRank);
    sh.dims[0] = 12345;
  }
  p1->stack.emplace_back("long_frame_name_to_force_heap_capacity");
  p1->name_overflow_ = "dirty_name";
  ReportPoolRelease(std::move(p1));

  auto p2 = AcquirePooled();
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(p2.get(), raw); // recycled the SAME object: proves ResetForReuse ran on the dirty state
  EXPECT_EQ(p2->end_ns, 0);
  EXPECT_EQ(p2->input_count, 0);
  EXPECT_EQ(p2->shape_overflow, 0);
  for (uint8_t tag : p2->input_dtype_tags) {
    EXPECT_EQ(tag, static_cast<uint8_t>(DTypeTag::None));
  }
  for (const auto& sh : p2->input_shapes_buf) {
    EXPECT_EQ(sh.rank, -1);
  }
  EXPECT_TRUE(p2->name_overflow_.empty());
  EXPECT_TRUE(p2->stack.empty());
  EXPECT_EQ(p2->name_id, kOverflowId);

  ReportPoolRelease(std::move(p2));
  // Remaining hoard is released by `guard` on scope exit.
}

TEST(OpRangeDataPoolTest, HeapFallbackGateDropsControlled) {
  // Once (Global + HeapFallback) objects are in flight, Acquire must return
  // nullptr (controlled drop, anti-OOM over anti-loss) and count the drop.
  const size_t before = ReportPoolHeapExceedCount(ReportPoolId::kOpRangeData);
  std::vector<std::unique_ptr<OpRangeData>> hoard;
  const size_t kBound = OpRangeData::kPoolGlobalCap + OpRangeData::kPoolHeapFallbackCap;
  bool dropped = false;
  for (size_t i = 0; i < kBound + 100; ++i) {
    auto p = AcquirePooled();
    if (p == nullptr) {
      dropped = true;
      break;
    }
    hoard.push_back(std::move(p));
  }
  EXPECT_TRUE(dropped);
  EXPECT_GT(ReportPoolHeapExceedCount(ReportPoolId::kOpRangeData), before);
  for (auto& p : hoard) {
    ReportPoolRelease(std::move(p)); // restore state for later cases
  }
}

TEST(OpRangeDataPoolTest, NonRunningDumperRecyclesInsteadOfLeaking) {
  // Every reject point must recycle: a destroyed pooled object keeps its
  // in-flight slot, shrinking Acquire capacity by one per drop.
  const size_t kBound = OpRangeData::kPoolGlobalCap + OpRangeData::kPoolHeapFallbackCap;
  auto drain = [&]() {
    std::vector<std::unique_ptr<OpRangeData>> hoard;
    for (size_t i = 0; i < kBound + 100; ++i) {
      auto p = AcquirePooled();
      if (p == nullptr) {
        break;
      }
      hoard.push_back(std::move(p));
    }
    const size_t capacity = hoard.size();
    for (auto& p : hoard) {
      ReportPoolRelease(std::move(p)); // restore state for later cases
    }
    return capacity;
  };

  drain(); // warm-up: flush per-thread leftovers so both samples start equal
  const size_t baseline = drain();
  {
    DataDumper dumper; // never Init/Start: start_ stays false
    for (int i = 0; i < 32; ++i) {
      auto p = AcquirePooled();
      ASSERT_NE(p, nullptr);
      dumper.Report(std::move(p));
    }
  }
  EXPECT_EQ(drain(), baseline);
}

TEST(OpRangeDataPoolTest, AbandonGivesBackOnlyTheInFlightCount) {
  // Ring Push failure destroys the object internally, so only the count can
  // be returned; Acquire capacity must stay intact.
  const size_t kBound = OpRangeData::kPoolGlobalCap + OpRangeData::kPoolHeapFallbackCap;
  auto drain = [&]() {
    std::vector<std::unique_ptr<OpRangeData>> hoard;
    for (size_t i = 0; i < kBound + 100; ++i) {
      auto p = AcquirePooled();
      if (p == nullptr) {
        break;
      }
      hoard.push_back(std::move(p));
    }
    const size_t capacity = hoard.size();
    for (auto& p : hoard) {
      ReportPoolRelease(std::move(p));
    }
    return capacity;
  };

  drain(); // warm-up: flush per-thread leftovers
  const size_t baseline = drain();
  for (int i = 0; i < 32; ++i) {
    auto p = AcquirePooled();
    ASSERT_NE(p, nullptr);
    p.reset(); // destroy without returning: as the ring does on Push failure
    ReportPoolAbandon(ReportPoolId::kOpRangeData);
  }
  EXPECT_EQ(drain(), baseline);
}

TEST(OpRangeDataPoolTest, ThreadExitKeepsInFlightCountStable) {
  // A worker that Acquires/Releases once and exits must leave capacity intact:
  // its leftover TLS slots were already counted out when they entered
  // free_list_, so returning them on thread exit must not decrement again.
  const size_t kBound = OpRangeData::kPoolGlobalCap + OpRangeData::kPoolHeapFallbackCap;
  auto drain = [&]() {
    std::vector<std::unique_ptr<OpRangeData>> hoard;
    for (size_t i = 0; i < kBound + 100; ++i) {
      auto p = AcquirePooled();
      if (p == nullptr) {
        break;
      }
      hoard.push_back(std::move(p));
    }
    const size_t capacity = hoard.size();
    for (auto& p : hoard) {
      ReportPoolRelease(std::move(p));
    }
    return capacity;
  };

  drain(); // warm-up: populate free_list_ so a worker refills a full TLS batch
  const size_t baseline = drain();
  for (int i = 0; i < 10; ++i) {
    std::thread worker([]() {
      auto p = AcquirePooled();
      if (p != nullptr) {
        ReportPoolRelease(std::move(p));
      }
    });
    worker.join();
  }
  EXPECT_EQ(drain(), baseline);
}

// ---------------------------------------------------------------------------
// OpMarkData pool / encode
// ---------------------------------------------------------------------------

TEST(OpMarkDataPoolTest, PoolIdRouting) {
  ReportPoolId id = ReportPoolId::kOpRangeData;
  ASSERT_TRUE(ReportPoolIdOfType(FwkDataType::OP_MARK_DATA, id));
  EXPECT_EQ(id, ReportPoolId::kOpMarkData);
}

TEST(OpMarkDataPoolTest, AcquireReturnsCleanObject) {
  auto data = AcquirePooledMark();
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(data->type_, FwkDataType::OP_MARK_DATA);
  EXPECT_EQ(data->time_ns, 0);
  EXPECT_EQ(data->category, 0U);
  EXPECT_EQ(data->correlation_id, 0U);
  EXPECT_EQ(data->thread_id, 0U);
  EXPECT_EQ(data->process_id, 0U);
  EXPECT_TRUE(data->name.empty());
  ReportPoolRelease(std::move(data)); // return the in-flight slot
}

TEST(OpMarkDataPoolTest, PooledObjectIsActuallyReused) {
  auto hoard = DrainIdle<OpMarkData>([]() { return AcquirePooledMark(); });
  auto p1 = AcquirePooledMark();
  ASSERT_NE(p1, nullptr);
  OpMarkData* raw = p1.get();
  ReportPoolRelease(std::move(p1));

  auto p2 = AcquirePooledMark();
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(p2.get(), raw);
  ReportPoolRelease(std::move(p2));
  ReleaseHoard(hoard); // restore capacity for later cases
}

TEST(OpMarkDataPoolTest, DirtyStateIsClearedOnReacquire) {
  auto hoard = DrainIdle<OpMarkData>([]() { return AcquirePooledMark(); });
  auto p1 = AcquirePooledMark();
  ASSERT_NE(p1, nullptr);
  OpMarkData* raw = p1.get();
  p1->time_ns = 123456789;
  p1->category = 7;
  p1->correlation_id = 8;
  p1->thread_id = 9;
  p1->process_id = 10;
  p1->name = "dirty_mark_name";
  ReportPoolRelease(std::move(p1));

  auto p2 = AcquirePooledMark();
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(p2.get(), raw); // same object: proves ResetForReuse ran on Acquire
  EXPECT_EQ(p2->time_ns, 0);
  EXPECT_EQ(p2->category, 0U);
  EXPECT_EQ(p2->correlation_id, 0U);
  EXPECT_EQ(p2->thread_id, 0U);
  EXPECT_EQ(p2->process_id, 0U);
  EXPECT_TRUE(p2->name.empty());
  ReportPoolRelease(std::move(p2));
  ReleaseHoard(hoard);
}

TEST(OpMarkDataEncodeTest, EncodeMatchesLegacyBytes) {
  OpMarkData data;
  data.time_ns = 111;
  data.category = 2;
  data.correlation_id = 3;
  data.thread_id = 4;
  data.process_id = 5;
  data.name = "aten::mark_golden";

  const auto bytes = data.encode();

  // Outer TLV: 2B type (OP_MARK_DATA) + 4B payload length
  ASSERT_GE(bytes.size(), 6U);
  EXPECT_EQ(bytes[0], static_cast<uint8_t>(FwkDataType::OP_MARK_DATA));
  std::vector<uint8_t> expected;
  using torch_npu::toolkit::profiler::encodeFixedData;
  using torch_npu::toolkit::profiler::encodeStrData;
  encodeFixedData<int64_t>({111}, expected);
  encodeFixedData<uint64_t>({2, 3, 4, 5}, expected);
  encodeStrData(static_cast<uint16_t>(torch_npu::toolkit::profiler::OpMarkDataType::NAME), data.name, expected);
  ASSERT_EQ(bytes.size(), expected.size() + 6U);
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), bytes.begin() + 6, bytes.end()));
}

// ---------------------------------------------------------------------------
// MemoryData pool / encode
// ---------------------------------------------------------------------------

TEST(MemoryDataPoolTest, PoolIdRouting) {
  ReportPoolId id = ReportPoolId::kOpRangeData;
  ASSERT_TRUE(ReportPoolIdOfType(FwkDataType::MEMORY_DATA, id));
  EXPECT_EQ(id, ReportPoolId::kMemoryData);
}

TEST(MemoryDataPoolTest, AcquireReturnsCleanObject) {
  auto data = AcquirePooledMemory();
  ASSERT_NE(data, nullptr);
  EXPECT_EQ(data->type_, FwkDataType::MEMORY_DATA);
  EXPECT_EQ(data->ptr, 0);
  EXPECT_EQ(data->time_ns, 0);
  EXPECT_EQ(data->alloc_size, 0);
  EXPECT_EQ(data->total_allocated, 0);
  EXPECT_EQ(data->total_reserved, 0);
  EXPECT_EQ(data->total_active, 0);
  EXPECT_EQ(data->stream_ptr, 0);
  EXPECT_EQ(data->device_type, 0);
  EXPECT_EQ(data->device_index, 0);
  EXPECT_EQ(data->component_type, 0);
  EXPECT_EQ(data->data_type, 0);
  EXPECT_EQ(data->allocator_type, 0);
  EXPECT_EQ(data->thread_id, 0U);
  EXPECT_EQ(data->process_id, 0U);
  ReportPoolRelease(std::move(data)); // return the in-flight slot
}

TEST(MemoryDataPoolTest, DirtyStateIsClearedOnReacquire) {
  auto hoard = DrainIdle<MemoryData>([]() { return AcquirePooledMemory(); });
  auto p1 = AcquirePooledMemory();
  ASSERT_NE(p1, nullptr);
  MemoryData* raw = p1.get();
  p1->ptr = 1;
  p1->time_ns = 2;
  p1->alloc_size = 3;
  p1->total_allocated = 4;
  p1->total_reserved = 5;
  p1->total_active = 6;
  p1->stream_ptr = 7;
  p1->device_type = 8;
  p1->device_index = 9;
  p1->component_type = 10;
  p1->data_type = 11;
  p1->allocator_type = 12;
  p1->thread_id = 13;
  p1->process_id = 14;
  ReportPoolRelease(std::move(p1));

  auto p2 = AcquirePooledMemory();
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(p2.get(), raw); // same object: proves ResetForReuse ran on Acquire
  EXPECT_EQ(p2->ptr, 0);
  EXPECT_EQ(p2->time_ns, 0);
  EXPECT_EQ(p2->alloc_size, 0);
  EXPECT_EQ(p2->total_allocated, 0);
  EXPECT_EQ(p2->total_reserved, 0);
  EXPECT_EQ(p2->total_active, 0);
  EXPECT_EQ(p2->stream_ptr, 0);
  EXPECT_EQ(p2->device_type, 0);
  EXPECT_EQ(p2->device_index, 0);
  EXPECT_EQ(p2->component_type, 0);
  EXPECT_EQ(p2->data_type, 0);
  EXPECT_EQ(p2->allocator_type, 0);
  EXPECT_EQ(p2->thread_id, 0U);
  EXPECT_EQ(p2->process_id, 0U);
  ReportPoolRelease(std::move(p2));
  ReleaseHoard(hoard);
}

TEST(MemoryDataPoolTest, HeapFallbackGateDropsControlled) {
  // High-frequency type: the in-flight bound must still cap memory and count
  // the drop instead of growing without limit.
  const size_t before = ReportPoolHeapExceedCount(ReportPoolId::kMemoryData);
  std::vector<std::unique_ptr<MemoryData>> hoard;
  const size_t kBound = MemoryData::kPoolGlobalCap + MemoryData::kPoolHeapFallbackCap;
  bool dropped = false;
  for (size_t i = 0; i < kBound + 100; ++i) {
    auto p = AcquirePooledMemory();
    if (p == nullptr) {
      dropped = true;
      break;
    }
    hoard.push_back(std::move(p));
  }
  EXPECT_TRUE(dropped);
  EXPECT_GT(ReportPoolHeapExceedCount(ReportPoolId::kMemoryData), before);
  ReleaseHoard(hoard); // restore state for later cases
}

TEST(MemoryDataEncodeTest, EncodeMatchesLegacyBytes) {
  MemoryData data;
  data.ptr = 11;
  data.time_ns = 22;
  data.alloc_size = 33;
  data.total_allocated = 44;
  data.total_reserved = 55;
  data.total_active = 66;
  data.stream_ptr = 77;
  data.device_type = 1;
  data.device_index = 2;
  data.component_type = 3;
  data.data_type = 4;
  data.allocator_type = 5;
  data.thread_id = 88;
  data.process_id = 99;

  const auto bytes = data.encode();

  // Outer TLV: 2B type (MEMORY_DATA) + 4B payload length
  ASSERT_GE(bytes.size(), 6U);
  EXPECT_EQ(bytes[0], static_cast<uint8_t>(FwkDataType::MEMORY_DATA));
  std::vector<uint8_t> expected;
  using torch_npu::toolkit::profiler::encodeFixedData;
  encodeFixedData<int64_t>({11, 22, 33, 44, 55, 66, 77}, expected);
  encodeFixedData<int8_t>({1, 2}, expected);
  encodeFixedData<uint8_t>({3, 4, 5}, expected);
  encodeFixedData<uint64_t>({88, 99}, expected);
  ASSERT_EQ(bytes.size(), expected.size() + 6U);
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), bytes.begin() + 6, bytes.end()));
}

#if defined(__linux__)
TEST(OpNameInternerTest, ForkedChildRoutesToOverflow) {
  // A fork can interrupt InternSlow mid-mutation, so the child must never
  // touch the inherited table: every Intern returns kOverflowId.
  auto& interner = OpNameInterner::Get();
  interner.ResetForTest(); // order-independent under --gtest_shuffle
  const std::string name = "aten::pre_fork_name";
  ASSERT_NE(interner.Intern(name.data(), name.size()), kOverflowId);

  pid_t pid = fork();
  ASSERT_NE(pid, -1);
  if (pid == 0) {
    // Child: no gtest here, only the check result through the exit code.
    const std::string child_name = "aten::post_fork_name";
    const uint32_t id = interner.Intern(child_name.data(), child_name.size());
    std::string out;
    const bool copied = interner.CopyName(0, out);
    _exit((id == kOverflowId && !copied) ? 0 : 1);
  }
  int status = 0;
  pid_t waited = -1;
  // Retry on EINTR so a signal does not turn into a spurious failure.
  while ((waited = waitpid(pid, &status, 0)) == -1 && errno == EINTR) {
  }
  ASSERT_EQ(waited, pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(RingBufferForkTest, ResetForForkChildDropsAndReusable) {
  // The atfork child handler calls ResetForForkChild: afterwards the ring must
  // drop (never expose a queue nobody drains) and stay re-initializable, without
  // blocking on any lock inherited from the parent.
  torch_npu::toolkit::profiler::RingBuffer<int> rb;
  rb.Init(8);
  ASSERT_TRUE(rb.Push(1));
  int value = 0;
  ASSERT_TRUE(rb.Pop(value));
  EXPECT_EQ(value, 1);

  pid_t pid = fork();
  ASSERT_NE(pid, -1);
  if (pid == 0) {
    alarm(10); // blocked on an orphaned lock would be killed by SIGALRM
    rb.ResetForForkChild();
    bool dropped = true;
    for (int i = 0; i < 100000; ++i) {
      if (rb.Push(i)) {
        dropped = false;
        break;
      }
    }
    rb.Init(8); // a ring reset for a fork child must still be re-initializable
    const bool usable = (rb.Push(7) && rb.Pop(value) && value == 7);
    _exit((dropped && usable) ? 0 : 1);
  }
  int status = 0;
  pid_t waited = -1;
  while ((waited = waitpid(pid, &status, 0)) == -1 && errno == EINTR) {
  }
  ASSERT_EQ(waited, pid);
  ASSERT_TRUE(WIFEXITED(status)); // not killed by SIGALRM => did not hang
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
#endif

TEST(OpRangeDataPoolTest, ConcurrentAcquireReleaseKeepsInvariants) {
  // 8 threads Acquire + Release concurrently (business threads take, dumper
  // thread returns): no crash and field invariants must hold
  constexpr int kThreads = 8;
  constexpr int kIters = 500;
  std::atomic<bool> stop_flag{false};
  std::vector<std::thread> workers;
  std::thread dumper([&]() {
    while (!stop_flag.load()) {
      auto p = AcquirePooled();
      if (p == nullptr) {
        continue;
      }
      p->input_count = 1;
      p->input_dtype_tags[0] = static_cast<uint8_t>(c10::ScalarType::Float);
      ReportPoolRelease(std::move(p));
    }
  });
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([]() {
      for (int i = 0; i < 500; ++i) {
        auto p = AcquirePooled();
        EXPECT_NE(p, nullptr);
        if (p == nullptr) {
          continue;
        }
        EXPECT_EQ(p->input_count, 0);
        for (uint8_t tag : p->input_dtype_tags) {
          EXPECT_EQ(tag, static_cast<uint8_t>(DTypeTag::None));
        }
        ReportPoolRelease(std::move(p));
      }
    });
  }
  for (auto& th : workers) {
    th.join();
  }
  stop_flag.store(true);
  dumper.join();
}

TEST(OpRangeDataEncodeTest, CompactFieldsRestoreToLegacyBytes) {
  auto& interner = OpNameInterner::Get();
  const std::string op_name = "aten::encode_golden_op";
  const uint32_t name_id = interner.Intern(op_name.data(), op_name.size());
  ASSERT_NE(name_id, kOverflowId);
  // Guard against a per-library duplicate interner (test binary vs npu_profiler
  // lib): if ids split, CopyName would fail and encode() would silently fall
  // back to an empty name, failing the byte comparison below for the wrong
  // reason. Assert the round-trip before encoding.
  std::string restored_name;
  ASSERT_TRUE(interner.CopyName(name_id, restored_name));
  ASSERT_EQ(restored_name, op_name);

  OpRangeData data;
  data.start_ns = 123456789;
  data.end_ns = 123500000;
  data.sequence_number = 42;
  data.process_id = 777;
  data.start_thread_id = 888;
  data.end_thread_id = 999;
  data.forward_thread_id = 0;
  data.is_async = false;
  data.scope = 3;
  data.name_id = name_id;
  // 2 inputs: [Float tensor 3x4, Scalar]
  data.input_count = 2;
  data.input_dtype_tags[0] = static_cast<uint8_t>(c10::ScalarType::Float);
  data.input_dtype_tags[1] = static_cast<uint8_t>(DTypeTag::Scalar);
  data.input_shapes_buf[0].rank = 2;
  data.input_shapes_buf[0].dims[0] = 3;
  data.input_shapes_buf[0].dims[1] = 4;
  data.input_shapes_buf[1].rank = -1;

  const auto bytes = data.encode();
  // Outer TLV header: 2B type (FwkDataType::OP_RANGE_DATA) + 4B length
  ASSERT_GE(bytes.size(), 6U);

  // golden: built byte by byte from the old implementation's field sources
  // (direct strings / direct c10 lookups) and the original encoding helpers
  std::vector<uint8_t> expected;
  using torch_npu::toolkit::profiler::encode2DIntegerMatrixDatas;
  using torch_npu::toolkit::profiler::encodeFixedData;
  using torch_npu::toolkit::profiler::encodeStrArrayData;
  using torch_npu::toolkit::profiler::encodeStrData;
  encodeFixedData<int64_t>({123456789, 123500000, 42}, expected);
  encodeFixedData<uint64_t>({777, 888, 999, 0}, expected);
  encodeFixedData<uint8_t>({3}, expected);
  expected.push_back(false);
  encodeStrData(static_cast<uint16_t>(OpRangeDataType::NAME), op_name, expected);
  // The restored dtypes must match the old implementation's direct c10 lookups
  const std::string float_name(scalarTypeToTypeMeta(c10::ScalarType::Float).name());
  encodeStrArrayData(static_cast<uint16_t>(OpRangeDataType::INPUT_DTYPES), {float_name, "Scalar"}, expected);
  std::vector<std::vector<int64_t>> expected_shapes{{3, 4}, {}};
  encode2DIntegerMatrixDatas<int64_t>(static_cast<uint16_t>(OpRangeDataType::INPUT_SHAPES), expected_shapes, expected);

  ASSERT_EQ(bytes.size(), expected.size() + 6U);
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), bytes.begin() + 6, bytes.end()));
}

TEST(OpRangeDataEncodeTest, OverflowFieldsEncodeLegacyBytes) {
  OpRangeData data;
  data.name_id = kOverflowId;
  data.name_overflow_ = "aten::overflow_op";
  data.shape_overflow = 1;
  data.input_dtypes_overflow = {"TensorList", "None"};
  data.input_shapes_overflow = {{1, 2}, {}};

  const auto bytes = data.encode();
  ASSERT_GE(bytes.size(), 6U);
  std::vector<uint8_t> expected;
  using torch_npu::toolkit::profiler::encode2DIntegerMatrixDatas;
  using torch_npu::toolkit::profiler::encodeFixedData;
  using torch_npu::toolkit::profiler::encodeStrArrayData;
  using torch_npu::toolkit::profiler::encodeStrData;
  encodeFixedData<int64_t>({0, 0, 0}, expected);
  encodeFixedData<uint64_t>({0, 0, 0, 0}, expected);
  encodeFixedData<uint8_t>({0}, expected);
  expected.push_back(false);
  encodeStrData(static_cast<uint16_t>(OpRangeDataType::NAME), data.name_overflow_, expected);
  encodeStrArrayData(static_cast<uint16_t>(OpRangeDataType::INPUT_DTYPES), data.input_dtypes_overflow, expected);
  encode2DIntegerMatrixDatas<int64_t>(
      static_cast<uint16_t>(OpRangeDataType::INPUT_SHAPES), data.input_shapes_overflow, expected);
  ASSERT_EQ(bytes.size(), expected.size() + 6U);
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), bytes.begin() + 6, bytes.end()));
}

TEST(OpRangeDataEncodeTest, NoInputsSkipsInputFields) {
  OpRangeData data;
  data.name_id = kOverflowId;
  data.name_overflow_ = "aten::no_input_op";
  const auto bytes = data.encode();
  std::vector<uint8_t> expected;
  using torch_npu::toolkit::profiler::encodeFixedData;
  using torch_npu::toolkit::profiler::encodeStrData;
  encodeFixedData<int64_t>({0, 0, 0}, expected);
  encodeFixedData<uint64_t>({0, 0, 0, 0}, expected);
  encodeFixedData<uint8_t>({0}, expected);
  expected.push_back(false);
  encodeStrData(static_cast<uint16_t>(OpRangeDataType::NAME), data.name_overflow_, expected);
  ASSERT_EQ(bytes.size(), expected.size() + 6U);
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), bytes.begin() + 6, bytes.end()));
}

TEST(OpNameInternerTest, InternerOverflowWhenFull) {
  auto& interner = OpNameInterner::Get();
  // Fill to the exported bound (no magic number); a bound change cannot
  // silently break the assertion.
  bool full = false;
  for (size_t i = 0; i < torch_npu::toolkit::profiler::kInternerMaxNames * 2; ++i) {
    const std::string name = "aten::overflow_fill_" + std::to_string(i);
    if (interner.Intern(name.data(), name.size()) == kOverflowId) {
      full = true;
      break;
    }
  }
  ASSERT_TRUE(full);
  // After the table is full: new names take the overflow path while
  // already-registered names still restore via CopyName
  const std::string new_name = "aten::after_overflow_new_name";
  EXPECT_EQ(interner.Intern(new_name.data(), new_name.size()), kOverflowId);
  const std::string registered = "aten::overflow_fill_0";
  const uint32_t id = interner.Intern(registered.data(), registered.size());
  std::string restored;
  EXPECT_TRUE(interner.CopyName(id, restored));
  EXPECT_EQ(restored, registered);
  // Restore the singleton: without the reset, later Intern cases (any order
  // under --gtest_shuffle) would all take the overflow slow path
  interner.ResetForTest();
  const std::string after_reset = "aten::post_reset_name";
  const uint32_t id_after = interner.Intern(after_reset.data(), after_reset.size());
  EXPECT_NE(id_after, kOverflowId);
  EXPECT_TRUE(interner.CopyName(id_after, restored));
  EXPECT_EQ(restored, after_reset);
}

} // namespace
} // profiler
} // namespace torch_npu
