#include <gtest/gtest.h>

#include <cstdint>
#include <future>
#include <unordered_set>
#include <vector>

#include "torch_npu/csrc/core/NPUStorageImpl.h"

namespace torch_npu {
namespace {

TEST(NPUStorageImplTest, ConcurrentStoragesHaveDistinctIds) {
  constexpr size_t kThreads = 8;
  constexpr size_t kPerThread = 4096;
  std::vector<std::future<std::vector<uint64_t>>> workers;
  std::promise<void> start;
  auto ready = start.get_future().share();
  for (size_t i = 0; i < kThreads; ++i) {
    workers.emplace_back(std::async(std::launch::async, [ready] {
      std::vector<uint64_t> ids;
      ids.reserve(kPerThread);
      ready.wait();
      for (size_t j = 0; j < kPerThread; ++j) {
        auto storage =
            c10::make_intrusive<NPUStorageImpl>(c10::StorageImpl::use_byte_size_t(), 0, c10::DataPtr(), nullptr, false);
        ids.push_back(storage->get_unique_id());
      }
      return ids;
    }));
  }
  start.set_value();

  std::unordered_set<uint64_t> distinct;
  for (auto& worker : workers) {
    auto ids = worker.get();
    distinct.insert(ids.begin(), ids.end());
  }
  EXPECT_EQ(distinct.size(), kThreads * kPerThread);
}

} // namespace
} // namespace torch_npu
