#pragma once
// MSPTI-specific NPU activity-profiler backend.

#include <ATen/record_function.h>
#include <atomic>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "torch_npu/csrc/profiler/npu_activity_profiler.h"

namespace torch_npu {
namespace profiler {

struct MsptiEvent {
  std::string name;
  int64_t start_ns = 0;
  int64_t end_ns = 0;
  int64_t device = 0;
  int64_t resource = 0;
  int32_t correlation = 0;
  uint64_t msptiCorrelation = 0;
  libkineto::ActivityType atype = libkineto::ActivityType::CONCURRENT_KERNEL;
  std::string kernelType;
  std::string commName;
  int64_t streamId = 0;
  uint64_t bytes = 0;
  uint32_t memsetValue = 0;
  bool isAsync = false;
};

class MsptiActivityProfiler : public NPUActivityProfiler {
 public:
  explicit MsptiActivityProfiler(std::set<libkineto::ActivityType> activities) : activities_(std::move(activities)) {}
  ~MsptiActivityProfiler() override;

  const char* name() const override {
    return "mspti";
  }
  void start() override;
  void stop() override;
  std::vector<std::string> errors() override;
  void processTrace(libkineto::ActivityLogger& logger) override;
  void processTrace(
      libkineto::ActivityLogger& logger,
      libkineto::getLinkedActivityCallback getLinkedActivity,
      int64_t startTime,
      int64_t endTime) override;
  std::unique_ptr<libkineto::DeviceInfo> getDeviceInfo() override;
  // Device kernels need a (device, stream) lane or kineto drops them at export.
  std::vector<libkineto::ResourceInfo> getResourceInfos() override;
  // Invoked while collecting records or exporting markers, with g_mtx held.
  void noteDeviceAndLane(int64_t device, int64_t resource);
  void pushCorrelationId(uint64_t id) override;
  void popCorrelationId() override;
  std::unique_ptr<libkineto::CpuTraceBuffer> getTraceBuffer() override;

 private:
  void processTraceImpl(
      libkineto::ActivityLogger& logger,
      libkineto::getLinkedActivityCallback getLinkedActivity,
      int64_t startTime,
      int64_t endTime);

  std::atomic<uint64_t> sessionEpoch_{0};
  std::set<libkineto::ActivityType> activities_;
  std::vector<std::string> errors_;
  bool resourcesActive_ = false;
  int64_t device_ = 0;
  at::CallbackHandle mstxCallback_ = 0;
  bool overheadEnabled_ = false;
  bool hasDevice_ = false;
  std::set<std::pair<int64_t, int64_t>> lanes_;
};

} // namespace profiler
} // namespace torch_npu
