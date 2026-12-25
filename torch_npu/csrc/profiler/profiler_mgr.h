#pragma once

#include <atomic>
#include <mutex>
#include <map>
#include <optional>
#include <tuple>

#include <acl/acl_prof.h>

#include "torch_npu/csrc/toolkit/profiler/common/singleton.h"
#include "torch_npu/csrc/toolkit/profiler/inc/data_dumper.h"
#include "torch_npu/csrc/core/npu/NPUMacros.h"
namespace torch_npu {
namespace profiler {
constexpr uint64_t Level_none = 0;
constexpr uint64_t Level0 = ACL_PROF_TASK_TIME_L0 | ACL_PROF_ACL_API;
constexpr uint64_t Level1 = ACL_PROF_TASK_TIME | ACL_PROF_ACL_API | ACL_PROF_HCCL_TRACE | ACL_PROF_AICORE_METRICS;
constexpr uint64_t Level2 = Level1 | ACL_PROF_RUNTIME_API | ACL_PROF_AICPU;

struct FrameworkTraceConfig {
  bool report_input_shapes;
  bool with_stack;
  bool profile_memory;
  bool with_modules = false;

  bool ReportDetails() const {
    return report_input_shapes && (with_stack || with_modules) && profile_memory;
  }
};

struct NpuTraceConfig {
  std::string trace_level;
  std::string metrics;
  bool npu_memory;
  bool record_shapes;
  bool l2_cache;
  bool record_op_args;
  bool msprof_tx;
  bool op_attr;
  std::vector<std::string> host_sys;
  std::vector<std::string> mstx_domain_include;
  std::vector<std::string> mstx_domain_exclude;
  bool sys_io;
  bool sys_interconnection;
  std::vector<std::string> ftrace;
  int ftrace_period;
  int ftrace_bufsize;
  std::string op_type_include;
};

C10_NPU_API int8_t GetTraceLevel();

class C10_NPU_API ProfilerMgr {
 public:
  void Init(const std::string& path, bool npu_trace);
  void Warmup(const NpuTraceConfig& npu_config, bool cpu_trace);
  void Start(const NpuTraceConfig& npu_config, bool cpu_trace);
  void Stop();
  void Finalize();
  void PrepareAclprof(
      const void* owner,
      const std::string& root,
      const std::string& worker,
      const std::string& handlerId,
      const std::string& traceId,
      const NpuTraceConfig& config,
      bool npuTrace,
      bool* acquired);
  std::string StartAclprof(const void* owner, bool cpuTrace, const FrameworkTraceConfig& config);
  std::optional<FrameworkTraceConfig> GetAclprofFrameworkConfig() const {
    const auto flags = aclprofFrameworkFlags_.load(std::memory_order_relaxed);
    if (!(flags & kAclprofActive)) {
      return std::nullopt;
    }
    return FrameworkTraceConfig{bool(flags & kRecordShapes), bool(flags & kWithStack), bool(flags & kProfileMemory)};
  }
  void FinishAclprof(const void* owner = nullptr, bool* acquired = nullptr, bool complete = false);
  using AclprofStartInfo = std::tuple<bool, int64_t, uint64_t, uint64_t>;
  std::optional<std::pair<std::string, AclprofStartInfo>> GetCompletedAclprofWindow(
      const std::string& root,
      const std::string* traceId = nullptr);
  void Upload(std::unique_ptr<torch_npu::toolkit::profiler::BaseReportData> data);
  void UploadWithLock(std::unique_ptr<torch_npu::toolkit::profiler::BaseReportData> data);
  void UploadTraceEventData(std::unique_ptr<torch_npu::toolkit::profiler::PythonTracerFuncData> data);
  void UploadTraceHashData(std::unique_ptr<torch_npu::toolkit::profiler::PythonTracerHashData> data);
  void UploadParamData(std::unique_ptr<torch_npu::toolkit::profiler::ParamTensorData> data);
  int8_t GetTraceLevel();
  static ProfilerMgr* GetInstance();
  std::atomic<bool>& GetNpuTrace() {
    return npu_trace_;
  }

  std::atomic<bool>& GetMsprofTx() {
    return msprof_tx_;
  }

  std::atomic<bool>& ReportEnable() {
    return report_enable_;
  }

  std::atomic<bool>& ReportMemEnable() {
    return profile_memory_;
  }

  void GetMstxDomainIncludeAndExclude(std::vector<std::string>& include, std::vector<std::string>& exclude) {
    include = mstx_domain_include_;
    exclude = mstx_domain_exclude_;
  }

 private:
  ProfilerMgr();
  explicit ProfilerMgr(const ProfilerMgr& obj) = delete;
  ProfilerMgr& operator=(const ProfilerMgr& obj) = delete;
  explicit ProfilerMgr(ProfilerMgr&& obj) = delete;
  ProfilerMgr& operator=(ProfilerMgr&& obj) = delete;
  void EnableMsProfiler(
      uint32_t* deviceIdList,
      uint32_t deviceNum,
      aclprofAicoreMetrics aicMetrics,
      uint64_t dataTypeConfig);
  void WarmupMsProfiler(
      uint32_t* deviceIdList,
      uint32_t deviceNum,
      aclprofAicoreMetrics aicMetrics,
      uint64_t dataTypeConfig);
  uint64_t PrepareProfilerConfig(const NpuTraceConfig& npu_config);
  void PrepareProfilerDeviceSysConfig(const NpuTraceConfig& npu_config);
  void PrepareProfilerOpTypeConfig(const std::string& op_type_include);
  void PrepareProfilerHostSysConfig(const std::vector<std::string>& host_sys);
  void PrepareProfilerHostFtraceConfig(const NpuTraceConfig& npu_config);
  aclprofAicoreMetrics PrepareProfilerAicMetrics(const NpuTraceConfig& npu_config);
  uint64_t CheckFeatureConfig(uint64_t datatype_config);
  void StartDataReceiver(const std::string& fwk_path);
  void StopDataReceiver();
  void StartRecordOpArgs(const std::string& path) noexcept;
  void StopRecordOpArgs() noexcept;

 private:
  static std::map<std::string, aclprofAicoreMetrics> npu_metrics_map_;
  static std::map<std::string, uint64_t> trace_level_map_;
  std::atomic<bool> report_enable_;
  std::atomic<bool> npu_trace_;
  std::atomic<bool> record_op_args_;
  std::atomic<bool> profile_memory_;
  std::atomic<bool> msprof_tx_;
  std::vector<std::string> mstx_domain_include_;
  std::vector<std::string> mstx_domain_exclude_;
  std::atomic<bool> enable_warmup_;
  std::atomic<int8_t> trace_level_;
  std::string op_type_include_applied_;
  std::string path_;
  aclprofConfig* profConfig_;
  // Publish one consistent snapshot to callbacks without taking aclprofMutex_ on every op.
  static constexpr uint8_t kAclprofActive = 1;
  static constexpr uint8_t kRecordShapes = 1 << 1;
  static constexpr uint8_t kWithStack = 1 << 2;
  static constexpr uint8_t kProfileMemory = 1 << 3;
  std::atomic<uint8_t> aclprofFrameworkFlags_{0};
  const void* aclprofOwner_ = nullptr;
  bool aclprofInitialized_ = false;
  bool aclprofRunning_ = false;
  bool aclprofRecordOpArgs_ = false;
  bool aclprofComplete_ = false;
  std::string aclprofOutputKey_;
  std::string aclprofPath_;
  std::string aclprofTraceId_;
  AclprofStartInfo aclprofStartInfo_;
  std::mutex aclprofMutex_;
  torch_npu::toolkit::profiler::DataDumper dataReceiver_;
  torch_npu::toolkit::profiler::TraceDataDumper traceDataReceiver_;
  std::mutex reportDataMutex_;
  torch_npu::toolkit::profiler::DataDumper dataReceiverWithLock_;
};
} // namespace profiler
} // namespace torch_npu
