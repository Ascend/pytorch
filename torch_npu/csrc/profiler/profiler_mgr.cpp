#include "torch_npu/csrc/profiler/profiler_mgr.h"

#include <c10/util/Exception.h>
#include <cerrno>
#include <ctime>
#include <iterator>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include "torch_npu/csrc/framework/interface/AclInterface.h"
#include "torch_npu/csrc/framework/interface/LibAscendHal.h"
#include "torch_npu/csrc/framework/interface/MsProfilerInterface.h"
#include "torch_npu/csrc/core/npu/GetCANNInfo.h"
#include "torch_npu/csrc/core/npu/NpuVariables.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/toolkit/profiler/common/utils.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/profiler/feature_mgr.h"

namespace torch_npu {
namespace profiler {
#ifndef ACL_PROF_AICORE_SHAPE
constexpr uint64_t ACL_PROF_AICORE_SHAPE = 0x800000000ULL;
#endif

// Host ftrace config types are newer than some released CANN packages, and ACL_PROF_FTRACE is
// an enumerator (invisible to the preprocessor), so the values are kept here and must stay in
// sync with aclprofConfigType in acl_prof.h. FeatureMgr gates the call, so an old runtime that
// does not understand them returns an error instead of misbehaving.
constexpr int32_t ACL_PROF_FTRACE_VALUE = 17;
constexpr int32_t ACL_PROF_FTRACE_PERIOD_VALUE = 18;
constexpr int32_t ACL_PROF_FTRACE_BUFSIZE_VALUE = 19;

std::map<std::string, int8_t> trace_level_to_int_ = {
    {"Level0", 0},
    {"Level1", 1},
    {"Level2", 2},
};

std::map<std::string, aclprofAicoreMetrics> ProfilerMgr::npu_metrics_map_ = {
    {"ACL_AICORE_PIPE_UTILIZATION", ACL_AICORE_PIPE_UTILIZATION},
    {"ACL_AICORE_ARITHMETIC_UTILIZATION", ACL_AICORE_ARITHMETIC_UTILIZATION},
    {"ACL_AICORE_MEMORY_BANDWIDTH", ACL_AICORE_MEMORY_BANDWIDTH},
    {"ACL_AICORE_L0B_AND_WIDTH", ACL_AICORE_L0B_AND_WIDTH},
    {"ACL_AICORE_RESOURCE_CONFLICT_RATIO", ACL_AICORE_RESOURCE_CONFLICT_RATIO},
    {"ACL_AICORE_MEMORY_UB", ACL_AICORE_MEMORY_UB},
    {"ACL_AICORE_L2_CACHE", ACL_AICORE_L2_CACHE},
    {"ACL_AICORE_MEMORY_ACCESS", ACL_AICORE_MEMORY_ACCESS},
    {"ACL_AICORE_NONE", ACL_AICORE_NONE},
};

std::map<std::string, uint64_t> ProfilerMgr::trace_level_map_ = {
    {"Level0", Level0},
    {"Level1", Level1},
    {"Level2", Level2},
    {"Level_none", Level_none},
};

constexpr uint32_t capacity_ = 1048576; // 2^20, Experience value for default ringbuffer size for single data
constexpr uint32_t trace_capacity_ = 128; // 2^7, Experience value for python trace data ringbuffer size for batch data

aclprofAicoreMetrics CheckAicMetricsFeature(aclprofAicoreMetrics aic_metrics, int8_t level) {
  if (aic_metrics == ACL_AICORE_MEMORY_ACCESS &&
      !FeatureMgr::GetInstance()->IsSupportFeature(FeatureType::FEATURE_MEMORY_ACCESS)) {
    ASCEND_LOGW("AiCMetrics is not supported to set to MemoryAccess.");
    TORCH_NPU_WARN_ONCE("AiCMetrics is not supported to set to MemoryAccess, reset to default.");
    return (level >= 1 ? ACL_AICORE_PIPE_UTILIZATION : ACL_AICORE_NONE);
  }
  return aic_metrics;
}

ProfilerMgr::ProfilerMgr()
    : report_enable_(false),
      npu_trace_(false),
      record_op_args_(false),
      profile_memory_(false),
      msprof_tx_(false),
      enable_warmup_(false),
      profConfig_(nullptr) {}

ProfilerMgr* ProfilerMgr::GetInstance() {
  static ProfilerMgr instance;
  return &instance;
}

void ProfilerMgr::Init(const std::string& path, bool npu_trace) {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  TORCH_CHECK(aclprofOwner_ == nullptr, "ACLprof native capture owns the profiler");
  if (npu_trace) {
    at_npu::native::AclProfilingInit(path.c_str(), path.size());
    npu_trace_.store(true);
    FeatureMgr::GetInstance()->Init();
  }
  path_ = path;
}

void ProfilerMgr::WarmupMsProfiler(
    uint32_t* deviceIdList,
    uint32_t deviceNum,
    aclprofAicoreMetrics aicMetrics,
    uint64_t dataTypeConfig) {
  profConfig_ = at_npu::native::AclProfilingCreateConfig(deviceIdList, deviceNum, aicMetrics, nullptr, dataTypeConfig);
  if (profConfig_ == nullptr) {
    ASCEND_LOGE("Create Prof Config failed.");
    return;
  }
  auto ret = at_npu::native::AclProfilingWarmup(profConfig_);
  if (ret == ACL_ERROR_PROF_MODULES_UNSUPPORTED) {
    ASCEND_LOGW("Not support aclprofWarmup.");
  } else if (ret != ACL_ERROR_NONE) {
    ASCEND_LOGE("Profiling warmup failed.");
  }
}

void ProfilerMgr::EnableMsProfiler(
    uint32_t* deviceIdList,
    uint32_t deviceNum,
    aclprofAicoreMetrics aicMetrics,
    uint64_t dataTypeConfig) {
  // Avoid duplicate config creation in scenarios where warmup is turned on
  if (profConfig_ == nullptr) {
    profConfig_ =
        at_npu::native::AclProfilingCreateConfig(deviceIdList, deviceNum, aicMetrics, nullptr, dataTypeConfig);
  }

  if (profConfig_ == nullptr) {
    ASCEND_LOGE("Create Prof Config failed.");
    return;
  }

  auto ret = at_npu::native::AclProfilingStart(profConfig_);
  if (ret != ACL_ERROR_NONE) {
    ASCEND_LOGE("Profiling start failed.");
    return;
  }

  ASCEND_LOGI("Try to register set device callback function.");
  ret = at_npu::native::AclProfilingRegisterDeviceCallback();
  if (ret == ACL_ERROR_PROF_MODULES_UNSUPPORTED) {
    ASCEND_LOGW("Not support set device callback function.");
  } else if (ret != ACL_SUCCESS) {
    ASCEND_LOGE("Failed to register set device callback function.");
  }
}

uint64_t ProfilerMgr::PrepareProfilerConfig(const NpuTraceConfig& npu_config) {
  auto level_iter = trace_level_map_.find(npu_config.trace_level);
  uint64_t datatype_config = (level_iter == trace_level_map_.end()) ? Level0 : trace_level_map_[npu_config.trace_level];
  auto metrics_iter = npu_metrics_map_.find(npu_config.metrics);
  if (metrics_iter != npu_metrics_map_.end() && npu_config.metrics.compare("ACL_AICORE_NONE") != 0) {
    datatype_config |= ACL_PROF_AICORE_METRICS;
  }
  if (npu_config.l2_cache) {
    datatype_config |= ACL_PROF_L2CACHE;
  }
  if (npu_config.msprof_tx) {
    datatype_config |= ACL_PROF_MSPROFTX;
  }
  if (npu_config.npu_memory) {
    datatype_config |= ACL_PROF_TASK_MEMORY;
    const std::string freq = "50";
    auto prof_ret = at_npu::native::AclprofSetConfig(ACL_PROF_SYS_HARDWARE_MEM_FREQ, freq.c_str(), freq.size());
    if (prof_ret == ACL_ERROR_PROF_MODULES_UNSUPPORTED) {
      ASCEND_LOGW("not support to set config for sys-hardware-mem.");
    }
  }
  PrepareProfilerHostSysConfig(npu_config.host_sys);
  PrepareProfilerHostFtraceConfig(npu_config);
  PrepareProfilerDeviceSysConfig(npu_config);
  PrepareProfilerOpTypeConfig(npu_config.op_type_include);
  if (npu_config.op_attr) {
    datatype_config |= ACL_PROF_OP_ATTR;
  }
  if (npu_config.trace_level == "Level0" && npu_config.record_shapes) {
    if (FeatureMgr::GetInstance()->IsSupportFeature(FeatureType::FEATURE_AICORE_SHAPE)) {
      datatype_config |= ACL_PROF_AICORE_SHAPE;
    } else {
      ASCEND_LOGW("AI Core shape collection is not supported, keep framework record_shapes only.");
    }
  }
  datatype_config = CheckFeatureConfig(datatype_config);
  return datatype_config;
}

void ProfilerMgr::PrepareProfilerHostFtraceConfig(const NpuTraceConfig& npu_config) {
  if (npu_config.ftrace.empty()) {
    return;
  }
  if (!FeatureMgr::GetInstance()->IsSupportFeature(FeatureType::FEATURE_FTRACE)) {
    ASCEND_LOGW("FTRACE feature is not supported by current CANN, skip host ftrace config.");
    return;
  }
  std::string ftraceStr;
  for (size_t i = 0; i < npu_config.ftrace.size(); ++i) {
    if (i > 0) {
      ftraceStr += ",";
    }
    ftraceStr += npu_config.ftrace[i];
  }
  aclError ftraceRet = at_npu::native::AclprofSetConfig(
      static_cast<aclprofConfigType>(ACL_PROF_FTRACE_VALUE), ftraceStr.c_str(), ftraceStr.size());
  if (ftraceRet != ACL_SUCCESS) {
    ASCEND_LOGW("Failed call aclprofSetConfig to ACL_PROF_FTRACE. error_code: %d", static_cast<int>(ftraceRet));
  }
  const std::string period = std::to_string(npu_config.ftrace_period);
  aclError periodRet = at_npu::native::AclprofSetConfig(
      static_cast<aclprofConfigType>(ACL_PROF_FTRACE_PERIOD_VALUE), period.c_str(), period.size());
  if (periodRet != ACL_SUCCESS) {
    ASCEND_LOGW("Failed call aclprofSetConfig to ACL_PROF_FTRACE_PERIOD. error_code: %d", static_cast<int>(periodRet));
  }
  if (npu_config.ftrace_bufsize > 0) {
    const std::string bufsize = std::to_string(npu_config.ftrace_bufsize);
    aclError bufsizeRet = at_npu::native::AclprofSetConfig(
        static_cast<aclprofConfigType>(ACL_PROF_FTRACE_BUFSIZE_VALUE), bufsize.c_str(), bufsize.size());
    if (bufsizeRet != ACL_SUCCESS) {
      ASCEND_LOGW(
          "Failed call aclprofSetConfig to ACL_PROF_FTRACE_BUFSIZE. error_code: %d", static_cast<int>(bufsizeRet));
    }
  }
}

void ProfilerMgr::PrepareProfilerHostSysConfig(const std::vector<std::string>& host_sys) {
  if (!host_sys.empty()) {
    std::string hostSysStr;
    for (size_t i = 0; i < host_sys.size(); ++i) {
      if (i > 0) {
        hostSysStr += ",";
      }
      hostSysStr += host_sys[i];
    }

    aclError hostSysRet = at_npu::native::AclprofSetConfig(ACL_PROF_HOST_SYS, hostSysStr.c_str(), hostSysStr.size());
    if (hostSysRet != ACL_SUCCESS) {
      ASCEND_LOGE("Failed call aclprofSetConfig to ACL_PROF_HOST_SYS. error_code: %d", static_cast<int>(hostSysRet));
    }
  }
}

void ProfilerMgr::PrepareProfilerOpTypeConfig(const std::string& op_type_include) {
  // Warmup and start share a profiling session, and msprof accumulates the configured types.
  if (op_type_include.empty() || op_type_include_applied_ == op_type_include) {
    return;
  }
  constexpr const char* kMinOpTypeCannVersion = "9.3.0";
  static const bool isCannVersionSupported = []() { return IsGteCANNVersion(kMinOpTypeCannVersion); }();
  if (!isCannVersionSupported) {
    ASCEND_LOGW(
        "op_type_include requires CANN version %s or later, current version is %s, ignored.",
        kMinOpTypeCannVersion,
        GetCANNVersion().c_str());
    return;
  }
  if (c10_npu::GetSocVersion() < c10_npu::SocVersion::Ascend960) {
    ASCEND_LOGW("op_type_include requires Ascend960 or later, ignored.");
    return;
  }
  auto ret = at_npu::native::AclprofSetConfig(ACL_PROF_OPTYPE, op_type_include.c_str(), op_type_include.size());
  if (ret != ACL_SUCCESS) {
    ASCEND_LOGW(
        "Failed to set op_type_include, ret code: %d. Profiling continues without the filter.", static_cast<int>(ret));
    return;
  }
  op_type_include_applied_ = op_type_include;
  ASCEND_LOGI("Profiling only the operator types specified by op_type_include: %s", op_type_include.c_str());
}

void ProfilerMgr::PrepareProfilerDeviceSysConfig(const NpuTraceConfig& npu_config) {
  if (npu_config.sys_io) {
    const std::string sysIoFreq = "100";
    aclError sysIoRet = at_npu::native::AclprofSetConfig(ACL_PROF_SYS_IO_FREQ, sysIoFreq.c_str(), sysIoFreq.size());
    if (sysIoRet != ACL_SUCCESS) {
      ASCEND_LOGW("Failed call aclprofSetConfig to ACL_PROF_SYS_IO_FREQ. error_code : %d", static_cast<int>(sysIoRet));
    }
  }
  if (npu_config.sys_interconnection) {
    const std::string sysInterconnectionFreq = "50";
    aclError sysInterconnectionRet = at_npu::native::AclprofSetConfig(
        ACL_PROF_SYS_INTERCONNECTION_FREQ, sysInterconnectionFreq.c_str(), sysInterconnectionFreq.size());
    if (sysInterconnectionRet != ACL_SUCCESS) {
      ASCEND_LOGW(
          "Failed call aclprofSetConfig to ACL_PROF_SYS_INTERCONNECTION_FREQ. error_code : %d",
          static_cast<int>(sysInterconnectionRet));
    }
  }
}

aclprofAicoreMetrics ProfilerMgr::PrepareProfilerAicMetrics(const NpuTraceConfig& npu_config) {
  aclprofAicoreMetrics aic_metrics = ACL_AICORE_NONE;
  int8_t level_int = trace_level_to_int_.find(npu_config.trace_level) != trace_level_to_int_.end()
      ? trace_level_to_int_[npu_config.trace_level]
      : -1;
  auto metrics_iter = npu_metrics_map_.find(npu_config.metrics);
  if (metrics_iter != npu_metrics_map_.end() && npu_config.metrics.compare("ACL_AICORE_NONE") != 0) {
    aic_metrics = CheckAicMetricsFeature(npu_metrics_map_[npu_config.metrics], level_int);
  }
  return aic_metrics;
}

void ProfilerMgr::Warmup(const NpuTraceConfig& npu_config, bool cpu_trace) {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  TORCH_CHECK(aclprofOwner_ == nullptr, "ACLprof native capture owns the profiler");
  if (npu_trace_.load()) {
    auto datatype_config = PrepareProfilerConfig(npu_config);
    auto aic_metrics = PrepareProfilerAicMetrics(npu_config);
    int8_t level_int = trace_level_to_int_.find(npu_config.trace_level) != trace_level_to_int_.end()
        ? trace_level_to_int_[npu_config.trace_level]
        : -1;
    int32_t deviceId = 0;
    auto ret = c10_npu::GetDevice(&deviceId);
    if (ret != ACL_ERROR_NONE) {
      ASCEND_LOGE("Get Device ID failed.");
      return;
    }
    const uint32_t deviceNum = 1;
    uint32_t deviceIdList[deviceNum] = {deviceId};
    WarmupMsProfiler(deviceIdList, deviceNum, aic_metrics, datatype_config);
    trace_level_.store(level_int);
  }

  if (cpu_trace) {
    std::string fwk_path = path_ + "/FRAMEWORK";
    if (Utils::CreateDir(fwk_path)) {
      StartDataReceiver(fwk_path);
      report_enable_.store(true);
      profile_memory_.store(npu_config.npu_memory);
    } else {
      ASCEND_LOGE("Profiler create FRAMEWORK directory failed: %s", fwk_path.c_str());
    }
  }

  enable_warmup_.store(true);
}

void ProfilerMgr::Start(const NpuTraceConfig& npu_config, bool cpu_trace) {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  TORCH_CHECK(aclprofOwner_ == nullptr, "ACLprof native capture owns the profiler");
  if (npu_trace_.load()) {
    auto datatype_config = PrepareProfilerConfig(npu_config);
    auto aic_metrics = PrepareProfilerAicMetrics(npu_config);
    int8_t level_int = trace_level_to_int_.find(npu_config.trace_level) != trace_level_to_int_.end()
        ? trace_level_to_int_[npu_config.trace_level]
        : -1;
    int32_t deviceId = 0;
    auto ret = c10_npu::GetDevice(&deviceId);
    if (ret != ACL_ERROR_NONE) {
      ASCEND_LOGE("Get Device ID failed.");
      return;
    }
    const uint32_t deviceNum = 1;
    uint32_t deviceIdList[deviceNum] = {deviceId};
    EnableMsProfiler(deviceIdList, deviceNum, aic_metrics, datatype_config);
    trace_level_.store(level_int);
  }

  if (cpu_trace && enable_warmup_.load() == false) {
    std::string fwk_path = path_ + "/FRAMEWORK";
    if (Utils::CreateDir(fwk_path)) {
      StartDataReceiver(fwk_path);
      report_enable_.store(true);
      profile_memory_.store(npu_config.npu_memory);
    } else {
      ASCEND_LOGE("Profiler create FRAMEWORK directory failed: %s", fwk_path.c_str());
    }
  }
  enable_warmup_.store(false);
  mstx_domain_include_ = npu_config.mstx_domain_include;
  mstx_domain_exclude_ = npu_config.mstx_domain_exclude;
  msprof_tx_.store(npu_config.msprof_tx);
  if (npu_config.record_op_args) {
    StartRecordOpArgs(path_);
  }
}

void ProfilerMgr::Stop() {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  TORCH_CHECK(aclprofOwner_ == nullptr, "ACLprof native capture owns the profiler");
  if (report_enable_.load()) {
    StopDataReceiver();
    profile_memory_.store(false);
  }

  if (npu_trace_.load()) {
    at_npu::native::AclProfilingStop(profConfig_);
    auto ret = at_npu::native::AclProfilingDestroyConfig(profConfig_);
    if (ret != ACL_SUCCESS) {
      ASCEND_LOGE("AclProfDestoryConfig fail, error code: %d", ret);
    }
    profConfig_ = nullptr;
  }
  msprof_tx_.store(false);
  mstx_domain_include_.clear();
  mstx_domain_exclude_.clear();
  report_enable_.store(false);
  enable_warmup_.store(false);
  StopRecordOpArgs();
}

void ProfilerMgr::StartRecordOpArgs(const std::string& path) noexcept {
  try {
    const auto end = path.find_last_not_of('/');
    if (end == std::string::npos) {
      TORCH_WARN("Invalid profiler output path, ignoring record_op_args.");
      return;
    }
    const auto dumpPath = path.substr(0, end + 1) + "_op_args";
    const auto ret = at_npu::native::AclopStartDumpArgs(ACL_OP_DUMP_OP_AICORE_ARGS, dumpPath.c_str());
    if (ret != ACL_SUCCESS) {
      TORCH_WARN("aclopStartDumpArgs failed, ignoring record_op_args, error code: ", ret);
      return;
    }
    record_op_args_.store(true);
  } catch (...) {
    ASCEND_LOGW("Failed to start operator argument dump; continuing profiling.");
  }
}

void ProfilerMgr::StopRecordOpArgs() noexcept {
  if (!record_op_args_.exchange(false)) {
    return;
  }
  try {
    const auto ret = at_npu::native::AclopStopDumpArgs(ACL_OP_DUMP_OP_AICORE_ARGS);
    if (ret != ACL_SUCCESS) {
      TORCH_WARN("aclopStopDumpArgs failed, error code: ", ret);
    }
  } catch (...) {
    ASCEND_LOGW("Failed to stop operator argument dump; continuing cleanup.");
  }
}

void ProfilerMgr::Finalize() {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  TORCH_CHECK(aclprofOwner_ == nullptr, "ACLprof native capture owns the profiler");
  if (npu_trace_.load()) {
    at_npu::native::AclProfilingFinalize();
  }
  npu_trace_.store(false);
  op_type_include_applied_.clear();
}

namespace {
constexpr char kAclprofIncomplete[] = "/.aclprof_incomplete";

void checkAclprof(aclError result, const char* function) {
  TORCH_CHECK(result == ACL_SUCCESS, function, " failed (CANN error ", result, ")");
}
} // namespace

void ProfilerMgr::PrepareAclprof(
    const void* owner,
    const std::string& root,
    const std::string& worker,
    const std::string& handlerId,
    const std::string& traceId,
    const NpuTraceConfig& config,
    bool npuTrace,
    bool* acquired) {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  aclprofComplete_ = false;
  TORCH_CHECK(
      aclprofOwner_ == nullptr && !npu_trace_ && !report_enable_ && profConfig_ == nullptr,
      "Another profiler session owns native resources");
  aclprofOwner_ = owner;
  *acquired = true;
  aclprofTraceId_ = traceId;
  aclprofRecordOpArgs_ = config.record_op_args;
  aclprofOutputKey_ = handlerId.empty() ? root : handlerId;
  const auto hostnameLimit = sysconf(_SC_HOST_NAME_MAX);
  TORCH_CHECK(hostnameLimit > 0, "Cannot get ACLprof worker name limit");
  std::string hostname(static_cast<size_t>(hostnameLimit) + 1, '\0');
  TORCH_CHECK(gethostname(hostname.data(), hostname.size()) == 0, "Cannot get ACLprof worker name, errno ", errno);
  const auto hostnameLength = hostname.find('\0');
  TORCH_CHECK(hostnameLength != std::string::npos, "ACLprof worker name is not null-terminated");
  hostname.resize(hostnameLength);
  TORCH_CHECK(
      worker.find('/') == std::string::npos && worker.find('\0') == std::string::npos,
      "ACLprof worker name must be a single path component");
  timeval now{};
  std::tm local{};
  char date[sizeof("YYYYMMDDhhmmss")]{};
  TORCH_CHECK(gettimeofday(&now, nullptr) == 0 && localtime_r(&now.tv_sec, &local), "Cannot get ACLprof output time");
  TORCH_CHECK(
      std::strftime(date, sizeof(date), "%Y%m%d%H%M%S", &local) == sizeof(date) - 1,
      "Cannot format ACLprof output time");
  auto micros = std::to_string(now.tv_usec);
  micros.insert(0, sizeof("000000") - 1 - micros.size(), '0');
  const auto prefix =
      root + "/" + (worker.empty() ? hostname : worker) + "_" + std::to_string(getpid()) + "_" + date + micros;
  TORCH_CHECK(Utils::CreateDir(root) || Utils::IsDir(root), "Cannot create ACLprof output root: ", root);
  for (uint64_t collision = 0;; ++collision) {
    aclprofPath_ = prefix + (collision ? std::to_string(collision) : "") + "_ascend_pt";
    if (mkdir(aclprofPath_.c_str(), 0750) == 0) {
      // Gzip publishes the archive before removing the directory. Check after claiming the directory.
      const auto archive = aclprofPath_ + ".tar.gz";
      struct stat archived{};
      const auto exists = lstat(archive.c_str(), &archived);
      const auto archiveError = errno;
      if (exists != 0 && archiveError == ENOENT) {
        break;
      }
      TORCH_CHECK(rmdir(aclprofPath_.c_str()) == 0, "Cannot release ACLprof output: ", aclprofPath_, ", errno ", errno);
      TORCH_CHECK(exists == 0, "Cannot check ACLprof archive: ", archive, ", errno ", archiveError);
      continue;
    }
    TORCH_CHECK(errno == EEXIST, "Cannot create ACLprof output: ", aclprofPath_, ", errno ", errno);
  }
  TORCH_CHECK(
      Utils::CreateFile(aclprofPath_ + kAclprofIncomplete), "Cannot mark incomplete ACLprof output: ", aclprofPath_);
  // MSTX host ranges, including CPU-only FLOPs ranges, are active for the session
  // even when no CANN device trace is requested.
  mstx_domain_include_ = config.mstx_domain_include;
  mstx_domain_exclude_ = config.mstx_domain_exclude;
  msprof_tx_.store(config.msprof_tx);
  if (!npuTrace) {
    return;
  }
  // Even partial Init requires a Finalize attempt.
  aclprofInitialized_ = true;
  checkAclprof(at_npu::native::AclProfilingInit(aclprofPath_.c_str(), aclprofPath_.size()), "aclprofInit");
  npu_trace_.store(true);
  FeatureMgr::GetInstance()->Init();
  const auto bits = PrepareProfilerConfig(config);
  const auto metrics = PrepareProfilerAicMetrics(config);
  int32_t device = 0;
  checkAclprof(c10_npu::GetDevice(&device), "Get Device ID");
  uint32_t devices[] = {static_cast<uint32_t>(device)};
  profConfig_ = at_npu::native::AclProfilingCreateConfig(devices, std::size(devices), metrics, nullptr, bits);
  TORCH_CHECK(profConfig_ != nullptr, "aclprofCreateConfig failed");
}

std::string ProfilerMgr::StartAclprof(const void* owner, bool cpuTrace, const FrameworkTraceConfig& config) {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  TORCH_CHECK(aclprofOwner_ == owner, "ACLprof ownership mismatch");
  TORCH_CHECK(!aclprofRunning_ && !report_enable_.load(), "ACLprof window has already started");
  TORCH_CHECK(cpuTrace || npu_trace_.load(), "ACLprof requires at least one activity");
  const auto syscntEnabled = at_npu::native::isSyscntEnable();
  const auto freq = syscntEnabled ? at_npu::native::getFreq() : 100;
  const auto startCnt = syscntEnabled ? Utils::getClockSyscnt() : 0;
  aclprofStartInfo_ = {syscntEnabled, freq, startCnt, Utils::GetClockMonotonicRawNs()};
  if (npu_trace_.load()) {
    TORCH_CHECK(profConfig_ != nullptr, "ACLprof device capture is not prepared");
    // A failed Start may be partial, so Stop must still be attempted.
    aclprofRunning_ = true;
    checkAclprof(at_npu::native::AclProfilingStart(profConfig_), "aclprofStart");
    const auto ret = at_npu::native::AclProfilingRegisterDeviceCallback();
    if (ret != ACL_ERROR_PROF_MODULES_UNSUPPORTED) {
      checkAclprof(ret, "aclprofRegisterDeviceCallback");
    }
  }
  if (aclprofRecordOpArgs_) {
    StartRecordOpArgs(aclprofPath_);
  }
  if (!cpuTrace) {
    return {};
  }
  const auto path = aclprofPath_ + "/FRAMEWORK";
  TORCH_CHECK(Utils::CreateDir(path), "Cannot create ACLprof framework output: ", path);
  try {
    StartDataReceiver(path);
  } catch (...) {
    StopDataReceiver();
    throw;
  }
  const uint8_t flags = kAclprofActive | (config.report_input_shapes ? kRecordShapes : 0) |
      (config.with_stack ? kWithStack : 0) | (config.profile_memory ? kProfileMemory : 0);
  aclprofFrameworkFlags_.store(flags, std::memory_order_relaxed);
  profile_memory_.store(config.profile_memory);
  report_enable_.store(true);
  return path;
}

// Retry only if the deployed CANN runtime permits it.
void ProfilerMgr::FinishAclprof(const void* owner, bool* acquired, bool complete) {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  if (aclprofOwner_ == nullptr || (owner != nullptr && owner != aclprofOwner_)) {
    if (acquired != nullptr) {
      *acquired = false;
    }
    return;
  }
  aclprofFrameworkFlags_.store(0, std::memory_order_relaxed);
  StopRecordOpArgs();
  if (report_enable_.exchange(false)) {
    profile_memory_.store(false);
    StopDataReceiver();
  }
  msprof_tx_.store(false);
  mstx_domain_include_.clear();
  mstx_domain_exclude_.clear();
  // Retain ownership at the first unconfirmed cleanup stage.
  if (aclprofRunning_) {
    checkAclprof(at_npu::native::AclProfilingStop(profConfig_), "aclprofStop");
    aclprofRunning_ = false;
  }
  if (profConfig_ != nullptr) {
    checkAclprof(at_npu::native::AclProfilingDestroyConfig(profConfig_), "aclprofDestroyConfig");
    profConfig_ = nullptr;
  }
  if (aclprofInitialized_) {
    checkAclprof(at_npu::native::AclProfilingFinalize(), "aclprofFinalize");
    aclprofInitialized_ = false;
  }
  npu_trace_.store(false);
  op_type_include_applied_.clear();
  aclprofOwner_ = nullptr;
  if (acquired != nullptr) {
    *acquired = false;
  }
  if (complete) {
    TORCH_CHECK(
        unlink((aclprofPath_ + kAclprofIncomplete).c_str()) == 0,
        "Cannot mark ACLprof output complete: ",
        aclprofPath_,
        ", errno ",
        errno);
    aclprofComplete_ = true;
  }
}

std::optional<std::pair<std::string, ProfilerMgr::AclprofStartInfo>> ProfilerMgr::GetCompletedAclprofWindow(
    const std::string& root,
    const std::string* traceId) {
  std::lock_guard<std::mutex> guard(aclprofMutex_);
  if (!aclprofComplete_ || root != aclprofOutputKey_ || (traceId != nullptr && *traceId != aclprofTraceId_)) {
    return std::nullopt;
  }
  return std::make_pair(aclprofPath_, aclprofStartInfo_);
}

void ProfilerMgr::StartDataReceiver(const std::string& fwk_path) {
  dataReceiver_.Init(fwk_path, capacity_);
  dataReceiver_.Start();
  traceDataReceiver_.Init(fwk_path, trace_capacity_);
  traceDataReceiver_.Start();
  dataReceiverWithLock_.Init(fwk_path, capacity_);
  dataReceiverWithLock_.Start();
}

void ProfilerMgr::StopDataReceiver() {
  dataReceiver_.Stop();
  dataReceiver_.UnInit();
  traceDataReceiver_.Stop();
  traceDataReceiver_.UnInit();
  dataReceiverWithLock_.Stop();
  dataReceiverWithLock_.UnInit();
}

void ProfilerMgr::Upload(std::unique_ptr<torch_npu::toolkit::profiler::BaseReportData> data) {
  if (enable_warmup_.load()) {
    return;
  }
  dataReceiver_.Report(std::move(data));
}

void ProfilerMgr::UploadWithLock(std::unique_ptr<torch_npu::toolkit::profiler::BaseReportData> data) {
  if (enable_warmup_.load()) {
    return;
  }
  std::lock_guard<std::mutex> lock(reportDataMutex_);
  dataReceiverWithLock_.Report(std::move(data));
}

void ProfilerMgr::UploadTraceEventData(std::unique_ptr<torch_npu::toolkit::profiler::PythonTracerFuncData> data) {
  if (enable_warmup_.load()) {
    return;
  }
  traceDataReceiver_.Report(std::move(data));
}

void ProfilerMgr::UploadTraceHashData(std::unique_ptr<torch_npu::toolkit::profiler::PythonTracerHashData> data) {
  if (enable_warmup_.load()) {
    return;
  }
  traceDataReceiver_.ReportHash(std::move(data));
}

void ProfilerMgr::UploadParamData(std::unique_ptr<torch_npu::toolkit::profiler::ParamTensorData> data) {
  if (enable_warmup_.load()) {
    return;
  }
  traceDataReceiver_.ReportParam(std::move(data));
}

uint64_t ProfilerMgr::CheckFeatureConfig(uint64_t datatype_config) {
  if (!FeatureMgr::GetInstance()->IsSupportFeature(FeatureType::FEATURE_ATTR)) {
    ASCEND_LOGW("Not support to set config for ATTR.");
    return datatype_config & ~(ACL_PROF_OP_ATTR);
  }
  return datatype_config;
}

int8_t ProfilerMgr::GetTraceLevel() {
  if (npu_trace_.load()) {
    return trace_level_.load();
  }
  return -1;
}

int8_t GetTraceLevel() {
  return ProfilerMgr::GetInstance()->GetTraceLevel();
}
} // namespace profiler
} // namespace torch_npu
