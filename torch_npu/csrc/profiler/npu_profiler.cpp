#include <map>
#include <mutex>

#include <c10/core/Allocator.h>
#include <c10/util/Exception.h>
#include <torch/csrc/profiler/util.h>
#include <torch/csrc/profiler/api.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/runtime/interpreter.h>

#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/profiler/mstx_range.h"
#include "torch_npu/csrc/profiler/profiler_api.h"
#include "torch_npu/csrc/profiler/profiler_callbacks.h"
#include "torch_npu/csrc/profiler/profiler_mgr.h"

#include "torch_npu/csrc/toolkit/profiler/common/utils.h"
#include "torch_npu/csrc/toolkit/profiler/inc/data_reporter.h"
namespace torch_npu {
namespace profiler {
namespace python_tracer {
namespace {
CallFn call_fn;
}

void registerFunctions(CallFn call) {
  call_fn = call;
}

bool call(Command c, const std::string& frameworkPath) {
  return call_fn != nullptr && call_fn(c, frameworkPath);
}
} // namespace python_tracer
using torch::autograd::profiler::ProfilerConfig;
using torch::autograd::profiler::ProfilerState;
using torch::profiler::impl::ActiveProfilerType;
using torch::profiler::impl::ProfilerStateBase;
using torch_npu::toolkit::profiler::OpRangeData;
using torch_npu::toolkit::profiler::TensorMetadata;
using torch_npu::toolkit::profiler::Utils;

struct NpuObserverContext : public at::ObserverContext {
  explicit NpuObserverContext(std::unique_ptr<torch_npu::toolkit::profiler::OpRangeData> data)
      : data_(std::move(data)) {}
  std::unique_ptr<torch_npu::toolkit::profiler::OpRangeData> data_;
  bool mstx_range_pushed_ = false;
};

struct NpuProfilerThreadLocalState : public ProfilerStateBase {
  explicit NpuProfilerThreadLocalState(const NpuProfilerConfig& config, std::set<NpuActivityType> activities)
      : ProfilerStateBase(ProfilerConfig(ProfilerState::CPU)), npu_config_(config), activities_(std::move(activities)) {
    // copy value from NpuProfilerConfig to ProfilerConfig for compatibility
    config_.report_input_shapes = config.record_shapes;
    config_.profile_memory = config.profile_memory;
    config_.with_stack = config.with_stack;
    config_.with_flops = config.with_flops;
    config_.with_modules = config.with_modules;
  }
  ~NpuProfilerThreadLocalState() override = default;

  static NpuProfilerThreadLocalState* getTLS() {
    return static_cast<NpuProfilerThreadLocalState*>(
        c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::PROFILER_STATE));
  }

  const std::set<NpuActivityType>& activities() const {
    return activities_;
  }

  static std::unique_ptr<NpuObserverContext> newOpEvent(const at::RecordFunction& fn) {
    return std::make_unique<NpuObserverContext>(std::make_unique<torch_npu::toolkit::profiler::OpRangeData>(
        static_cast<int64_t>(Utils::GetClockTime()),
        0,
        fn.seqNr(),
        Utils::GetPid(),
        Utils::GetTid(),
        0,
        fn.forwardThreadId(),
        fn.isAsync(),
        fn.name()));
  }

  bool memoryProfilingEnabled() const {
    return config_.profile_memory;
  }

  bool tracePython() {
    return (config_.with_stack || config_.with_modules) && activities_.count(NpuActivityType::CPU);
  }

  void setCallbackHandle(at::CallbackHandle handle) {
    handle_ = handle;
  }

  at::CallbackHandle callbackHandle() const {
    return handle_;
  }

  bool hasCallbackHandle() {
    return handle_ > 0;
  }

  // Only CPU
  void reportMemoryUsage(
      void* ptr,
      int64_t alloc_size,
      size_t total_allocated,
      size_t total_reserved,
      c10::Device device) {
    if (config_.profile_memory && ProfilerMgr::GetInstance()->ReportEnable().load(std::memory_order_relaxed)) {
      ProfilerMgr::GetInstance()->UploadWithLock(std::make_unique<torch_npu::toolkit::profiler::MemoryData>(
          reinterpret_cast<int64_t>(ptr),
          static_cast<int64_t>(Utils::GetClockTime()),
          alloc_size,
          static_cast<int64_t>(total_allocated),
          static_cast<int64_t>(total_reserved),
          0,
          0,
          static_cast<int8_t>(device.type()),
          device.index(),
          0,
          0,
          0,
          Utils::GetTid(),
          Utils::GetPid()));
    }
  }

  ActiveProfilerType profilerType() override {
    return ActiveProfilerType::NONE;
  }

 protected:
  NpuProfilerConfig npu_config_;
  std::set<NpuActivityType> activities_;
  at::CallbackHandle handle_ = 0;
};

std::atomic<bool>& profDataReportEnable() {
  return ProfilerMgr::GetInstance()->ReportEnable();
}

void initNpuProfiler(const std::string& path, const std::set<NpuActivityType>& activities) {
  if (path.empty()) {
    return;
  }
  std::string absPath = Utils::RelativeToAbsPath(path);
  if (Utils::IsSoftLink(absPath)) {
    ASCEND_LOGE("Path %s is soft link.", absPath.c_str());
    return;
  }
  if (!Utils::IsFileExist(absPath) && !Utils::CreateDir(absPath)) {
    ASCEND_LOGE("Path %s not exist and create failed.", absPath.c_str());
    return;
  }
  if (!Utils::IsDir(absPath) || !Utils::IsFileWritable(absPath)) {
    ASCEND_LOGE("%s is not a directory or is not writable.", absPath.c_str());
    return;
  }
  bool npu_trace = false;
  if (activities.count(NpuActivityType::NPU)) {
    npu_trace = true;
  }
  std::string realPath = Utils::RealPath(absPath);
  TORCH_CHECK(!realPath.empty(), "Invalid path", path, PROF_ERROR(ErrCode::PARAM));
  ProfilerMgr::GetInstance()->Init(realPath, npu_trace);
}

static std::string parseTypeName(const c10::IValue& value) {
  if (value.isBool()) {
    return std::string("Bool");
  } else if (value.isInt()) {
    return std::string("Int");
  } else if (value.isDouble()) {
    return std::string("Double");
  } else if (value.isComplexDouble()) {
    return std::string("Complex");
  }
  return std::string("Others");
}

static bool isValidTensor(const at::Tensor& t) {
  return t.defined() && !t.is_nested() && !t.unsafeGetTensorImpl()->has_symbolic_sizes_strides();
}

static std::vector<TensorMetadata> getTensorList(const c10::IValue value) {
  std::vector<TensorMetadata> tensor_list;
  for (const auto& t : value.toTensorList()) {
    if (isValidTensor(t)) {
      tensor_list.emplace_back(t);
    }
  }
  return tensor_list;
}

static void parseInputShapesAndDtypes(const at::RecordFunction& fn, OpRangeData* data, bool report_details) {
  auto inputs = fn.inputs();
  for (const auto& value : inputs) {
    std::vector<int64_t> shape;
    std::string dtype = "None";
    if (value.isTensor()) {
      const at::Tensor& t = value.toTensor();
      if (isValidTensor(t)) {
        dtype = std::string(scalarTypeToTypeMeta(t.scalar_type()).name());
        for (auto i : t.sizes()) {
          shape.emplace_back(i);
        }
        if (report_details) {
          data->input_tensors.emplace_back(t);
        }
      }
    } else if (value.isTensorList()) {
      dtype = "TensorList";
      if (report_details) {
        data->input_tensorlists.emplace_back(std::move(getTensorList(value)));
      }
    } else if (value.isScalar()) {
      dtype = "Scalar";
      if (report_details) {
        data->input_scalars.emplace_back(std::move(parseTypeName(value)));
      }
    } else if (value.isList()) {
      auto listRef = value.toListRef();
      if (listRef.empty() || listRef[0].isScalar()) {
        dtype = "ScalarList";
      }
    }
    data->input_dtypes.emplace_back(std::move(dtype));
    data->input_shapes.emplace_back(std::move(shape));
  }
}

static void pushRecordFunctionMstxRange(const at::RecordFunction& fn, NpuObserverContext* ctx_ptr, bool mspti = false) {
  // MSPTI enables MARKER independently of the ACLprof trace and MSTX switches.
  if (fn.scope() != at::RecordScope::USER_SCOPE) {
    return;
  }
  if (!mspti) {
    auto* mgr = ProfilerMgr::GetInstance();
    if (!mgr->GetNpuTrace().load() || !mgr->GetMsprofTx().load()) {
      return;
    }
  }
  if (c10_npu::GetLocalDevice() < 0) {
    return;
  }
  auto stream = c10_npu::getCurrentNPUStream();
  ctx_ptr->mstx_range_pushed_ = mstxRangePush(fn.name(), stream.stream(false), DOMAIN_RECORD_FUNCTION.c_str()) >= 0;
}

static std::unique_ptr<at::ObserverContext> startProfilerCallbackFull(const at::RecordFunction& fn) {
  auto* state_ptr = static_cast<ProfilerStateBase*>(c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::PROFILER_STATE));
  if (!state_ptr) {
    return nullptr;
  }
  // Kineto's TLS flags stay off to avoid collecting native events alongside ACLprof.
  auto config = ProfilerMgr::GetInstance()->GetAclprofFrameworkConfig();
  if (!config) {
    const auto& tls = state_ptr->config();
    config = FrameworkTraceConfig{tls.report_input_shapes, tls.with_stack, tls.profile_memory, tls.with_modules};
  }
  auto ctx_ptr = NpuProfilerThreadLocalState::newOpEvent(fn);
  auto& data_ptr = ctx_ptr->data_;
  data_ptr->scope = static_cast<uint8_t>(fn.scope());
  if (C10_UNLIKELY(config->report_input_shapes)) {
    parseInputShapesAndDtypes(fn, data_ptr.get(), config->ReportDetails());
  }
  if (C10_UNLIKELY(config->with_stack && fn.scope() != at::RecordScope::BACKWARD_FUNCTION)) {
    auto cs = torch::profiler::impl::prepareCallstack(torch::jit::currentCallstack());
    cs = cs.empty() ? torch::profiler::impl::prepareCallstack(torch::jit::tracer::pythonCallstack()) : cs;
    data_ptr->stack = torch::profiler::impl::callstackStr(cs);
  }
  if (C10_UNLIKELY(config->with_modules && fn.scope() != at::RecordScope::BACKWARD_FUNCTION)) {
    data_ptr->module_hierarchy = torch::jit::currentModuleHierarchy();
  }
  pushRecordFunctionMstxRange(fn, ctx_ptr.get());
  return ctx_ptr;
}

template <bool Mspti>
static std::unique_ptr<at::ObserverContext> startProfilerCallbackMstxOnly(const at::RecordFunction& fn) {
  if (!c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::PROFILER_STATE)) {
    return nullptr;
  }
  auto ctx_ptr = std::make_unique<NpuObserverContext>(std::unique_ptr<OpRangeData>{});
  if constexpr (Mspti) {
    // Keep internal MSTX queue operations out of the execution trace.
    at::DisableRecordFunctionGuard guard;
    pushRecordFunctionMstxRange(fn, ctx_ptr.get(), true);
  } else {
    pushRecordFunctionMstxRange(fn, ctx_ptr.get());
  }
  return ctx_ptr;
}

static void endProfilerCallback(const at::RecordFunction&, at::ObserverContext* ctx_ptr) {
  if (!c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::PROFILER_STATE)) {
    return;
  }
  auto* npu_ctx_ptr = static_cast<NpuObserverContext*>(ctx_ptr);
  TORCH_INTERNAL_ASSERT(npu_ctx_ptr != nullptr, PROF_ERROR(ErrCode::PTR));
  if (npu_ctx_ptr->mstx_range_pushed_) {
    mstxRangePop(DOMAIN_RECORD_FUNCTION.c_str());
  }
  if (!npu_ctx_ptr->data_) {
    return;
  }
  auto data_ptr = std::move(npu_ctx_ptr->data_);
  data_ptr->end_ns = static_cast<int64_t>(Utils::GetClockTime());
  data_ptr->end_thread_id = Utils::GetTid();
  if (ProfilerMgr::GetInstance()->ReportEnable().load(std::memory_order_relaxed)) {
    ProfilerMgr::GetInstance()->Upload(std::move(data_ptr));
  }
}

template <bool Mspti>
static void endProfilerCallbackMstxOnly(const at::RecordFunction&, at::ObserverContext* ctx_ptr) {
  if (ctx_ptr == nullptr) {
    return;
  }
  auto* npu_ctx_ptr = static_cast<NpuObserverContext*>(ctx_ptr);
  TORCH_INTERNAL_ASSERT(npu_ctx_ptr != nullptr, PROF_ERROR(ErrCode::PTR));
  if (npu_ctx_ptr->mstx_range_pushed_) {
    if constexpr (Mspti) {
      at::DisableRecordFunctionGuard guard;
      mstxRangePop(DOMAIN_RECORD_FUNCTION.c_str());
    } else {
      mstxRangePop(DOMAIN_RECORD_FUNCTION.c_str());
    }
  }
}

at::CallbackHandle registerFrameworkOpCallback(bool recordShapes, const std::unordered_set<at::RecordScope>& scopes) {
  return at::addThreadLocalCallback(at::RecordFunctionCallback(startProfilerCallbackFull, endProfilerCallback)
                                        .needsInputs(recordShapes)
                                        .scopes(scopes));
}

at::CallbackHandle registerMstxOnlyCallback(const std::unordered_set<at::RecordScope>& scopes, bool mspti) {
  auto start = mspti ? startProfilerCallbackMstxOnly<true> : startProfilerCallbackMstxOnly<false>;
  auto end = mspti ? endProfilerCallbackMstxOnly<true> : endProfilerCallbackMstxOnly<false>;
  return at::addThreadLocalCallback(at::RecordFunctionCallback(start, end).scopes(scopes));
}

static void registerCallback(const std::unordered_set<at::RecordScope>& scopes, bool mstx_only = false) {
  auto registeration_state_ptr = NpuProfilerThreadLocalState::getTLS();
  TORCH_INTERNAL_ASSERT(registeration_state_ptr, "Expected profiler state set", PROF_ERROR(ErrCode::PTR));
  auto handle = mstx_only ? registerMstxOnlyCallback(scopes)
                          : registerFrameworkOpCallback(registeration_state_ptr->config().report_input_shapes, scopes);
  registeration_state_ptr->setCallbackHandle(handle);
}

void warmupNpuProfiler(const NpuProfilerConfig& config, const std::set<NpuActivityType>& activities) {
  bool cpu_trace = activities.count(NpuActivityType::CPU);
  ExperimentalConfig experimental_config = config.experimental_config;
  NpuTraceConfig npu_config = {
      experimental_config.trace_level,
      experimental_config.metrics,
      config.profile_memory,
      config.record_shapes,
      experimental_config.l2_cache,
      experimental_config.record_op_args,
      experimental_config.msprof_tx,
      experimental_config.op_attr,
      experimental_config.host_sys,
      experimental_config.mstx_domain_include,
      experimental_config.mstx_domain_exclude,
      experimental_config.sys_io,
      experimental_config.sys_interconnection,
      experimental_config.ftrace,
      experimental_config.ftrace_period,
      experimental_config.ftrace_bufsize,
      experimental_config.op_type_include};
  ProfilerMgr::GetInstance()->Warmup(npu_config, cpu_trace);
}

void enableProfilerInChildThread(const NpuProfilerConfig& config) {
  std::set<NpuActivityType> activities{NpuActivityType::CPU};
  auto state = std::make_shared<NpuProfilerThreadLocalState>(config, activities);
  if (c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::PROFILER_STATE) != nullptr) {
    ASCEND_LOGE("Ascend Pytorch CPU Profiler is already enabled.");
    return;
  }
  c10::ThreadLocalDebugInfo::_push(c10::DebugInfoKind::PROFILER_STATE, state);
  registerCallback({});
  if (state->tracePython()) {
    python_tracer::call(python_tracer::Command::kStartOne);
  }
}

void startNpuProfiler(
    const NpuProfilerConfig& config,
    const std::set<NpuActivityType>& activities,
    const std::unordered_set<at::RecordScope>& scopes) {
  auto state = std::make_shared<NpuProfilerThreadLocalState>(config, activities);
  if (c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::PROFILER_STATE) != nullptr) {
    ASCEND_LOGE("Profiler is already enabled.");
    return;
  }
  c10::ThreadLocalDebugInfo::_push(c10::DebugInfoKind::PROFILER_STATE, state);
  bool cpu_trace = activities.count(NpuActivityType::CPU);
  ExperimentalConfig experimental_config = config.experimental_config;
  NpuTraceConfig npu_config = {
      experimental_config.trace_level,
      experimental_config.metrics,
      config.profile_memory,
      config.record_shapes,
      experimental_config.l2_cache,
      experimental_config.record_op_args,
      experimental_config.msprof_tx,
      experimental_config.op_attr,
      experimental_config.host_sys,
      experimental_config.mstx_domain_include,
      experimental_config.mstx_domain_exclude,
      experimental_config.sys_io,
      experimental_config.sys_interconnection,
      experimental_config.ftrace,
      experimental_config.ftrace_period,
      experimental_config.ftrace_bufsize,
      experimental_config.op_type_include};
  ProfilerMgr::GetInstance()->Start(npu_config, cpu_trace);
  if (state->tracePython()) {
    python_tracer::call(python_tracer::Command::kStartAll);
  }
  if (cpu_trace) {
    registerCallback(scopes);
  } else if (
      activities.count(NpuActivityType::NPU) && experimental_config.msprof_tx &&
      (scopes.empty() || scopes.count(at::RecordScope::USER_SCOPE))) {
    // Device annotations still need RecordFunction callbacks when CPU tracing is disabled.
    registerCallback({at::RecordScope::USER_SCOPE}, /*mstx_only=*/true);
  }
}

void disableProfilerInChildThread() {
  auto state = c10::ThreadLocalDebugInfo::_pop(c10::DebugInfoKind::PROFILER_STATE);
  auto state_ptr = static_cast<NpuProfilerThreadLocalState*>(state.get());
  if (state_ptr == nullptr) {
    ASCEND_LOGE("Can't disable Ascend Pytorch CPU Profiler when it's not running.");
    return;
  }
  if (state_ptr->tracePython()) {
    python_tracer::call(python_tracer::Command::kStopOne);
  }
}

void stopNpuProfiler() {
  if (!torch::autograd::profiler::profilerEnabled()) {
    ASCEND_LOGE("Can't stop Ascend Pytorch Profiler when it's not started.");
    return;
  }
  auto state = c10::ThreadLocalDebugInfo::_pop(c10::DebugInfoKind::PROFILER_STATE);
  auto state_ptr = static_cast<NpuProfilerThreadLocalState*>(state.get());
  if (state_ptr == nullptr) {
    ASCEND_LOGE("Can't disable Ascend Pytorch Profiler when it's not running.");
    return;
  }
  if (state_ptr->hasCallbackHandle()) {
    at::removeCallback(state_ptr->callbackHandle());
  }
  if (state_ptr->tracePython()) {
    python_tracer::call(python_tracer::Command::kStop);
    python_tracer::call(python_tracer::Command::kClear);
  }
  ProfilerMgr::GetInstance()->Stop();
}

void finalizeNpuProfiler() {
  ProfilerMgr::GetInstance()->Finalize();
}

void reportMarkDataToNpuProfiler(uint32_t category, const std::string& msg, uint64_t correlation_id) {
  ProfilerMgr::GetInstance()->UploadWithLock(std::make_unique<torch_npu::toolkit::profiler::OpMarkData>(
      static_cast<int64_t>(Utils::GetClockTime()), category, correlation_id, Utils::GetTid(), Utils::GetPid(), msg));
}

namespace {

struct MemoryTotals {
  int64_t allocated = 0;
  int64_t reserved = 0;
};

struct DeviceMemoryTotals {
  MemoryTotals caching;
  MemoryTotals workspace;

  void update(MemoryComponentType component, int64_t allocated, int64_t reserved) {
    auto& totals = component == MemoryComponentType::CACHING_ALLOCATOR ? caching : workspace;
    totals = {allocated, reserved};
  }
};

struct ProfilerMemoryStats {
  std::mutex mutex;
  std::map<int8_t, DeviceMemoryTotals> devices;
};

ProfilerMemoryStats& memoryStats() {
  static ProfilerMemoryStats stats;
  return stats;
}

} // namespace

void reportMemoryDataToNpuProfiler(const MemoryUsage& data) {
  if (!ProfilerMgr::GetInstance()->ReportMemEnable().load()) {
    if (!c10::memoryProfilingEnabled()) {
      return;
    }
    auto& stats = memoryStats();
    std::lock_guard<std::mutex> lock(stats.mutex);
    auto& totals = stats.devices[data.device_index];
    const auto component = static_cast<MemoryComponentType>(data.component_type);
    const auto data_type = static_cast<MemoryDataType>(data.data_type);
    // Workspace backing allocations only change reserved bytes. Report its
    // logical allocations/frees, and skip Caching's delayed block-free events.
    const bool report_to_native =
        (data_type == MemoryDataType::MEMORY_MALLOC || data_type == MemoryDataType::MEMORY_FREE) &&
        (component != MemoryComponentType::WORKSPACE_ALLOCATOR || data.total_allocated != totals.workspace.allocated);
    // Reading the other allocator here would acquire its lock and can deadlock.
    // Changes outside native memory profiling and Caching reservation-only
    // changes are reflected once that allocator reports through this branch.
    totals.update(component, data.total_allocated, data.total_reserved);
    if (report_to_native) {
      c10::reportMemoryUsageToProfiler(
          reinterpret_cast<void*>(data.ptr),
          data.alloc_size,
          totals.caching.allocated + totals.workspace.allocated,
          totals.caching.reserved + totals.workspace.reserved,
          c10::Device(static_cast<c10::DeviceType>(data.device_type), data.device_index));
    }
    return;
  }
  int64_t stream_id = 0;
  if (c10_npu::acl::IsExistRtGetStreamId()) {
    int32_t stream_ptr = 0;
    if (c10_npu::acl::AclrtStreamGetId(data.stream, &stream_ptr) != ACL_ERROR_NONE) {
      stream_id = -1;
    } else {
      stream_id = stream_ptr;
    }
  } else {
    stream_id = reinterpret_cast<int64_t>(data.stream);
  }
  ProfilerMgr::GetInstance()->UploadWithLock(std::make_unique<torch_npu::toolkit::profiler::MemoryData>(
      data.ptr,
      static_cast<int64_t>(Utils::GetClockTime()),
      data.alloc_size,
      data.total_allocated,
      data.total_reserved,
      data.total_active,
      stream_id,
      data.device_type,
      data.device_index,
      data.component_type,
      data.data_type,
      data.allocator_type,
      Utils::GetTid(),
      Utils::GetPid()));
}
} // namespace profiler
} // namespace torch_npu
