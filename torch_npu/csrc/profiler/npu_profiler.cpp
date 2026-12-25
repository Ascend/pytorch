#include <cstring>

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
#include "torch_npu/csrc/profiler/profiler_api.h"
#include "torch_npu/csrc/profiler/profiler_callbacks.h"
#include "torch_npu/csrc/profiler/profiler_mgr.h"
#include "torch_npu/csrc/profiler/mstx_range.h"

#include "torch_npu/csrc/toolkit/profiler/common/utils.h"
#include "torch_npu/csrc/toolkit/profiler/inc/data_reporter.h"
#include "torch_npu/csrc/toolkit/profiler/inc/op_name_interner.h"
#include "torch_npu/csrc/toolkit/profiler/inc/report_object_pool.h"
namespace torch_npu {
namespace profiler {
namespace python_tracer {
namespace {
CallFn call_fn;
}

void registerFunctions(CallFn call)
{
    call_fn = call;
}

void call(Command c)
{
    if (call_fn != nullptr) {
        call_fn(c);
    }
}
} // python_tracer
using torch_npu::toolkit::profiler::Utils;
using torch_npu::toolkit::profiler::OpRangeData;
using torch_npu::toolkit::profiler::DTypeTag;
using torch_npu::toolkit::profiler::kOpInputsMax;
using torch_npu::toolkit::profiler::kOpShapeMaxRank;
using torch_npu::toolkit::profiler::ReportObjectPool;
using torch_npu::toolkit::profiler::ReportPoolAcquire;
using torch_npu::toolkit::profiler::ReportPoolId;
using torch_npu::toolkit::profiler::ReportPoolRelease;
using torch_npu::toolkit::profiler::TensorMetadata;
using torch::autograd::profiler::ProfilerConfig;
using torch::autograd::profiler::ProfilerState;
using torch::profiler::impl::ProfilerStateBase;
using torch::profiler::impl::ActiveProfilerType;

struct NpuObserverContext : public at::ObserverContext {
    explicit NpuObserverContext(std::unique_ptr<torch_npu::toolkit::profiler::OpRangeData> data)
        : data_(std::move(data)) {}
    // Backstop: a throw between Acquire and the end callback (stack/module
    // collection, input parsing) must not leak the pool slot. Every normal path
    // moves data_ out first, so this is a no-op there.
    ~NpuObserverContext() override {
        if (data_ != nullptr) {
            ReportPoolRelease(std::move(data_));
        }
    }
    std::unique_ptr<torch_npu::toolkit::profiler::OpRangeData> data_;
    bool mstx_range_pushed_ = false;
};

// Shared memory-event upload: pool Acquire (zero heap in steady state), fill the
// fixed fields, then hand off under the reporter lock. Over the hard bound the
// event is dropped (rare; memory events are frequent but in-flight is bounded).
static void uploadMemoryData(int64_t ptr, int64_t alloc_size, int64_t total_allocated, int64_t total_reserved,
    int64_t total_active, int64_t stream_ptr, int8_t device_type, int8_t device_index, uint8_t component_type,
    uint8_t data_type, uint8_t allocator_type)
{
    using torch_npu::toolkit::profiler::MemoryData;
    auto base = ReportPoolAcquire(ReportPoolId::kMemoryData);
    if (base == nullptr) {
        // Hard bound exceeded (controlled drop): log throttled (1,2,4,8,...);
        // this runs inside the allocator lock, so keep logging rare.
        static std::atomic<uint64_t> drop_cnt{0};
        const uint64_t dropped = drop_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped == 1 || (dropped & (dropped - 1)) == 0) {
            ASCEND_LOGW("Torch memory_usage object pool hard bound hit; dropping events (dropped=%llu).",
                        static_cast<unsigned long long>(dropped));
        }
        return;
    }
    auto data = ReportObjectPool<MemoryData>::Downcast(std::move(base));
    data->ptr = ptr;
    data->time_ns = static_cast<int64_t>(Utils::GetClockTime());
    data->alloc_size = alloc_size;
    data->total_allocated = total_allocated;
    data->total_reserved = total_reserved;
    data->total_active = total_active;
    data->stream_ptr = stream_ptr;
    data->device_type = device_type;
    data->device_index = device_index;
    data->component_type = component_type;
    data->data_type = data_type;
    data->allocator_type = allocator_type;
    data->thread_id = Utils::GetTid();
    data->process_id = Utils::GetPid();
    ProfilerMgr::GetInstance()->UploadWithLock(std::move(data));
}

struct NpuProfilerThreadLocalState : public ProfilerStateBase {
    explicit NpuProfilerThreadLocalState(
        const NpuProfilerConfig &config,
        std::set<NpuActivityType> activities)
        : ProfilerStateBase(ProfilerConfig(ProfilerState::CPU)), npu_config_(config), activities_(std::move(activities))
    {
        // copy value from NpuProfilerConfig to ProfilerConfig for compatibility
        config_.report_input_shapes = config.record_shapes;
        config_.profile_memory = config.profile_memory;
        config_.with_stack = config.with_stack;
        config_.with_flops = config.with_flops;
        config_.with_modules = config.with_modules;
    }
    ~NpuProfilerThreadLocalState() override = default;

    static NpuProfilerThreadLocalState *getTLS()
    {
        return static_cast<NpuProfilerThreadLocalState *>(
            c10::ThreadLocalDebugInfo::get(c10::DebugInfoKind::PROFILER_STATE)
        );
    }

    const std::set<NpuActivityType> &activities() const
    {
        return activities_;
    }

    std::unique_ptr<NpuObserverContext> newOpEvent(const at::RecordFunction &fn)
    {
        // Pool Acquire: steady-state op path has no heap allocation. nullptr =
        // hard bound exceeded (controlled drop); a data_-less context degrades.
        auto base = ReportPoolAcquire(ReportPoolId::kOpRangeData);
        std::unique_ptr<OpRangeData> data;
        if (base != nullptr) {
            data = ReportObjectPool<OpRangeData>::Downcast(std::move(base));
            data->start_ns = static_cast<int64_t>(Utils::GetClockTime());
            data->sequence_number = fn.seqNr();
            data->process_id = Utils::GetPid();
            data->start_thread_id = data->end_thread_id = Utils::GetTid();
            data->forward_thread_id = fn.forwardThreadId();
            data->is_async = fn.isAsync();
        }
        return std::make_unique<NpuObserverContext>(std::move(data));
    }

    bool memoryProfilingEnabled() const
    {
        return config_.profile_memory;
    }

    bool tracePython()
    {
        return (config_.with_stack || config_.with_modules) && activities_.count(NpuActivityType::CPU);
    }

    void setCallbackHandle(at::CallbackHandle handle)
    {
        handle_ = handle;
    }

    at::CallbackHandle callbackHandle() const
    {
        return handle_;
    }

    bool hasCallbackHandle()
    {
        return handle_ > 0;
    }

    // Only CPU
    void reportMemoryUsage(
        void *ptr,
        int64_t alloc_size,
        size_t total_allocated,
        size_t total_reserved,
        c10::Device device)
    {
        if (config_.profile_memory && ProfilerMgr::GetInstance()->ReportEnable().load(std::memory_order_relaxed)) {
            uploadMemoryData(reinterpret_cast<int64_t>(ptr), alloc_size, static_cast<int64_t>(total_allocated),
                static_cast<int64_t>(total_reserved), 0, 0, static_cast<int8_t>(device.type()), device.index(),
                0, 0, 0);
        }
    }

    ActiveProfilerType profilerType() override
    {
        return ActiveProfilerType::NONE;
    }

protected:
    NpuProfilerConfig npu_config_;
    std::set<NpuActivityType> activities_;
    at::CallbackHandle handle_ = 0;
};

std::atomic<bool>& profDataReportEnable()
{
    return ProfilerMgr::GetInstance()->ReportEnable();
}

void initNpuProfiler(const std::string &path, const std::set<NpuActivityType> &activities)
{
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

static std::string parseTypeName(const c10::IValue &value)
{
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

static bool isValidTensor(const at::Tensor& t)
{
    return t.defined() && !t.is_nested() && !t.unsafeGetTensorImpl()->has_symbolic_sizes_strides();
}

static std::vector<TensorMetadata> getTensorList(const c10::IValue value)
{
    std::vector<TensorMetadata> tensor_list;
    for (const auto& t: value.toTensorList()) {
        if (isValidTensor(t)) {
            tensor_list.emplace_back(t);
        }
    }
    return tensor_list;
}

// Overflow slow path: fills the whole event when a precheck limit is
// exceeded; same logic as the original parseInputShapesAndDtypes.
static void FillInputsSlow(const at::RecordFunction &fn,
                           OpRangeData *data,
                           bool report_details)
{
    auto inputs = fn.inputs();
    for (const auto &value : inputs) {
        std::vector<int64_t> shape;
        std::string dtype = "None";
        if (value.isTensor()) {
            const at::Tensor &t = value.toTensor();
            if (isValidTensor(t)) {
                dtype = std::string(scalarTypeToTypeMeta(t.scalar_type()).name());
                for (auto i: t.sizes()) {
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
        data->input_dtypes_overflow.emplace_back(std::move(dtype));
        data->input_shapes_overflow.emplace_back(std::move(shape));
    }
}

// Compact path: dtype/shape as tags + fixed buffers, restored byte-identically
// by encode() on the dumper thread; zero heap allocation, one pass.
static void FillCompactInputs(const at::RecordFunction &fn, OpRangeData &data, bool report_details)
{
    const auto &inputs = fn.inputs();

    // count exceeded: nothing written yet, take the slow path
    if (inputs.size() > kOpInputsMax) {
        FillInputsSlow(fn, &data, report_details);
        data.shape_overflow = 1;
        return;
    }

    uint8_t n = 0;
    for (const auto &value : inputs) {
        uint8_t tag = static_cast<uint8_t>(DTypeTag::None);
        const at::Tensor *tensor = nullptr;
        // Hold the tensor for the whole iteration: value.toTensor() returns by
        // value, so binding a reference to that temporary and storing its
        // address would dangle once this if-block ends (later *tensor /
        // tensor->sizes() reads would be use-after-free).
        at::Tensor tensor_holder;
        if (value.isTensor()) {
            tensor_holder = value.toTensor();
            const at::Tensor &t = tensor_holder;
            if (isValidTensor(t)) {
                if (C10_UNLIKELY(t.sizes().size() > kOpShapeMaxRank)) {
                    // slow path refills everything: clear details to avoid duplicates
                    // (stale compact data is masked by shape_overflow=1)
                    data.input_tensors.clear();
                    data.input_tensorlists.clear();
                    data.input_scalars.clear();
                    FillInputsSlow(fn, &data, report_details);
                    data.shape_overflow = 1;
                    return;
                }
                // the ScalarType value is the encoding, no string construction
                tag = static_cast<uint8_t>(t.scalar_type());
                tensor = &tensor_holder;
            }
        } else if (value.isTensorList()) {
            tag = static_cast<uint8_t>(DTypeTag::TensorList);
        } else if (value.isScalar()) {
            tag = static_cast<uint8_t>(DTypeTag::Scalar);
        } else if (value.isList()) {
            // non-Scalar head encodes as None (original behavior)
            auto listRef = value.toListRef();
            if (listRef.empty() || listRef[0].isScalar()) {
                tag = static_cast<uint8_t>(DTypeTag::ScalarList);
            }
        }

        if (report_details) {
            // same items as the original parseInputShapesAndDtypes
            if (tensor != nullptr) {
                data.input_tensors.emplace_back(*tensor);
            } else if (value.isTensorList()) {
                data.input_tensorlists.emplace_back(std::move(getTensorList(value)));
            } else if (value.isScalar()) {
                data.input_scalars.emplace_back(std::move(parseTypeName(value)));
            }
        }

        data.input_dtype_tags[n] = tag;
        auto &sh = data.input_shapes_buf[n];
        if (tensor != nullptr) {
            const auto sizes = tensor->sizes(); // taken now, restored on the dumper thread
            sh.rank = static_cast<int8_t>(sizes.size()); // precheck guarantees <= kOpShapeMaxRank
            for (size_t i = 0; i < sizes.size(); ++i) {
                sh.dims[i] = sizes[i];
            }
        } else {
            sh.rank = -1;
        }
        ++n;
    }
    data.input_count = n;
}

static void pushRecordFunctionMstxRange(const at::RecordFunction& fn, NpuObserverContext* ctx_ptr) {
    if (fn.scope() == at::RecordScope::USER_SCOPE && ProfilerMgr::GetInstance()->GetNpuTrace().load() &&
        ProfilerMgr::GetInstance()->GetMsprofTx().load()) {
        if (c10_npu::GetLocalDevice() < 0) {
        return;
        }
        auto stream = c10_npu::getCurrentNPUStream();
        ctx_ptr->mstx_range_pushed_ = mstxRangePush(fn.name(), stream.stream(false), DOMAIN_RECORD_FUNCTION.c_str()) >= 0;
    }
}

static std::unique_ptr<at::ObserverContext> startProfilerCallbackFull(const at::RecordFunction& fn) {
    auto state_ptr = NpuProfilerThreadLocalState::getTLS();
    if (!state_ptr) {
        return nullptr;
    }
    const auto& config = state_ptr->config();
    auto ctx_ptr = state_ptr->newOpEvent(fn);
    auto& data_ptr = ctx_ptr->data_;
    if (data_ptr == nullptr) {
        // hard bound exceeded (controlled drop): keep the context so mstx still
        // runs; the end callback skips a data_-less context. A drop makes
        // torch.op_range silently missing, so log it at a throttled rate
        // (1, 2, 4, 8, ... occurrences) instead of staying invisible.
        static std::atomic<uint64_t> drop_cnt{0};
        const uint64_t dropped = drop_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped == 1 || (dropped & (dropped - 1)) == 0) {
            ASCEND_LOGW("Torch op_range object pool hard bound hit; dropping events (dropped=%llu).",
                        static_cast<unsigned long long>(dropped));
        }
        pushRecordFunctionMstxRange(fn, ctx_ptr.get());
        return ctx_ptr;
    }
    data_ptr->scope = static_cast<uint8_t>(fn.scope());

    // TLS hit is lock-free; a full table (kOverflowId) keeps the raw string
    const char* name_str = fn.name();
    if (C10_UNLIKELY(name_str == nullptr)) {
        // stays empty: the original impl was UB here
        data_ptr->name_id = torch_npu::toolkit::profiler::kOverflowId;
    } else {
        data_ptr->name_id = torch_npu::toolkit::profiler::OpNameInterner::Get().Intern(name_str, std::strlen(name_str));
        if (C10_UNLIKELY(data_ptr->name_id == torch_npu::toolkit::profiler::kOverflowId)) {
            data_ptr->name_overflow_ = name_str;
        }
    }

    if (C10_UNLIKELY(config.report_input_shapes)) {
        bool report_details =
            config.report_input_shapes && (config.with_stack || config.with_modules) && config.profile_memory;
        FillCompactInputs(fn, *data_ptr, report_details);
    }
    if (C10_UNLIKELY(config.with_stack && fn.scope() != at::RecordScope::BACKWARD_FUNCTION)) {
        auto cs = torch::profiler::impl::prepareCallstack(torch::jit::currentCallstack());
        cs = cs.empty() ? torch::profiler::impl::prepareCallstack(torch::jit::tracer::pythonCallstack()) : cs;
        data_ptr->stack = torch::profiler::impl::callstackStr(cs);
    }
    if (C10_UNLIKELY(config.with_modules && fn.scope() != at::RecordScope::BACKWARD_FUNCTION)) {
        data_ptr->module_hierarchy = torch::jit::currentModuleHierarchy();
    }
    pushRecordFunctionMstxRange(fn, ctx_ptr.get());
    return ctx_ptr;
}

static std::unique_ptr<at::ObserverContext> startProfilerCallbackMstxOnly(const at::RecordFunction& fn) {
    auto state_ptr = NpuProfilerThreadLocalState::getTLS();
    if (!state_ptr) {
        return nullptr;
    }
    auto ctx_ptr = std::make_unique<NpuObserverContext>(std::unique_ptr<OpRangeData>{});
    pushRecordFunctionMstxRange(fn, ctx_ptr.get());
    return ctx_ptr;
}

static void endProfilerCallback(const at::RecordFunction&, at::ObserverContext* ctx_ptr) {
    auto state_ptr = NpuProfilerThreadLocalState::getTLS();
    if (!state_ptr) {
        // State already gone (e.g. stop() inside an op scope): the context still
        // owns a pooled object, so return it instead of destroying. Pop the mstx
        // range pushed at op start, or it stays open.
        if (ctx_ptr != nullptr) {
            auto* npu_ctx_ptr = static_cast<NpuObserverContext*>(ctx_ptr);
            if (npu_ctx_ptr->mstx_range_pushed_) {
                mstxRangePop(DOMAIN_RECORD_FUNCTION.c_str());
            }
            ReportPoolRelease(std::move(npu_ctx_ptr->data_));
        }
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
    } else {
        // reporting off: return to the pool instead of destroying
        ReportPoolRelease(std::move(data_ptr));
    }
}

static void endProfilerCallbackMstxOnly(const at::RecordFunction&, at::ObserverContext* ctx_ptr) {
  if (ctx_ptr == nullptr) {
    return;
  }
  auto* npu_ctx_ptr = static_cast<NpuObserverContext*>(ctx_ptr);
  TORCH_INTERNAL_ASSERT(npu_ctx_ptr != nullptr, PROF_ERROR(ErrCode::PTR));
  if (npu_ctx_ptr->mstx_range_pushed_) {
    mstxRangePop(DOMAIN_RECORD_FUNCTION.c_str());
  }
}

static void registerCallback(const std::unordered_set<at::RecordScope>& scopes, bool mstx_only = false) {
    auto registeration_state_ptr = NpuProfilerThreadLocalState::getTLS();
    TORCH_INTERNAL_ASSERT(registeration_state_ptr, "Expected profiler state set", PROF_ERROR(ErrCode::PTR));
    auto start_callback = mstx_only ? startProfilerCallbackMstxOnly : startProfilerCallbackFull;
    auto end_callback = mstx_only ? endProfilerCallbackMstxOnly : endProfilerCallback;
    auto handle =
        at::addThreadLocalCallback(at::RecordFunctionCallback(start_callback, end_callback)
                                      .needsInputs(!mstx_only && registeration_state_ptr->config().report_input_shapes)
                                      .scopes(scopes));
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
      experimental_config.ftrace_period, experimental_config.ftrace_bufsize, experimental_config.op_type_include};
  ProfilerMgr::GetInstance()->Warmup(npu_config, cpu_trace);
}

void enableProfilerInChildThread(const NpuProfilerConfig &config)
{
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
      experimental_config.ftrace_period, experimental_config.ftrace_bufsize, experimental_config.op_type_include};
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

void disableProfilerInChildThread()
{
    auto state = c10::ThreadLocalDebugInfo::_pop(c10::DebugInfoKind::PROFILER_STATE);
    auto state_ptr = static_cast<NpuProfilerThreadLocalState *>(state.get());
    if (state_ptr == nullptr) {
        ASCEND_LOGE("Can't disable Ascend Pytorch CPU Profiler when it's not running.");
        return;
    }
    if (state_ptr->tracePython()) {
        python_tracer::call(python_tracer::Command::kStopOne);
    }
}

void stopNpuProfiler()
{
    if (!torch::autograd::profiler::profilerEnabled()) {
        ASCEND_LOGE("Can't stop Ascend Pytorch Profiler when it's not started.");
        return;
    }
    auto state = c10::ThreadLocalDebugInfo::_pop(c10::DebugInfoKind::PROFILER_STATE);
    auto state_ptr = static_cast<NpuProfilerThreadLocalState *>(state.get());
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

void finalizeNpuProfiler()
{
    ProfilerMgr::GetInstance()->Finalize();
}

void reportMarkDataToNpuProfiler(uint32_t category, const std::string &msg, uint64_t correlation_id)
{
    using torch_npu::toolkit::profiler::OpMarkData;
    auto base = ReportPoolAcquire(ReportPoolId::kOpMarkData);
    if (base == nullptr) {
        // Over the pool hard bound: controlled drop; log throttled (1,2,4,8,...)
        // so a dropped torch.op_mark is not silent.
        static std::atomic<uint64_t> drop_cnt{0};
        const uint64_t dropped = drop_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
        if (dropped == 1 || (dropped & (dropped - 1)) == 0) {
            ASCEND_LOGW("Torch op_mark object pool hard bound hit; dropping events (dropped=%llu).",
                        static_cast<unsigned long long>(dropped));
        }
        return;
    }
    auto data = ReportObjectPool<OpMarkData>::Downcast(std::move(base));
    data->time_ns = static_cast<int64_t>(Utils::GetClockTime());
    data->category = category;
    data->correlation_id = correlation_id;
    data->thread_id = Utils::GetTid();
    data->process_id = Utils::GetPid();
    data->name = msg;
    ProfilerMgr::GetInstance()->UploadWithLock(std::move(data));
}

void reportMemoryDataToNpuProfiler(const MemoryUsage& data)
{
    if (!ProfilerMgr::GetInstance()->ReportMemEnable().load()) {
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
    uploadMemoryData(data.ptr, data.alloc_size, data.total_allocated, data.total_reserved, data.total_active,
        stream_id, data.device_type, data.device_index, data.component_type, data.data_type, data.allocator_type);
}
} // profiler
} // torch_npu
