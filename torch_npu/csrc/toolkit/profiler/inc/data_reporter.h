#pragma once
#include "torch_npu/csrc/core/npu/NPUMacros.h"

#include "torch_npu/csrc/profiler/containers.h"
#include "torch_npu/csrc/profiler/python_tracer_types.h"
#include "torch_npu/csrc/toolkit/profiler/inc/op_name_interner.h"

#include <stdint.h>
#include <array>
#include <sstream>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <string>
#include <utility>

#include <ATen/core/ivalue.h>
#include <ATen/record_function.h>
#include <c10/core/ScalarType.h>

namespace torch_npu {
namespace toolkit {
namespace profiler {

template<typename T>
std::string to_string(T value)
{
    std::ostringstream oss;
    oss << value;
    return oss.str();
}

template<typename T>
void encodeFixedData(const std::vector<T> &datas, std::vector<uint8_t> &result)
{
    for (auto data : datas) {
        for (size_t i = 0; i < sizeof(T); ++i) {
            result.push_back((static_cast<size_t>(data) >> (i * 8)) & 0xff);
        }
    }
}

inline void encodeStrData(uint16_t type, const std::string &data, std::vector<uint8_t> &result)
{
    for (size_t i = 0; i < sizeof(uint16_t); ++i) {
        result.push_back((type >> (i * 8)) & 0xff);
    }
    uint32_t length = data.size();
    for (size_t i = 0; i < sizeof(uint32_t); ++i) {
        result.push_back((length >> (i * 8)) & 0xff);
    }
    for (const auto &c : data) {
        result.push_back(c);
    }
}

inline void encodeStrArrayData(uint16_t type, const std::vector<std::string> &datas, std::vector<uint8_t> &result)
{
    std::string rst;
    for (auto str : datas) {
        rst += (str + ";");
    }
    if (!rst.empty()) {
        rst.pop_back();
    }
    encodeStrData(type, rst, result);
}

inline void encodeMapData(uint16_t type, const std::unordered_map<std::string, c10::IValue> &datas,
    std::vector<uint8_t> &result)
{
    std::string rst;
    for (auto &entry : datas) {
        rst += entry.first + ":" + to_string(entry.second) + ";";
    }
    if (!rst.empty()) {
        rst.pop_back();
    }
    encodeStrData(type, rst, result);
}

template <typename T>
void encode2DIntegerMatrixDatas(uint16_t type, std::vector<std::vector<T>> &datas, std::vector<uint8_t> &result)
{
    std::string rst;
    for (auto tensor : datas) {
        std::stringstream ss;
        copy(tensor.begin(), tensor.end(), std::ostream_iterator<T>(ss, ","));
        std::string str = ss.str();
        if (!str.empty()) {
            str.pop_back();
        }
        rst += (str + ";");
    }
    if (!rst.empty()) {
        rst.pop_back();
    }
    encodeStrData(type, rst, result);
}

class WeakTensor {
public:
    explicit WeakTensor(const at::Tensor& t) : weak_self_(t.getIntrusivePtr()) {}

    auto get() const
    {
        return (c10::TensorImpl*)(weak_self_._unsafe_get_target());
    }

private:
    c10::weak_intrusive_ptr<c10::TensorImpl> weak_self_;
};

struct C10_NPU_API TensorMetadata {
    TensorMetadata() = default;
    explicit TensorMetadata(const at::Tensor &t);

    c10::TensorImpl* impl_;
    const void* ptr_;
    std::string dtype_;
    uint64_t dtype_size_{ 0 };
    std::vector<int64_t> sizes_;
    std::vector<int64_t> strides_;
    int device_type_{ 0 };
    int device_index_{ -1 };
};

struct ModuleParam {
    std::string name_;
    TensorMetadata metadata_;
    c10::optional<TensorMetadata> grad_;
};

struct OptimizerParam {
    TensorMetadata metadata_;
    c10::optional<TensorMetadata> grad_;
    std::vector<std::pair<std::string, TensorMetadata>> state_;
};

inline void appendWithDelimiter(std::ostringstream &oss, const std::string &str, char delimiter = ';')
{
    oss << str << delimiter;
}

inline std::string removeLastCharAndReturn(std::ostringstream &oss)
{
    std::string str = oss.str();
    if (!str.empty()) {
        str.pop_back();
    }
    return str;
}

template<typename T>
std::string VectorToString(const std::vector<T> &vec)
{
    std::ostringstream oss;
    if (!vec.empty()) {
        std::copy(vec.begin(), vec.end(), std::ostream_iterator<T>(oss, ","));
        std::string result = oss.str();
        result.pop_back();
        return result;
    }
    return "";
}

inline void encodeTensor(const TensorMetadata &t, std::ostringstream &oss)
{
    // append impl, ptr
    appendWithDelimiter(oss, to_string(t.impl_));
    appendWithDelimiter(oss, (t.ptr_ == nullptr) ? "" : to_string(t.ptr_));

    // append dtype, dtype_size, sizes and strides
    appendWithDelimiter(oss, t.dtype_);
    appendWithDelimiter(oss, to_string(t.dtype_size_));
    appendWithDelimiter(oss, VectorToString(t.sizes_));
    appendWithDelimiter(oss, VectorToString(t.strides_));

    // append device info
    appendWithDelimiter(oss, to_string(t.device_type_));
    oss << to_string(t.device_index_);
}

inline void encodeTensors(uint16_t type, std::vector<TensorMetadata> tensors, std::vector<uint8_t> &result)
{
    std::ostringstream oss;
    for (auto &tensor : tensors) {
        encodeTensor(tensor, oss);
        oss << ")";
    }
    std::string str = removeLastCharAndReturn(oss);
    encodeStrData(type, str, result);
}

inline void encodeTensorLists(uint16_t type, std::vector<std::vector<TensorMetadata>> tensorlists,
    std::vector<uint8_t> &result)
{
    std::ostringstream oss;
    for (auto &tensorlist : tensorlists) {
        for (auto &tensor : tensorlist) {
            encodeTensor(tensor, oss);
            oss << ")";
        }
        oss << "}";
    }
    std::string str = removeLastCharAndReturn(oss);
    encodeStrData(type, str, result);
}

inline void encodeModuleParams(uint16_t type, std::vector<ModuleParam> params, std::vector<uint8_t> &result)
{
    std::ostringstream oss;
    for (auto &param : params) {
        appendWithDelimiter(oss, param.name_, ')');
        encodeTensor(param.metadata_, oss);
        oss << ")";
        if (param.grad_.has_value()) {
            encodeTensor(*(param.grad_), oss);
        }
        oss << "}";
    }
    std::string str = removeLastCharAndReturn(oss);
    encodeStrData(type, str, result);
}

inline void encodeOptimizerParams(uint16_t type, std::vector<OptimizerParam> params, std::vector<uint8_t> &result)
{
    std::ostringstream oss;
    for (auto &param : params) {
        encodeTensor(param.metadata_, oss);
        oss << ")";
        if (param.grad_.has_value()) {
            encodeTensor(*(param.grad_), oss);
        }
        oss << ")";
        for (auto s : param.state_) {
            appendWithDelimiter(oss, s.first, '>');
            encodeTensor(s.second, oss);
            oss << "]";
        }
        oss << "}";
    }
    std::string str = removeLastCharAndReturn(oss);
    encodeStrData(type, str, result);
}

enum class FwkDataType {
    OP_RANGE_DATA = 1,
    OP_MARK_DATA = 2,
    MEMORY_DATA = 3,
    PYTHON_TRACER_HASH_DATA = 4,
    PARAM_TENSOR_DATA = 5,
    PYTHON_TRACER_FUNC_DATA = 6, // not serialized as a TLV outer type; only for type_ routing
};

// Stamped by the derived ctor; the dumper routes pooled objects back to their
// pool via it (no string compare, no virtual call).
struct BaseReportData {
    int32_t device_id{ 0 };
    std::string tag;
    FwkDataType type_;
    BaseReportData(int32_t device_id, std::string tag, FwkDataType type)
        : device_id(device_id), tag(std::move(tag)), type_(type) {}
    virtual ~BaseReportData() = default;
    virtual std::vector<uint8_t> encode() = 0;
};

enum class OpRangeDataType {
    IS_ASYNC = 1,
    NAME = 2,
    INPUT_DTYPES = 3,
    INPUT_SHAPES = 4,
    INPUT_TENSORS = 5,
    INPUT_TENSORLISTS = 6,
    INPUT_SCALARS = 7,
    STACK = 8,
    MODULE_HIERARCHY = 9,
    EXTRA_ARGS = 10,
    RESERVED = 30,
};

// c10::ScalarType values (< 200) double as tags; non-tensor inputs use the
// 200+ reserved range, restored on decode.
enum class DTypeTag : uint8_t {
    None = 200, // original output "None"
    TensorList = 201, // original output "TensorList"
    Scalar = 202, // original output "Scalar"
    ScalarList = 203, // original output "ScalarList"
};

inline bool IsTensorDType(uint8_t tag)
{
    return tag < static_cast<uint8_t>(DTypeTag::None);
}

// compile-time guard: ScalarType values must stay below the reserved range
static_assert(
    static_cast<uint8_t>(c10::ScalarType::NumOptions) < static_cast<uint8_t>(DTypeTag::None),
    "ScalarType values collide with DTypeTag reserved range");

// allocation-free shape buffer; ranks > 8 take the overflow path (NPU tensors
// are capped at 8 dims, so every NPU tensor stays on the compact path)
constexpr size_t kOpShapeMaxRank = 8;
struct CompactShape {
    int8_t rank{ -1 }; // -1 = no shape, encodes like the original empty vector
    int64_t dims[kOpShapeMaxRank]; // bounded by rank on read, no zeroing needed
};

// beyond it the overflow slow path applies
constexpr size_t kOpInputsMax = 16;

// Default-filled tags: None (not 0 = Undefined) so that even a misread past
// input_count restores a legal "None".
constexpr std::array<uint8_t, kOpInputsMax> MakeNoneDtypeTags()
{
    std::array<uint8_t, kOpInputsMax> tags{};
    for (size_t i = 0; i < kOpInputsMax; ++i) {
        tags[i] = static_cast<uint8_t>(DTypeTag::None);
    }
    return tags;
}

struct OpRangeData : BaseReportData {
    // Capacity limit: in-flight ~ 6144 (Global + HeapFallback, approximate;
    // ~9.5MB at ~1.5KB each), so Acquire drops before the ring (2^20) fills.
    // Withstand window = 6144 / event rate (~61ms at 1e5/s, ~6ms at 1e6/s).
    // Global caps free_list_ (idle objects); HeapFallback > Global because a
    // steady-state free_list is usually empty (live objects sit in the ring).
    static constexpr size_t kPoolGlobalCap = 2048;
    // TLS is refilled only when empty, one kRefillBatch (16) at a time, so it
    // never holds more than 16 -- this cap states the real resident bound.
    static constexpr size_t kPoolTlsCap = 16;
    static constexpr size_t kPoolHeapFallbackCap = 4096;

    int64_t start_ns{ 0 };
    int64_t end_ns{ 0 };
    int64_t sequence_number{ 0 };
    uint64_t process_id{ 0 };
    uint64_t start_thread_id{ 0 };
    uint64_t end_thread_id{ 0 };
    uint64_t forward_thread_id{ 0 };
    bool is_async{ false };
    // ---- compact hot path: intern id + fixed-size buffers, no heap allocation
    // kOverflowId, not 0: a missed backfill must encode an empty string rather
    // than the name bound to id 0 (same sentinel as ResetForReuse).
    uint32_t name_id{ kOverflowId };
    uint8_t scope{ 0 };
    uint8_t input_count{ 0 }; // valid inputs (<= kOpInputsMax)
    uint8_t shape_overflow{ 0 }; // 1 = a precheck limit was hit, event takes the slow path
    std::array<uint8_t, kOpInputsMax> input_dtype_tags = MakeNoneDtypeTags(); // DTypeTag or c10::ScalarType
    std::array<CompactShape, kOpInputsMax> input_shapes_buf{};
    // ---- overflow slow path (mutually exclusive with the compact path);
    // ---- name_overflow_ carries the raw string when the intern table is full
    std::vector<std::string> input_dtypes_overflow;
    std::vector<std::vector<int64_t>> input_shapes_overflow;
    std::string name_overflow_;
    // ---- only under report_details (shapes && (stack||modules) && memory)
    std::vector<TensorMetadata> input_tensors;
    std::vector<std::vector<TensorMetadata>> input_tensorlists;
    std::vector<std::string> input_scalars;
    std::vector<std::string> stack;
    std::vector<std::string> module_hierarchy;
    std::unordered_map<std::string, c10::IValue> extra_args;
    OpRangeData() : BaseReportData(0, "torch.op_range", FwkDataType::OP_RANGE_DATA) {}

    // Pool contract: Acquire hands out clean objects; caller-owned fields
    // (start_ns etc.) are assigned right after. end_ns is cleared because only
    // the end callback sets it.
    void ResetForReuse()
    {
        end_ns = 0;
        // sentinel: a missed name backfill encodes an empty string, never the
        // name bound to id 0
        name_id = kOverflowId;
        scope = 0;
        input_count = 0;
        shape_overflow = 0;
        // defensive: tags to None, ranks to -1 (a misread restores legal values)
        input_dtype_tags.fill(static_cast<uint8_t>(DTypeTag::None));
        for (auto &sh : input_shapes_buf) {
            sh.rank = -1;
        }
        input_tensors.clear();
        input_tensorlists.clear();
        input_scalars.clear();
        stack.clear();
        module_hierarchy.clear();
        extra_args.clear();
        input_dtypes_overflow.clear();
        input_shapes_overflow.clear();
        name_overflow_.clear();
    }

    std::vector<uint8_t> encode();
};

enum class OpMarkDataType {
    NAME = 1,
};

struct OpMarkData : BaseReportData {
    // Op marks are user-driven and low-frequency: keep the pool small so idle
    // objects do not inflate memory. Hard in-flight bound = Global + HeapFallback.
    static constexpr size_t kPoolGlobalCap = 256;
    static constexpr size_t kPoolTlsCap = 16;
    static constexpr size_t kPoolHeapFallbackCap = 1024;

    int64_t time_ns{ 0 };
    uint64_t category{ 0 };
    uint64_t correlation_id{ 0 };
    uint64_t thread_id{ 0 };
    uint64_t process_id{ 0 };
    std::string name;
    OpMarkData() : BaseReportData(0, "torch.op_mark", FwkDataType::OP_MARK_DATA) {}

    // Pool contract: every field is assigned right after Acquire, so reset all
    // here to guarantee a clean object. name.clear() keeps capacity for reuse.
    void ResetForReuse()
    {
        time_ns = 0;
        category = 0;
        correlation_id = 0;
        thread_id = 0;
        process_id = 0;
        name.clear();
    }

    std::vector<uint8_t> encode();
};

struct MemoryData : BaseReportData {
    // Small (~100B) and high-frequency: allow a larger in-flight bound than
    // OpRangeData while staying bounded (Global caps idle, Heap the rest).
    static constexpr size_t kPoolGlobalCap = 2048;
    static constexpr size_t kPoolTlsCap = 16;
    static constexpr size_t kPoolHeapFallbackCap = 4096;

    int64_t ptr{ 0 };
    int64_t time_ns{ 0 };
    int64_t alloc_size{ 0 };
    int64_t total_allocated{ 0 };
    int64_t total_reserved{ 0 };
    int64_t total_active{ 0 };
    int64_t stream_ptr{ 0 };
    int8_t device_type{ 0 };
    int8_t device_index{ 0 };
    uint8_t component_type{ 0 };
    uint8_t data_type{ 0 };
    uint8_t allocator_type{ 0 };
    uint64_t thread_id{ 0 };
    uint64_t process_id{ 0 };
    MemoryData() : BaseReportData(0, "torch.memory_usage", FwkDataType::MEMORY_DATA) {}

    // Pool contract: fields are assigned right after Acquire; reset all here.
    void ResetForReuse()
    {
        ptr = 0;
        time_ns = 0;
        alloc_size = 0;
        total_allocated = 0;
        total_reserved = 0;
        total_active = 0;
        stream_ptr = 0;
        device_type = 0;
        device_index = 0;
        component_type = 0;
        data_type = 0;
        allocator_type = 0;
        thread_id = 0;
        process_id = 0;
    }

    std::vector<uint8_t> encode();
};

struct C10_NPU_API PythonTracerFuncData : BaseReportData {
    uint64_t process_id{ 0 };
    torch_npu::profiler::AppendOnlyList<torch_npu::profiler::python_tracer::TraceEvent> events;
    PythonTracerFuncData(uint64_t process_id,
        torch_npu::profiler::AppendOnlyList<torch_npu::profiler::python_tracer::TraceEvent> &&events)
        : BaseReportData(0, "torch.python_tracer_func", FwkDataType::PYTHON_TRACER_FUNC_DATA),
          process_id(process_id), events(std::move(events))
    {}
    std::vector<uint8_t> encode();
};

enum class PythonTracerHashDataType { VALUE = 1 };

struct C10_NPU_API PythonTracerHashData : BaseReportData {
    std::vector<std::pair<uint64_t, std::string>> hash_data;
    PythonTracerHashData(std::vector<std::pair<uint64_t, std::string>> hash_data)
        : BaseReportData(0, "torch.python_tracer_hash", FwkDataType::PYTHON_TRACER_HASH_DATA),
          hash_data(std::move(hash_data))
    {}
    std::vector<uint8_t> encode();
};

enum class ParamTensorDataType { MODULE_PARAM = 1, OPTIMIZER_PARAM = 2 };

struct C10_NPU_API ParamTensorData : BaseReportData {
    std::vector<std::pair<uint64_t, std::vector<ModuleParam>>> module_param_data;
    std::vector<std::pair<uint64_t, std::vector<OptimizerParam>>> optimizer_param_data;
    ParamTensorData(std::vector<std::pair<uint64_t, std::vector<ModuleParam>>> module_param_data,
        std::vector<std::pair<uint64_t, std::vector<OptimizerParam>>> optimizer_param_data)
        : BaseReportData(0, "torch.param_tensor_info", FwkDataType::PARAM_TENSOR_DATA),
          module_param_data(std::move(module_param_data)),
          optimizer_param_data(std::move(optimizer_param_data))
    {}
    std::vector<uint8_t> encode();
};
} // profiler
} // toolkit
} // torch_npu
