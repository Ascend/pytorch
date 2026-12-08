#include "torch_npu/csrc/toolkit/profiler/inc/data_reporter.h"

#include "torch_npu/csrc/toolkit/profiler/inc/op_name_interner.h"

namespace torch_npu {
namespace toolkit {
namespace profiler {
namespace {
// Dtype tag -> original string (TypeMeta::name() views static tables, so the
// view is safe); identical to the original output.
std::string_view RestoreDtypeName(uint8_t tag)
{
    if (IsTensorDType(tag)) {
        return c10::scalarTypeToTypeMeta(static_cast<c10::ScalarType>(tag)).name();
    }
    switch (static_cast<DTypeTag>(tag)) {
        case DTypeTag::TensorList:
            return "TensorList";
        case DTypeTag::Scalar:
            return "Scalar";
        case DTypeTag::ScalarList:
            return "ScalarList";
        default:
            return "None";
    }
}
} // namespace

TensorMetadata::TensorMetadata(const at::Tensor &t)
{
    WeakTensor weak_t = WeakTensor(t);
    impl_ = weak_t.get();
    ptr_ = t.has_storage() ? t.storage().data() : nullptr;
    device_type_ = static_cast<int>(t.device().type());
    device_index_ = static_cast<int>(t.device().index());
    dtype_ = std::string(scalarTypeToTypeMeta(t.scalar_type()).name());
    dtype_size_ = static_cast<uint64_t>(c10::elementSize(t.scalar_type()));
    auto tensor_sizes = t.sizes();
    sizes_.assign(tensor_sizes.begin(), tensor_sizes.end());
    if (t.layout() == at::kStrided) {
        auto tensor_strides = t.strides();
        strides_.assign(tensor_strides.begin(), tensor_strides.end());
    }
}

std::vector<uint8_t> OpRangeData::encode()
{
    std::vector<uint8_t> result;
    encodeFixedData<int64_t>({start_ns, end_ns, sequence_number}, result);
    encodeFixedData<uint64_t>({process_id, start_thread_id, end_thread_id, forward_thread_id}, result);
    encodeFixedData<uint8_t>({scope}, result);
    result.push_back(is_async);

    // NAME: copy under the shared lock, encode outside it -- no pointer escapes.
    const std::string *name = &name_overflow_;
    std::string name_copy;
    if (name_id != kOverflowId && OpNameInterner::Get().CopyName(name_id, name_copy)) {
        name = &name_copy;
    }
    encodeStrData(static_cast<uint16_t>(OpRangeDataType::NAME), *name, result);

    // INPUT_DTYPES / INPUT_SHAPES: restored through the original encoding
    // helpers, so the byte stream is unchanged.
    if (shape_overflow != 0) {
        // overflow slow path: vector fields, encoded exactly as before
        if (!input_dtypes_overflow.empty()) {
            encodeStrArrayData(static_cast<uint16_t>(OpRangeDataType::INPUT_DTYPES), input_dtypes_overflow, result);
        }
        if (!input_shapes_overflow.empty()) {
            encode2DIntegerMatrixDatas<int64_t>(
                static_cast<uint16_t>(OpRangeDataType::INPUT_SHAPES), input_shapes_overflow, result);
        }
    } else if (input_count > 0) {
        // compact path: reads bounded by input_count (Reset keeps tags/ranks clean)
        std::vector<std::string> dtype_strs;
        dtype_strs.reserve(input_count);
        for (uint8_t i = 0; i < input_count; ++i) {
            dtype_strs.emplace_back(RestoreDtypeName(input_dtype_tags[i]));
        }
        encodeStrArrayData(static_cast<uint16_t>(OpRangeDataType::INPUT_DTYPES), dtype_strs, result);

        std::vector<std::vector<int64_t>> shape_vecs;
        shape_vecs.reserve(input_count);
        for (uint8_t i = 0; i < input_count; ++i) {
            const auto &sh = input_shapes_buf[i];
            if (sh.rank < 0) {
                shape_vecs.emplace_back(); // no shape: empty vector, as before
                continue;
            }
            shape_vecs.emplace_back(sh.dims, sh.dims + sh.rank);
        }
        encode2DIntegerMatrixDatas<int64_t>(static_cast<uint16_t>(OpRangeDataType::INPUT_SHAPES), shape_vecs, result);
    }
    if (!input_tensors.empty()) {
        encodeTensors(static_cast<uint16_t>(OpRangeDataType::INPUT_TENSORS), input_tensors, result);
    }
    if (!input_tensorlists.empty()) {
        encodeTensorLists(static_cast<uint16_t>(OpRangeDataType::INPUT_TENSORLISTS), input_tensorlists, result);
    }
    if (!input_scalars.empty()) {
        encodeStrArrayData(static_cast<uint16_t>(OpRangeDataType::INPUT_SCALARS), input_scalars, result);
    }
    if (!stack.empty()) {
        encodeStrArrayData(static_cast<uint16_t>(OpRangeDataType::STACK), stack, result);
    }
    if (!module_hierarchy.empty()) {
        encodeStrArrayData(static_cast<uint16_t>(OpRangeDataType::MODULE_HIERARCHY), module_hierarchy, result);
    }
    if (!extra_args.empty()) {
        encodeMapData(static_cast<uint16_t>(OpRangeDataType::EXTRA_ARGS), extra_args, result);
    }

    std::vector<uint8_t> resultTLV;
    uint16_t dataType = static_cast<uint16_t>(FwkDataType::OP_RANGE_DATA);
    for (size_t i = 0; i < sizeof(uint16_t); ++i) {
        resultTLV.push_back((dataType >> (i * 8)) & 0xff);
    }
    uint32_t length = result.size();
    for (size_t i = 0; i < sizeof(uint32_t); ++i) {
        resultTLV.push_back((length >> (i * 8)) & 0xff);
    }
    resultTLV.insert(resultTLV.end(), result.cbegin(), result.cend());
    return resultTLV;
}

std::vector<uint8_t> OpMarkData::encode()
{
    std::vector<uint8_t> result;
    encodeFixedData<int64_t>({time_ns}, result);
    encodeFixedData<uint64_t>({category, correlation_id, thread_id, process_id}, result);
    encodeStrData(static_cast<uint16_t>(OpMarkDataType::NAME), name, result);

    std::vector<uint8_t> resultTLV;
    uint16_t dataType = static_cast<uint16_t>(FwkDataType::OP_MARK_DATA);
    for (size_t i = 0; i < sizeof(uint16_t); ++i) {
        resultTLV.push_back((dataType >> (i * 8)) & 0xff);
    }
    uint32_t length = result.size();
    for (size_t i = 0; i < sizeof(uint32_t); ++i) {
        resultTLV.push_back((length >> (i * 8)) & 0xff);
    }
    resultTLV.insert(resultTLV.end(), result.cbegin(), result.cend());
    return resultTLV;
}

std::vector<uint8_t> MemoryData::encode()
{
    std::vector<uint8_t> result;
    encodeFixedData<int64_t>({ptr, time_ns, alloc_size, total_allocated,
                              total_reserved, total_active, stream_ptr},
                             result);
    encodeFixedData<int8_t>({device_type, device_index}, result);
    encodeFixedData<uint8_t>({component_type, data_type, allocator_type}, result);
    encodeFixedData<uint64_t>({thread_id, process_id}, result);

    std::vector<uint8_t> resultTLV;
    uint16_t dataType = static_cast<uint16_t>(FwkDataType::MEMORY_DATA);
    for (size_t i = 0; i < sizeof(uint16_t); ++i) {
        resultTLV.push_back((dataType >> (i * 8)) & 0xff);
    }
    uint32_t length = result.size();
    for (size_t i = 0; i < sizeof(uint32_t); ++i) {
        resultTLV.push_back((length >> (i * 8)) & 0xff);
    }
    resultTLV.insert(resultTLV.end(), result.cbegin(), result.cend());
    return resultTLV;
}

std::vector<uint8_t> PythonTracerFuncData::encode()
{
    std::vector<uint8_t> result;
    for (const auto& item : events) {
        encodeFixedData<uint64_t>({item.ts_, item.tid_, process_id, item.key_}, result);
        encodeFixedData<uint8_t>({item.tag_}, result);
    }
    return result;
}

std::vector<uint8_t> PythonTracerHashData::encode()
{
    std::vector<uint8_t> result;
    for (const auto& item : hash_data) {
        std::vector<uint8_t> item_data;
        encodeFixedData<uint64_t>({item.first}, item_data);
        encodeStrData(static_cast<uint16_t>(PythonTracerHashDataType::VALUE), item.second, item_data);

        std::vector<uint8_t> tlv_data;
        uint16_t dataType = static_cast<uint16_t>(FwkDataType::PYTHON_TRACER_HASH_DATA);
        for (size_t i = 0; i < sizeof(uint16_t); ++i) {
            tlv_data.push_back((dataType >> (i * 8)) & 0xff);
        }
        uint32_t length = item_data.size();
        for (size_t i = 0; i < sizeof(uint32_t); ++i) {
            tlv_data.push_back((length >> (i * 8)) & 0xff);
        }
        tlv_data.insert(tlv_data.end(), item_data.cbegin(), item_data.cend());
        result.insert(result.end(), tlv_data.cbegin(), tlv_data.cend());
    }
    return result;
}

std::vector<uint8_t> ParamTensorData::encode()
{
    std::vector<uint8_t> result;
    for (const auto& item : module_param_data) {
        std::vector<uint8_t> item_data;
        encodeFixedData<uint64_t>({item.first}, item_data);
        encodeModuleParams(static_cast<uint16_t>(ParamTensorDataType::MODULE_PARAM), item.second, item_data);

        std::vector<uint8_t> tlv_data;
        uint16_t dataType = static_cast<uint16_t>(FwkDataType::PARAM_TENSOR_DATA);
        for (size_t i = 0; i < sizeof(uint16_t); ++i) {
            tlv_data.push_back((dataType >> (i * 8)) & 0xff);
        }
        uint32_t length = item_data.size();
        for (size_t i = 0; i < sizeof(uint32_t); ++i) {
            tlv_data.push_back((length >> (i * 8)) & 0xff);
        }
        tlv_data.insert(tlv_data.end(), item_data.cbegin(), item_data.cend());
        result.insert(result.end(), tlv_data.cbegin(), tlv_data.cend());
    }
    for (const auto& item : optimizer_param_data) {
        std::vector<uint8_t> item_data;
        encodeFixedData<uint64_t>({item.first}, item_data);
        encodeOptimizerParams(static_cast<uint16_t>(ParamTensorDataType::OPTIMIZER_PARAM), item.second, item_data);

        std::vector<uint8_t> tlv_data;
        uint16_t dataType = static_cast<uint16_t>(FwkDataType::PARAM_TENSOR_DATA);
        for (size_t i = 0; i < sizeof(uint16_t); ++i) {
            tlv_data.push_back((dataType >> (i * 8)) & 0xff);
        }
        uint32_t length = item_data.size();
        for (size_t i = 0; i < sizeof(uint32_t); ++i) {
            tlv_data.push_back((length >> (i * 8)) & 0xff);
        }
        tlv_data.insert(tlv_data.end(), item_data.cbegin(), item_data.cend());
        result.insert(result.end(), tlv_data.cbegin(), tlv_data.cend());
    }
    return result;
}
} // profiler
} // toolkit
} // torch_npu
