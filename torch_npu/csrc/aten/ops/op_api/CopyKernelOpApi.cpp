// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2023, Facebook CORPORATION.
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
#include <ATen/core/CachingHostAllocator.h>

#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUPeerToPeerAccess.h"
#include "torch_npu/csrc/core/npu/NpuVariables.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/NpuUtils.h"
#include "torch_npu/csrc/framework/contiguous/ContiguousOpt.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/aten/common/InnerNpuNativeFunction.h"
#include "torch_npu/csrc/core/npu/CachingHostAllocator.h"
#include "torch_npu/csrc/custom_dtype/CustomDType.h"
#include "torch_npu/csrc/aten/NPUOpApiNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/FormatHelper.h"
#include "torch_npu/csrc/framework/StorageDescHelper.h"
#include "torch_npu/csrc/aten/common/FormatCastHelper.h"
#include "third_party/op-plugin/op_plugin/utils/op_api_common.h"
#ifndef BUILD_LIBTORCH
#include "torch_npu/csrc/sanitizer/NPUTrace.h"
#endif

namespace at_npu {
namespace native {

namespace {

bool is_aclnn_cast_unsupported_dtype(const at::Tensor& tensor)
{
    // On A2-and-later products, aclnnCast rejects these dtype families.
    aclDataType dtype = c10_npu::GetAclDataType(static_cast<int64_t>(tensor.scalar_type()));
    return dtype == aclDataType::ACL_COMPLEX32 ||
           dtype == aclDataType::ACL_HIFLOAT8 ||
           dtype == aclDataType::ACL_FLOAT8_E5M2 ||
           dtype == aclDataType::ACL_FLOAT8_E4M3FN ||
           dtype == aclDataType::ACL_FLOAT4_E2M1 ||
           dtype == aclDataType::ACL_FLOAT4_E1M2 ||
           dtype == aclDataType::ACL_INT4 ||
           dtype == aclDataType::ACL_HIFLOAT4;
}

bool should_fallback_to_cpu_cast(const at::Tensor& dst, const at::Tensor& src)
{
    const auto soc = c10_npu::GetSocVersion();
    const bool is_a2_or_later =
        ((soc >= c10_npu::SocVersion::Ascend910B1 && soc < c10_npu::SocVersion::Ascend310B1) ||
         (soc >= c10_npu::SocVersion::Ascend910_9391));
    if (!is_a2_or_later) {
        return false;
    }
    return is_aclnn_cast_unsupported_dtype(src) ||
           is_aclnn_cast_unsupported_dtype(dst);
}

} // namespace

// the format of dst and src is base format now
// the dtype of dst and src is same
// and src and dst are contiguous
void copy_between_host_and_device_opapi(at::Tensor& dst, const at::Tensor& src, aclrtMemcpyKind kind,
                                        bool non_blocking)
{
    int64_t nbytes = dst.numel() * dst.element_size();
    c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();

    if (non_blocking) {
        auto ret = CalcuOpUtil::LaunchAsyncCopyTaskWithModeSwitch(dst, nbytes, src, nbytes, kind);
        NPU_CHECK_ERROR(ret);
        ASCEND_LOGD("non_blocking copy without StreamSynchronize.");
        auto& storage = torch_npu::utils::is_npu(dst) ? src.storage() : dst.storage();
        void* currentPtr = torch_npu::utils::is_npu(dst) ? src.data_ptr() : dst.data_ptr();
        process_non_blocking_copy(storage, currentPtr, stream, kind);
    } else {
        aclError error = aclrtSynchronizeStream(stream);
        auto ret = CalcuOpUtil::AclrtMemcpyWithModeSwitch(
            std::make_pair(dst.storage().unsafeGetStorageImpl(), dst.storage_offset() * dst.itemsize()), nbytes,
            std::make_pair(src.storage().unsafeGetStorageImpl(), src.storage_offset() * src.itemsize()), nbytes, kind);
        NPU_CHECK_ERROR(ret, "aclrtMemcpy");
        if (error != ACL_ERROR_NONE) {
            CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(error);
            C10_NPU_SHOW_ERR_MSG();
            if (c10_npu::option::OptionsManager::IsResumeModeEnable()) {
                TORCH_NPU_WARN("ACL stream synchronize failed, error code:", error,
                               ". But in checkpoint-resume mode will not throw exceptions.");
            } else {
                AT_ERROR("ACL stream synchronize failed, error code:", error);
            }
        } else {
#ifndef BUILD_LIBTORCH
            const c10_npu::impl::PyCallbackTrigger* trigger = c10_npu::impl::NPUTrace::getTrace();
            if (C10_UNLIKELY(trigger)) {
                trigger->traceNpuStreamSynchronization(
                    reinterpret_cast<uintptr_t>(stream.stream(false)));
            }
#endif
        }
    }
}

// the format of dst and src is baseformat now, copy d2d
void copy_d2d_baseformat_opapi(at::Tensor& dst, const at::Tensor& src, bool non_blocking)
{
    if (dst.device().index() != src.device().index()) {
        return copy_d2d(dst, src, non_blocking);
    }

    c10_npu::NPUGuard guard(src.device());
    c10::SmallVector<at::Tensor, N> inputs = {src};
    c10::SmallVector<at::Tensor, N> outputs = {dst};
    CalcuOpUtil::CheckMemoryOverLaps(inputs, outputs);

    EXEC_NPU_CMD(aclnnInplaceCopy, dst, src);
}

// the format of dst and src is base format now
// the dtype of dst and src is same
// and src and dst are contiguous
void copy_h2d_baseformat_dtype_contigous_opapi(at::Tensor& dst, const at::Tensor& src, bool non_blocking)
{
    c10_npu::OptionalNPUGuard device_guard;
    device_guard.set_device(dst.device());
    aclrtMemcpyKind kind = aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE;
    copy_between_host_and_device_opapi(dst, src, kind, non_blocking);
}

// the format of dst and src is baseformat now
// the dtype of dst and src is same
// and src and dst are contiguous
void copy_d2h_baseformat_dtype_contigous_opapi(at::Tensor& dst, const at::Tensor& src, bool non_blocking)
{
    c10_npu::OptionalNPUGuard device_guard;
    device_guard.set_device(src.device());
    aclrtMemcpyKind kind = aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST;
    copy_between_host_and_device_opapi(dst, src, kind, non_blocking);
}

void cast_dtype_out_baseformat_opapi(at::Tensor& dst, const at::Tensor& src)
{
    TORCH_INTERNAL_ASSERT(dst.sizes().equals(src.sizes()), OPS_ERROR(ErrCode::VALUE));
    TORCH_INTERNAL_ASSERT(dst.device() == src.device(), OPS_ERROR(ErrCode::VALUE));
    auto dst_scalar_type = dst.scalar_type();
    EXEC_NPU_CMD(aclnnCast, src, dst_scalar_type, dst);
}

// the format of dst and src is baseformat now
void copy_h2d_baseformat_opapi(at::Tensor& dst, const at::Tensor& src, bool non_blocking,
                               bool dst_must_be_contiguous = false)
{
    c10_npu::NPUGuard guard(dst.device());
    bool same_type = (src.dtype() == dst.dtype());
    bool same_size = (src.sizes() == dst.sizes());
    bool dst_is_contiguous = dst_must_be_contiguous ? true : dst.is_contiguous();
    if (same_type && dst_is_contiguous && src.is_contiguous() && same_size) {
        copy_h2d_baseformat_dtype_contigous_opapi(dst, src, non_blocking);
        return;
    }

    at::Tensor dst_contig;
    at::Tensor src_contig;
    if (!same_type && non_blocking && !should_fallback_to_cpu_cast(dst, src)) {
        // keep the H2D leg same-dtype, then cast on device.
        dst_contig = at::empty_like(dst, src.dtype(), LEGACY_CONTIGUOUS_MEMORY_FORMAT);
        src_contig = src.expand_as(dst).contiguous();
    } else {
        dst_contig = dst_is_contiguous ? dst : at::empty_like(dst, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
        src_contig = !same_type ? src.to(dst.dtype()).expand_as(dst).contiguous()
                                : src.expand_as(dst).contiguous();
    }
    // perform a same-dtype copy on contiguous tensors
    TORCH_INTERNAL_ASSERT(dst_contig.sizes().equals(src_contig.sizes()), OPS_ERROR(ErrCode::VALUE));
    TORCH_INTERNAL_ASSERT(dst_contig.scalar_type() == src_contig.scalar_type(), OPS_ERROR(ErrCode::VALUE));
    copy_h2d_baseformat_dtype_contigous_opapi(dst_contig, src_contig, non_blocking);
    // if necessary, copy back into dst
    if (!dst_contig.is_same(dst)) {
        TORCH_INTERNAL_ASSERT(dst_contig.device() == dst.device(), OPS_ERROR(ErrCode::VALUE));
        if (dst_contig.scalar_type() == dst.scalar_type()) {
            copy_d2d_baseformat_opapi(dst, dst_contig, non_blocking);
        } else {
            cast_dtype_out_baseformat_opapi(dst, dst_contig);
        }
    }
}

// the format of dst and src is baseformat now
void copy_d2h_baseformat_opapi(at::Tensor& dst, const at::Tensor& src, bool non_blocking)
{
    c10_npu::NPUGuard guard(src.device());
    bool same_type = (src.dtype() == dst.dtype());
    bool same_size = (src.sizes() == dst.sizes());
    bool dst_is_contiguous = dst.is_contiguous();
    if (same_type && dst_is_contiguous && src.is_contiguous() && same_size) {
        copy_d2h_baseformat_dtype_contigous_opapi(dst, src, non_blocking);
        return;
    }
    at::Tensor dst_contig;
    at::Tensor src_contig;
    if (!same_type && non_blocking && !should_fallback_to_cpu_cast(dst, src)) {
        // cast on device before the D2H leg.
        dst_contig = dst_is_contiguous ? dst : at::empty_like(dst, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
        at::Tensor src_cast_input = NpuUtils::check_match(&src) ? src : NpuUtils::format_contiguous(src);
        src_contig = custom_ops::_npu_dtype_cast(src_cast_input, dst.scalar_type()).expand_as(dst).contiguous();
    } else {
        dst_contig = (dst_is_contiguous && same_type) ? dst : at::empty_like(dst, src.dtype(), LEGACY_CONTIGUOUS_MEMORY_FORMAT);
        src_contig = src.expand_as(dst).contiguous();
    }
    // perform a same-dtype copy on contiguous tensors
    TORCH_INTERNAL_ASSERT(dst_contig.sizes().equals(src_contig.sizes()), OPS_ERROR(ErrCode::VALUE));
    TORCH_INTERNAL_ASSERT(dst_contig.scalar_type() == src_contig.scalar_type(), OPS_ERROR(ErrCode::VALUE));
    copy_d2h_baseformat_dtype_contigous_opapi(dst_contig, src_contig, non_blocking);
    // if necessary, copy back into dst
    if (!dst_contig.is_same(dst)) {
        TORCH_INTERNAL_ASSERT(dst_contig.device() == dst.device(), OPS_ERROR(ErrCode::VALUE));
        dst.copy_(dst_contig, non_blocking); // h2h, use cpu copy
    }
}

at::Tensor& NPUNativeOpApiFunctions::copy_(at::Tensor& self, const at::Tensor& src, bool non_blocking)
{
    DO_COMPATIBILITY(aclnnInplaceCopy, NPUNativeFunctions::copy_(self, src, non_blocking));
    if (self.numel() == 0) {
        return self;
    }
    if (src._is_zerotensor()) {
        return self.zero_();
    }

    auto maybe_outnames = at::namedinference::compute_broadcast_outnames(self, src);

    // aclnnInplaceCopy corrupts internal-format storage: on A2/A3 fall back to
    // the native copy_; on Ascend950 allow compatible NZ d2d memcpy and d2h
    // (cast to base first).
    const bool self_is_base = FormatHelper::IsOpInputBaseFormat(self);
    const bool src_is_base = FormatHelper::IsOpInputBaseFormat(src);
    bool use_nz_memcpy = false;
    if (!self_is_base || !src_is_base) {
        if (!c10_npu::IsAclnnOnly()) {
            return NPUNativeFunctions::copy_(self, src, non_blocking);
        }
        // Require each tensor to match its storage metadata before copying
        // the entire padded storage. Detached slices may not be views.
        use_nz_memcpy = !self_is_base && !src_is_base && self.device() == src.device() &&
            !self.is_view() && !src.is_view() && self.is_contiguous() && src.is_contiguous() &&
            self.scalar_type() == src.scalar_type() &&
            StorageDescHelper::MetaDataAreMatch(&self) &&
            StorageDescHelper::MetaDataAreMatch(&src) && can_use_memcpy(self, src);
        TORCH_CHECK(!torch_npu::utils::is_npu(self) || use_nz_memcpy,
            "The copy_ operator with internal format tensors is not supported on Ascend950, "
            "except for device-to-host copies and same-device copies between contiguous, non-view NZ tensors "
            "with the same dtype, matching shapes/storage descriptions, zero storage offsets, "
            "and tensor metadata matching their storage base metadata",
            OPS_ERROR(ErrCode::NOT_SUPPORT));
    }

    if (torch_npu::utils::is_npu(self)) {
        if (torch_npu::utils::is_npu(src)) {
            if (use_nz_memcpy) {
                copy_d2d_by_memcpy(self, src);
            } else {
                copy_d2d_baseformat_opapi(self, src, non_blocking);
            }
        } else {
            copy_h2d_baseformat_opapi(self, src, non_blocking);
        }
        if (src.is_complex() && src.is_conj()) {
            auto real_tensor = at::real(self);
            auto imag_tensor = at::imag(self).neg();
            EXEC_NPU_CMD(aclnnComplex, real_tensor, imag_tensor, self);
        }
        if (self.is_neg() != src.is_neg()) {
            self.neg_();
        }
    } else {
        if (torch_npu::utils::is_npu(src)) {
            // Ascend950: aclnnInplaceCopy rejects internal format. Cast NZ->ND first.
            at::Tensor src_base = FormatHelper::IsBaseFormatType(src)
                ? src : FormatCastHelper::ApplyBaseFormatTensorBy(src);
            copy_d2h_baseformat_opapi(self, src_base, non_blocking);
            if (src.is_complex() && src.is_conj()) {
                self.conj_physical_();
            }
        }
    }
    at::namedinference::propagate_names_if_nonempty(self, maybe_outnames);
    return self;
}

} // namespace native
} // namespace at_npu
