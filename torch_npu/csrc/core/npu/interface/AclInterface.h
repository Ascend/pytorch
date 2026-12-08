#pragma once

#include <c10/core/Device.h>

#include <acl/acl_rt.h>
#include <acl/acl_base.h>
#include <acl/acl_mdl.h>
#include <acl/acl_prof.h>
#include "torch_npu/csrc/core/npu/interface/HcclInterface.h"
#include <acl/acl.h>
#include "torch_npu/csrc/core/npu/NPUMacros.h"

using aclrtHostFunc = void (*)(void* args);
struct aclrtMemUsageInfo;
struct aclOpExecutor;
struct aclrtUuid;
struct aclrtIpcEventHandle;
struct aclrtErrorInfo;

typedef void* aclmdlRICondHandle;
struct tagAclmdlRICondTaskParams;
typedef struct tagAclmdlRICondTaskParams aclmdlRICondTaskParams;

// Fallback definitions for CANN versions whose headers do not provide the
// external-event runtime flags and constants yet (values verified against
// CANN 9.2.0 acl_rt.h). Remove-safe: no-op when the header already defines them.
#ifndef ACL_EVENT_DEVICE_USE_ONLY
#define ACL_EVENT_DEVICE_USE_ONLY 0x00000010U
#endif
#ifndef ACL_EVENT_RECORD_DEFAULT
#define ACL_EVENT_RECORD_DEFAULT 0x0U
#endif
#ifndef ACL_EVENT_RECORD_EXTERNAL
#define ACL_EVENT_RECORD_EXTERNAL 0x01U
#endif
#ifndef ACL_EVENT_WAIT_DEFAULT
#define ACL_EVENT_WAIT_DEFAULT 0x0U
#endif
#ifndef ACL_EVENT_WAIT_EXTERNAL
#define ACL_EVENT_WAIT_EXTERNAL 0x01U
#endif

namespace c10_npu {
namespace acl {
enum aclrtEventWaitStatus {
  ACL_EVENT_WAIT_STATUS_COMPLETE = 0,
  ACL_EVENT_WAIT_STATUS_NOT_READY = 1,
  ACL_EVENT_WAIT_STATUS_RESERVED = 0xffff,
};
using aclrtEventWaitStatus = enum aclrtEventWaitStatus;

enum aclrtEventRecordedStatus {
  ACL_EVENT_RECORDED_STATUS_NOT_READY = 0,
  ACL_EVENT_RECORDED_STATUS_COMPLETE = 1,
};
using aclrtEventRecordedStatus = enum aclrtEventRecordedStatus;

enum aclrtStreamStatus {
  ACL_STREAM_STATUS_COMPLETE = 0,
  ACL_STREAM_STATUS_NOT_READY = 1,
  ACL_STREAM_STATUS_RESERVED = 0xFFFF,
};
using aclrtStreamStatus = enum aclrtStreamStatus;

enum aclrtDevResLimitType {
  ACL_RT_DEV_RES_CUBE_CORE = 0,
  ACL_RT_DEV_RES_VECTOR_CORE = 1,
};
using aclrtDevResLimitType = enum aclrtDevResLimitType;

enum aclrtErrorType {
  ACL_RT_NO_ERROR = 0,
  ACL_RT_ERROR_MEMORY = 1,
  ACL_RT_ERROR_L2 = 2,
  ACL_RT_ERROR_AICORE = 3,
  ACL_RT_ERROR_LINK = 4,
  ACL_RT_ERROR_OTHERS = 0xFFFF,
};
using aclrtErrorType = enum aclrtErrorType;

enum aclrtAicoreErrorType {
  ACL_RT_AICORE_ERROR_UNKOWN,
  ACL_RT_AICORE_ERROR_SW,
  ACL_RT_AICORE_ERROR_HW_LOCAL,
};
using aclrtAicoreErrorType = enum aclrtAicoreErrorType;

/**
  aclprofStepInfo is provide by acl, it used to be store dispatch op info.
 */
using aclprofStepInfoPtr = aclprofStepInfo*;
/**
 NpdStatus is provide by acl, it used to store the return value.
 */
using NpdStatus = int;

/**
  This Api is used to init npd, it need to be called once at process.
 */
aclprofStepInfoPtr init_stepinfo();
/**
  This Api is used to destroy npd, it need to be called once at process.
 */
NpdStatus destroy_stepinfo(aclprofStepInfoPtr stepInfo);
/**
  This Api is used to start dispatch op, this operation should be called after
  init.
 */
NpdStatus start_deliver_op(aclprofStepInfoPtr stepInfo, aclprofStepTag stepTag, aclrtStream stream);
/**
  This Api is used to stop dispatch op, this operation should be called after
  start dispatch op.
 */
NpdStatus stop_deliver_op(aclprofStepInfoPtr stepInfo, aclprofStepTag stepTag, aclrtStream stream);

/**
  This API is used to get error msg
  */
const char* AclGetErrMsg();

/**
 * This API is used to create fast streams through the param flag
 */
aclError AclrtCreateStreamWithConfig(aclrtStream* stream, uint32_t priority, uint32_t flag);

/**
 * This API is used to set stream mode
 */
aclError AclrtSetStreamFailureMode(aclrtStream stream, uint64_t mode);

/**
 * This API is used to set op wait timeout
 */
aclError AclrtSetOpWaitTimeout(uint32_t timeout);

/**
 * This API is used to check whether aclrtCreateEventExWithFlag exist
 * Compatible CANN, delete in future
 */
C10_NPU_API bool IsExistCreateEventExWithFlag();

/**
 * This API is used to check whether aclrtValueWait and aclrtValueWrite exist
 */
bool IsExistValueWaitAndWrite();

/**
 * @ingroup AscendCL
 * @brief create event instance
 *
 * @param event [OUT]   created event
 * @param flag [IN]     event flag
 * @retval ACL_ERROR_NONE The function is successfully executed.
 * @retval OtherValues Failure
 */
aclError AclrtCreateEventWithFlag(aclrtEvent* event, uint32_t flag);

/**
 * This API is used to create an event via aclrtCreateEventExWithFlag.
 * Note: ACL_EVENT_EXTERNAL and ACL_EVENT_DEVICE_USE_ONLY are not supported
 * by aclrtCreateEventExWithFlag, use AclrtCreateEventWithFlag for these flags.
 * Falls back to aclrtCreateEventWithFlag when the Ex API is unavailable (old CANN).
 */
aclError AclrtCreateEventExWithFlag(aclrtEvent* event, uint32_t flag);

/**
 * This API is used to record an event with flag.
 * flag: ACL_EVENT_RECORD_DEFAULT for normal record,
 *       ACL_EVENT_RECORD_EXTERNAL for graph external record.
 */
aclError AclrtRecordEventWithFlag(aclrtEvent event, aclrtStream stream, uint32_t flag);

/**
 * This API is used to make the stream wait for an event with flag.
 * flag: ACL_EVENT_WAIT_DEFAULT for normal wait,
 *       ACL_EVENT_WAIT_EXTERNAL for graph external wait (timeout only supports 0).
 */
aclError AclrtStreamWaitEventWithFlag(aclrtStream stream, aclrtEvent event, uint32_t timeout, uint32_t flag);

/**
  This API is used to query wait status of event task
  */
aclError AclQueryEventWaitStatus(aclrtEvent event, aclrtEventWaitStatus* waitStatus);

/**
  This API is used to check whether aclrtQueryEventStatus exist
  */
bool IsExistQueryEventRecordedStatus();

/**
  This API is used to query recorded status of event task
  */
aclError AclQueryEventRecordedStatus(aclrtEvent event, aclrtEventRecordedStatus* status);

aclError AclIpcGetEventHandle(aclrtEvent event, aclrtIpcEventHandle* handle);

aclError AclIpcOpenEventHandle(aclrtIpcEventHandle handle, aclrtEvent* event);

C10_NPU_API bool IsSupportIpcEvent(bool ignore_error = true);

aclError AclProfilingInit(const char* profilerResultPath, size_t length);
aclError AclProfilingStart(const aclprofConfig* profilerConfig);
aclError AclProfilingStop(const aclprofConfig* profilerConfig);
aclError AclProfilingFinalize();
aclprofConfig* AclProfilingCreateConfig(
    uint32_t* deviceIdList,
    uint32_t deviceNums,
    aclprofAicoreMetrics aicoreMetrics,
    aclprofAicoreEvents* aicoreEvents,
    uint64_t dataTypeConfig);
aclError AclProfilingDestroyConfig(const aclprofConfig* profilerConfig);
C10_NPU_API const char* AclrtGetSocName();
const char* AclGetSocName();
aclError AclrtSetDeviceSatMode(aclrtFloatOverflowMode mode);

aclError AclrtSetStreamOverflowSwitch(aclrtStream stream, uint32_t flag);

aclError AclrtGetStreamOverflowSwitch(aclrtStream stream, uint32_t* flag);

aclError AclrtSetOpExecuteTimeOut(uint32_t timeout);

C10_NPU_API aclError AclrtSetOpExecuteTimeOutV2(uint64_t timeout);

aclError AclrtSynchronizeStreamWithTimeout(aclrtStream stream);

aclError AclrtDestroyStreamForce(aclrtStream stream);

C10_NPU_API aclError AclrtGetDeviceUtilizationRate(int32_t deviceId, aclrtUtilizationInfo* utilizationInfo);

C10_NPU_API aclError AclrtMallocAlign32(void** devPtr, size_t size, aclrtMemMallocPolicy policy);

aclError AclrtStreamQuery(aclrtStream stream, aclrtStreamStatus* status);

C10_NPU_API bool can_device_access_peer(c10::DeviceIndex device_id, c10::DeviceIndex peer_device_id);

aclError AclrtReserveMemAddress(
    void** virPtr,
    size_t size,
    size_t alignment,
    void* expectPtr,
    uint64_t flags,
    HcclComm hcclComm = nullptr);

aclError AclrtReleaseMemAddress(void* virPtr, HcclComm hcclComm = nullptr);

aclError AclrtMallocPhysical(aclrtDrvMemHandle* handle, size_t size, const aclrtPhysicalMemProp* prop, uint64_t flags);

aclError AclrtFreePhysical(aclrtDrvMemHandle handle);

aclError AclrtMapMem(
    void* virPtr,
    size_t size,
    size_t offset,
    aclrtDrvMemHandle handle,
    uint64_t flags,
    HcclComm hcclComm = nullptr);

aclError AclrtUnmapMem(void* virPtr, HcclComm hcclComm = nullptr);

bool IsExistGetCannAttribute();

aclError AclGetCannAttributeList(const aclCannAttr** cannAttrList, size_t* num);

aclError AclGetCannAttribute(aclCannAttr cannAttr, int32_t* value);

aclError AclGetDeviceCapability(uint32_t deviceId, aclDeviceInfo deviceInfo, int64_t* value);

aclError AclrtGetMemUceInfo(int32_t deviceId, aclrtMemUceInfo* memUceInfoArray, size_t arraySize, size_t* retSize);

aclError AclrtGetMemUsageInfo(uint32_t deviceId, aclrtMemUsageInfo* memUsageInfo, size_t inputNum, size_t* outputNum);

C10_NPU_API aclError AclrtDeviceTaskAbort(int32_t deviceId);

C10_NPU_API aclError AclrtMemUceRepair(int32_t deviceId, aclrtMemUceInfo* memUceInfoArray, size_t arraySize);

aclError AclrtCmoAsync(void* src, size_t size, aclrtCmoType cmoType, aclrtStream stream);

aclError AclrtGetLastError(aclrtLastErrLevel flag);

C10_NPU_API aclError AclrtPeekAtLastError(aclrtLastErrLevel flag);

aclError AclsysGetCANNVersion(aclCANNPackageName name, aclCANNPackageVersion* version);

aclError AclsysGetVersionStr(char* pkgName, char* versionStr);

C10_NPU_API aclError AclStressDetect(int32_t deviceId, void* workspace, size_t workspaceSize);

aclError AclrtSynchronizeDeviceWithTimeout(void);

aclError AclrtEventGetTimestamp(aclrtEvent event, uint64_t* timestamp);

aclError AclmdlRICaptureBegin(aclrtStream stream, aclmdlRICaptureMode mode);

aclError AclmdlRICaptureGetInfo(aclrtStream stream, aclmdlRICaptureStatus* status, aclmdlRI* modelRI);

bool TryAclmdlRIGetId(aclmdlRI modelRI, uint32_t* modelRIId);

aclError AclmdlRICaptureEnd(aclrtStream stream, aclmdlRI* modelRI);

aclError AclmdlRICondHandleCreate(
    aclmdlRI modelRI,
    unsigned int defaultLaunchValue,
    uint32_t flag,
    aclmdlRICondHandle* handle);

aclError AclmdlRICondHandleGetCondPtr(aclmdlRICondHandle handle, uint64_t** ptr);

aclError AclmdlRIAddCondTask(aclmdlRICondTaskParams params, aclrtStream stream, uint32_t flags);

aclError AclmdlRICaptureToModelRIBegin(aclrtStream stream, aclmdlRI modelRI, aclmdlRICaptureMode mode);

aclError AclmdlRIDebugPrint(aclmdlRI modelRI);

aclError AclmdlRIExecuteAsync(aclmdlRI modelRI, aclrtStream stream);

aclError AclmdlRIDestroy(aclmdlRI modelRI);

bool IsCaptureSupported();

aclError AclmdlRICaptureTaskGrpBegin(aclrtStream stream);

aclError AclmdlRICaptureTaskGrpEnd(aclrtStream stream, aclrtTaskGrp* handle);

aclError AclmdlRICaptureTaskUpdateBegin(aclrtStream stream, aclrtTaskGrp handle);

aclError AclmdlRICaptureTaskUpdateEnd(aclrtStream stream);

aclError AclmdlRIDebugJsonPrint(aclmdlRI modelRI, const char* path, uint32_t flags);

aclError AclmdlRICaptureThreadExchangeMode(aclmdlRICaptureMode* mode);

/**
 * @ingroup AscendCL
 * @brief register host memory
 * @param ptr [IN]      memory pointer
 * @param size [IN]     memory size
 * @param type [IN]     memory register size
 * @param devPtr [OUT]  pointer to allocated memory on device
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
aclError AclrtHostRegister(void* ptr, uint64_t size, aclrtHostRegisterType type, void** devPtr);

/**
 * @ingroup AscendCL
 * @brief register an existing host memory range
 *
 * @param ptr [IN]     host pointer to memory to page-lock
 * @param size [IN]    size in bytes of the address range to page-lock in bytes
 * @param flag [IN]    flag for allocation request
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
C10_NPU_API aclError AclrtHostRegisterV2(void* ptr, uint64_t size, uint32_t flag);

/**
 * @ingroup AscendCL
 * @brief unregister host memory
 * @param ptr [IN]     memory pointer
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
C10_NPU_API aclError AclrtHostUnregister(void* ptr);

aclError AclrtMallocHostWithCfg(void** ptr, uint64_t size, aclrtMallocConfig* cfg);

bool AclrtMallocHostWithCfgExist();

aclError AclrtIpcMemGetExportKey(void* devPtr, size_t size, char* key, size_t len, uint64_t flag);

aclError AclrtIpcMemSetImportPid(const char* key, int32_t* pid, size_t num);

aclError AclrtIpcMemImportByKey(void** devPtr, const char* key, uint64_t flag);

aclError AclrtIpcMemClose(const char* key);

aclError AclrtMemExportToShareableHandle(
    aclrtDrvMemHandle handle,
    aclrtMemHandleType handleType,
    uint64_t flags,
    uint64_t* shareableHandle);

aclError AclrtMemSetPidToShareableHandle(uint64_t shareableHandle, int32_t* pid, size_t pidNum);

aclError AclrtMemImportFromShareableHandle(uint64_t shareableHandle, int32_t deviceId, aclrtDrvMemHandle* handle);

aclError AclrtDeviceGetBareTgid(int32_t* pid);

aclError AclrtGetDeviceResLimit(int32_t deviceId, aclrtDevResLimitType type, uint32_t* value);

aclError AclrtSetDeviceResLimit(int32_t deviceId, aclrtDevResLimitType type, uint32_t value);

aclError AclrtResetDeviceResLimit(int32_t deviceId);

C10_NPU_API aclError AclrtStreamGetId(aclrtStream stream, int32_t* stream_id);

aclError AclrtMemcpyBatchAsync(
    void** dsts,
    size_t* destMax,
    void** srcs,
    size_t* sizes,
    size_t numBatches,
    aclrtMemcpyBatchAttr* attrs,
    size_t* attrsIndexes,
    size_t numAttrs,
    size_t* failIndex,
    aclrtStream stream);

aclError AclrtMemcpyBatch(
    void** dsts,
    size_t* destMax,
    void** srcs,
    size_t* sizes,
    size_t numBatches,
    aclrtMemcpyBatchAttr* attrs,
    size_t* attrsIndexes,
    size_t numAttrs,
    size_t* failIdx);

bool IsExistMemcpyBatch();

C10_NPU_API bool IsExistRtGetStreamId();

bool IsExistMemcpyBatchAsync();

aclError AclrtLaunchCallback(aclrtCallback fn, void* userData, aclrtCallbackBlockType blockType, aclrtStream stream);

aclError AclrtLaunchHostFunc(aclrtStream stream, aclrtHostFunc func, void* args);

aclError AclrtSubscribeReport(uint64_t theadId, aclrtStream stream);

aclError AclrtUnSubscribeReport(uint64_t theadId, aclrtStream stream);

bool AclrtMemcpyAsyncWithConditionExist();

aclError AclrtMemcpyAsyncWithCondition(
    void* dst,
    size_t destMax,
    const void* src,
    size_t count,
    aclrtMemcpyKind kind,
    aclrtStream stream);

aclError AclrtSetStreamResLimit(aclrtStream stream, aclrtDevResLimitType type, uint32_t value);

aclError AclrtResetStreamResLimit(aclrtStream stream);

aclError AclrtGetStreamResLimit(aclrtStream stream, aclrtDevResLimitType type, uint32_t* value);

aclError AclrtUseStreamResInCurrentThread(aclrtStream stream);

aclError AclrtUnuseStreamResInCurrentThread(aclrtStream stream);

aclError AclrtGetResInCurrentThread(aclrtDevResLimitType type, uint32_t* value);

aclError AclrtPointerGetAttributes(const void* ptr, aclrtPtrAttributes* attributes);

bool AclrtPointerGetAttributesExist();

aclError AclrtSetStreamAttribute(aclrtStream stream, aclrtStreamAttr stmAttrType, aclrtStreamAttrValue* value);

C10_NPU_API bool IsExistDeviceGetUuid();

C10_NPU_API aclError AclrtDeviceGetUuid(int32_t deviceId, aclrtUuid* uuid);

aclError AclrtGetPrimaryCtxState(int32_t deviceId, uint32_t* flags, int32_t* activate);

aclError AclrtValueWait(void* event, aclrtStream stream);

aclError AclrtValueWrite(void* event, uint64_t value, aclrtStream stream);

bool IsExistAclrtGetErrorVerbose();

aclError AclrtGetErrorVerbose(int32_t deviceId, aclrtErrorInfo* errorInfo);

C10_NPU_API bool IsExistAclrtRepairError();

C10_NPU_API aclError AclrtRepairError(int32_t deviceId, const aclrtErrorInfo* errorInfo);

C10_NPU_API bool IsExistAclrtGetDeviceInfo();

C10_NPU_API aclError AclrtGetDeviceInfo(uint32_t deviceId, aclrtDevAttr attr, int64_t* value);

aclError AclrtGetLogicDevIdByUserDevId(const int32_t userDevid, int32_t* const logicDevId);

aclError AclrtMemSet(void* devPtr, size_t maxCount, int32_t value, size_t count);

aclError AclrtMemSetAsync(void* devPtr, size_t maxCount, int32_t value, size_t count, aclrtStream stream);

bool IsExistAclrtLaunchKernelWithArgsArray();

aclError AclrtLaunchKernelWithArgsArray(
    aclrtFuncHandle funcHandle,
    uint32_t numBlocks,
    aclrtStream stream,
    aclrtLaunchKernelCfg* cfg,
    void** args);

C10_NPU_API bool IsExistAclrtLaunchKernelWithHostArgs();

C10_NPU_API aclError AclrtBinaryLoadFromData(
    const void* data,
    size_t length,
    const aclrtBinaryLoadOptions* options,
    aclrtBinHandle* binHandle);

C10_NPU_API aclError
AclrtBinaryGetFunction(aclrtBinHandle binHandle, const char* kernelName, aclrtFuncHandle* funcHandle);

C10_NPU_API aclError AclrtBinaryUnLoad(aclrtBinHandle binHandle);

C10_NPU_API aclError AclrtGetHardwareSyncAddr(void** addr);

C10_NPU_API aclError AclrtLaunchKernelWithHostArgs(
    aclrtFuncHandle funcHandle,
    uint32_t numBlocks,
    aclrtStream stream,
    aclrtLaunchKernelCfg* cfg,
    void* hostArgs,
    size_t argsSize,
    aclrtPlaceHolderInfo* placeHolderArray,
    size_t placeHolderNum);

} // namespace acl
} // namespace c10_npu
