#include "torch_npu/csrc/core/npu/NPUEvent.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/NPUEventManager.h"
#include "torch_npu/csrc/core/npu/NPUStreamUtils.h"
#include "torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.h"
#include "torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#ifndef BUILD_LIBTORCH
#include "torch_npu/csrc/sanitizer/NPUTrace.h"
#endif
#include <chrono>
#include <thread>


namespace c10_npu {

NPUEvent::NPUEvent()
{
    flags_ = c10_npu::acl::IsExistCreateEventExWithFlag() ? ACL_EVENT_SYNC : ACL_EVENT_DEFAULT;
}

NPUEvent::NPUEvent(unsigned int flags)
{
    flags_ = flags;
    if (flags_ == ACL_EVENT_EXTERNAL && c10_npu::acl::IsExistValueWaitAndWrite()) {
        createEvent(getCurrentNPUStream().device_index());
    }
}

NPUEvent::NPUEvent(
    c10::DeviceIndex device_index, const aclrtIpcEventHandle* handle) : device_index_(device_index)
{
    NPUGuard guard(device_index_);
    LazySetDevice(device_index_);
    NPU_CHECK_ERROR(acl::AclIpcOpenEventHandle(*handle, &event_));
    c10_npu::NPUEventManager::GetInstance().AddIpcEvent(event_);
    flags_ = ACL_EVENT_IPC;
    is_created_ = true;

#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger *trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventOpenHandle(reinterpret_cast<uintptr_t>(handle),
            reinterpret_cast<uintptr_t>(event_));
    }
#endif
}

NPUEvent::~NPUEvent()
{
    try {
        if (flags_ == ACL_EVENT_EXTERNAL && c10_npu::acl::IsExistValueWaitAndWrite()) {
            return;
        }
        if (is_created_ && (c10_npu::NpuSysCtrl::GetInstance().GetInitFlag())) {
            NPU_CHECK_ERROR(c10_npu::queue::LaunchLazyDestroyEventTask(event_, device_index_));
            if (!c10_npu::acl::IsExistCreateEventExWithFlag() ||
                c10_npu::option::OptionsManager::GetPerStreamQueue() ||
                flags_ == ACL_EVENT_IPC) {
                c10_npu::NPUEventManager::GetInstance().QueryAndDestroyEvent();
            }
        }
    }
    catch (...) {
        // stay consistent with pytorch, no throw
    }
}

NPUEvent::NPUEvent(NPUEvent&& other)
{
    moveHelper(std::move(other));
}

NPUEvent& NPUEvent::operator=(NPUEvent&& other)
{
    moveHelper(std::move(other));
    return *this;
}

bool NPUEvent::query() const
{
    if (!is_created_) {
        return true;
    }
    if (c10_npu::option::OptionsManager::GetTaskQueueEnable() &&
        !c10_npu::NPUEventManager::GetInstance().IsEventRecorded(event_)) {
        return false;
    }
    acl::aclrtEventRecordedStatus currStatus =
        acl::ACL_EVENT_RECORDED_STATUS_NOT_READY;
    NPU_CHECK_ERROR(acl::AclQueryEventRecordedStatus(event_, &currStatus));

    if (currStatus == acl::ACL_EVENT_RECORDED_STATUS_COMPLETE) {
        return true;
    }
    return false;
}

void NPUEvent::record()
{
    record(getCurrentNPUStream());
}

void NPUEvent::recordOnce(const NPUStream& stream)
{
    if (!was_recorded_) {
        record(stream);
    }
}

void NPUEvent::record(const NPUStream& stream)
{
    c10_npu::detail::checkNotExternalStream(stream, "NPUEvent::record");
    if (!is_created_) {
        createEvent(stream.device_index());
    }

    TORCH_CHECK(device_index_ == stream.device_index(), "Event device ", device_index_,
        " does not match recording stream's device ", stream.device_index(), ".",
        PTA_ERROR(ErrCode::PARAM));
    NPUGuard guard(device_index_);
    c10_npu::queue::LaunchRecordEventTask(event_, stream, flags_);
    if (flags_ == ACL_EVENT_EXTERNAL && c10_npu::acl::IsExistValueWaitAndWrite()) {
        ASCEND_LOGI("External Event: The record is ready to be executed via value write");
        is_waited_ = false;
    }
    was_recorded_ = true;
}

void NPUEvent::block(const NPUStream& stream)
{
    c10_npu::detail::checkNotExternalStream(stream, "NPUEvent::block");
    if (is_created_) {
        // If using multiple task queues or using IPC events across devices in a single process,
        // it is necessary to ensure that the enqueued record is dequeued before wait.
        while ((c10_npu::option::OptionsManager::GetPerStreamQueue() || flags_ == ACL_EVENT_IPC) &&
            !c10_npu::NPUEventManager::GetInstance().IsEventRecorded(event_)) {
            std::this_thread::sleep_for(std::chrono::microseconds(10)); // 10 us
        }
        NPUGuard guard(stream.device_index());
        c10_npu::queue::LaunchWaitEventTask(event_, stream, flags_);
        if (c10_npu::NPUCachingAllocator::hasCapturesUnderway(stream.device_index())) {
            c10_npu::emptyAllNPUStream();
        }
        if (flags_ == ACL_EVENT_EXTERNAL && c10_npu::acl::IsExistValueWaitAndWrite()) {
            ASCEND_LOGI("External Event: The block is ready to be executed via value wait");
            TORCH_CHECK(!is_waited_,
                "External event: A single record operation cannot be associated with multiple wait operations.",
                PTA_ERROR(ErrCode::INTERNAL));
            is_waited_ = true;
        }
    }
}

float NPUEvent::elapsed_time(const NPUEvent& other) const
{
    TORCH_CHECK(is_created_ && other.isCreated(),
        "Both events must be recorded before calculating elapsed time.",
        PTA_ERROR(ErrCode::INTERNAL));
    float time_ms = 0;
    NPUStatus ret = c10_npu::emptyAllNPUStream();
    if (ret != NPU_STATUS_SUCCESS) {
        ASCEND_LOGE("Failed to empty NPU task queue, ret: %s", ret.c_str());
    }
    NPU_CHECK_ERROR(aclrtSynchronizeEvent(event_));
    ASCEND_LOGI("Event: aclrtSynchronizeEvent is successfully executed, event=%p", event_);
    NPU_CHECK_ERROR(aclrtSynchronizeEvent(other.event_));
    ASCEND_LOGI("Event: aclrtSynchronizeEvent is successfully executed, other.event=%p", other.event_);
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger* trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventSynchronization(reinterpret_cast<uintptr_t>(event_));
        trigger->traceNpuEventSynchronization(reinterpret_cast<uintptr_t>(other.event_));
    }
#endif
    // raise error if either event is recorded but not yet completed
    NPU_CHECK_ERROR(aclrtEventElapsedTime(&time_ms, event_, other.event_));
    return time_ms;
}

uint64_t NPUEvent::recorded_time() const
{
    TORCH_CHECK(is_created_, "Event must be recorded before getting recorded timestamp.", PTA_ERROR(ErrCode::INTERNAL));
    NPUStatus ret = c10_npu::emptyAllNPUStream();
    if (ret != NPU_STATUS_SUCCESS) {
        ASCEND_LOGE("Failed to empty NPU task queue, ret: %s", ret.c_str());
    }
    NPU_CHECK_ERROR(aclrtSynchronizeEvent(event_));
    ASCEND_LOGI("Event: aclrtSynchronizeEvent executed successfully, event=%p", event_);
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger* trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventSynchronization(reinterpret_cast<uintptr_t>(event_));
    }
#endif
    // raise error if either event is recorded but not yet completed
    uint64_t time_stamp = 0;
    NPU_CHECK_ERROR(c10_npu::acl::AclrtEventGetTimestamp(event_, &time_stamp));
    return time_stamp;
}

void NPUEvent::synchronize() const
{
    if (is_created_) {
        bool task_queue_enable = c10_npu::option::OptionsManager::GetTaskQueueEnable();
        if (task_queue_enable) {
            NPUEventManager& mgr = c10_npu::NPUEventManager::GetInstance();
            while (!mgr.IsEventRecorded(event_)) {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
        NPU_CHECK_ERROR(aclrtSynchronizeEvent(event_));
        ASCEND_LOGI("Event: aclrtSynchronizeEvent is successfully executed, event=%p", event_);
#ifndef BUILD_LIBTORCH
        const c10_npu::impl::PyCallbackTrigger* trigger = c10_npu::impl::NPUTrace::getTrace();
        if (C10_UNLIKELY(trigger)) {
            trigger->traceNpuEventSynchronization(reinterpret_cast<uintptr_t>(event_));
        }
#endif
    }
}

void NPUEvent::reset(const NPUStream& stream) const
{
    if (!c10_npu::acl::IsExistValueWaitAndWrite() && is_created_) {
        TORCH_CHECK(flags_ == ACL_EVENT_EXTERNAL,
                    "API reset() only support ACL_EVENT_EXTERNAL flag event.", PTA_ERROR(ErrCode::INTERNAL));
        NPUGuard guard(stream.device_index());
        NPU_CHECK_ERROR(aclrtResetEvent(event_, stream.stream()));
    }
}

// Note: AclIpcGetEventHandle must be called on the same device as the event
void NPUEvent::ipc_handle(aclrtIpcEventHandle* handle)
{
    if (!is_created_) {
        // this NPUEvent object was initially constructed from flags but event_
        // is not created yet.
        createEvent(getCurrentNPUStream().device_index());
    }

    // If using Event across processes, make sure that the enqueued record is dequeued before the wait of other processes.
    while (c10_npu::option::OptionsManager::GetTaskQueueEnable() != 0 && !c10_npu::NPUEventManager::GetInstance().IsEventRecorded(event_)) {
        std::this_thread::sleep_for(std::chrono::microseconds(10)); // 10 us
    }

    NPUGuard guard(device_index_);
    NPU_CHECK_ERROR(acl::AclIpcGetEventHandle(event_, handle));
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger *trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventGetHandle(reinterpret_cast<uintptr_t>(event_),
            reinterpret_cast<uintptr_t>(handle));
    }
#endif
}

void NPUEvent::createEvent(c10::DeviceIndex device_index)
{
    device_index_ = device_index;
    NPUGuard guard(device_index_);
    LazySetDevice(device_index_);
    NPU_CHECK_ERROR(c10_npu::acl::AclrtCreateEventWithFlag(&event_, flags_));
    ASCEND_LOGI("Event: aclrtCreateEventWithFlag is successfully executed, event=%p", event_);
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger* trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventCreation(reinterpret_cast<uintptr_t>(event_));
    }
#endif
    if (flags_ == ACL_EVENT_IPC) {
        c10_npu::NPUEventManager::GetInstance().AddIpcEvent(event_);
    }
    is_created_ = true;
}

void NPUEvent::moveHelper(NPUEvent&& other)
{
    std::swap(flags_, other.flags_);
    std::swap(is_created_, other.is_created_);
    std::swap(was_recorded_, other.was_recorded_);
    std::swap(device_index_, other.device_index_);
    std::swap(event_, other.event_);
}

NPUEventPtr EventPool::get(const c10::DeviceIndex device)
{
    // If the device is invalid, return a default event and no pooling
    if (device < 0 || device >= (c10::DeviceIndex)pools_.size()) {
        auto deleter = [](NPUEvent* event) {
            delete event;
        };
        return NPUEventPtr(
            std::make_unique<NPUEvent>(flags_).release(), deleter);
    }

    auto& pool = pools_[device];

    // Create a destructor that returns the event to the appropriate device pool
    auto destructor = [&pool](NPUEvent* event) noexcept {
        if (event != nullptr) {
            std::lock_guard<std::mutex> lock(pool.mutex_);
            pool.event_pool_.emplace_back(event);
        }
    };

    {
        std::lock_guard<std::mutex> lock(pool.mutex_);
        if (!pool.event_pool_.empty()) {
            auto event = std::move(pool.event_pool_.back());
            pool.event_pool_.pop_back();
            return NPUEventPtr(event.release(), destructor);
        }
    }

    return NPUEventPtr(
        std::make_unique<NPUEvent>(flags_).release(),
        destructor);
}

void EventPool::empty_cache()
{
    for (auto& pool : pools_) {
        std::lock_guard<std::mutex> lock(pool.mutex_);
        pool.event_pool_.clear();
    }
}
} // namespace c10_npu
