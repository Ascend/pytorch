#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <mutex>

#include <c10/core/Device.h>
#include "torch_npu/csrc/logging/LogContext.h"
#include <acl/acl_op.h>

#ifndef BUILD_LIBTORCH
#include "torch_npu/csrc/core/npu/QueueExecutionContext.h"
#endif

namespace c10_npu {

inline std::shared_ptr<npu_logging::Logger>& GetQueueLogger() {
  static std::shared_ptr<npu_logging::Logger> logger = npu_logging::logging().getLogger("torch_npu.dispatch");
  return logger;
}

#define TORCH_NPU_QUEUE_LOGD(format, ...)                             \
  do {                                                                \
    TORCH_NPU_LOGD(c10_npu::GetQueueLogger(), format, ##__VA_ARGS__); \
    ASCEND_LOGD(format, ##__VA_ARGS__);                               \
  } while (0);

#define TORCH_NPU_QUEUE_LOGI(format, ...)                             \
  do {                                                                \
    TORCH_NPU_LOGI(c10_npu::GetQueueLogger(), format, ##__VA_ARGS__); \
    ASCEND_LOGI(format, ##__VA_ARGS__);                               \
  } while (0);

struct sring_idx {
  std::atomic<bool> working{false};
  // Publish the slot's contents (or its completed consumption) with release.
  std::atomic<unsigned int> idx{0};
};

enum RepoStatus {
  INIT = 0,
  RUN = 1,
  NEED_EXIT = 2,
  CAN_EXIT = 3,
  ERROR_EXIT = 4,
  UCE_EXIT = 5,
  STOP_EXIT = 6,
  HBM_ECC_EXIT = 7,
  SUSPECT_MEM_EXIT = 8,
  HCCS_LINK_EXIT = 9,
  HCCL_OP_RETRY_EXIT = 10,
  SUSPECT_REMOTE_EXIT = 11,
};

// c10::SmallVector max size
const int N = 32;
// Keep in sync with the ring buffer used by Repository.
constexpr size_t kQueueCapacity = 4096;
// When task queue is empty, poll the read queue for at most 1ms till more tasks
// sent in. In terms of time granularity, executing query
// function--IsEmptyQueue() for 200000 times is equal to 1ms.
const int READ_QUEUE_POLL_MAX_LOOP = 200000;

class ReleaseQueue {
 public:
  ReleaseQueue() = default;
  ~ReleaseQueue();
  void PushToReleaseQueue(void* cur_paras);
  void PopFromReleaseQueue();
  void InitReleaseQueue(c10::DeviceIndex device_id);
  bool StartReleaseThreadIfNeeded();
  bool IsReleaseThreadRunning() const;
  RepoStatus GetStatus() const;
  c10::DeviceIndex GetDeviceID() const;

 private:
  enum class WorkerStatus {
    NOT_STARTED = 0,
    RUNNING = 1,
    DISABLED = 2,
    STOPPING = 3,
    STOPPED = 4,
  };

  inline bool IsEmptyQueue() {
    return read_idx.idx.load(std::memory_order_acquire) == write_idx.idx.load(std::memory_order_acquire);
  };
  bool IsFullQueue() const;
  bool WriteToReleaseQueue(void* cur_paras);
  bool ReadFromReleaseQueue();
  void SetStatus(RepoStatus desired);
  void ChangeStatus(RepoStatus expected, RepoStatus desired);

 private:
  void* data = nullptr;
  std::thread releaser;
  c10::DeviceIndex device_idx;

 private:
  sring_idx read_idx;
  sring_idx write_idx;
  std::atomic<RepoStatus> repo_status;
  std::atomic<WorkerStatus> worker_status{WorkerStatus::NOT_STARTED};
  std::mutex release_thread_mutex;
  bool buffer_initialized = false;
};

class NPUQueueBase {
 public:
  virtual ~NPUQueueBase() {}
  virtual RepoStatus GetStatus() const = 0;
  virtual void SetStatus(RepoStatus desired) = 0;
  virtual void ChangeStatus(RepoStatus expected, RepoStatus desired) = 0;
  virtual void Enqueue(void* cur_paras) = 0;
  virtual void Dequeue() = 0;
  virtual NPUStatus MakeSureQueueEmpty(bool check_error = true) = 0;
  virtual void InitRepo(c10::DeviceIndex device_id) = 0;
  virtual bool CheckInit() const = 0;
  virtual std::string GetPara() = 0;
  virtual void ClearQueue() = 0;
  virtual void SetQueueErrMsg(const char* errmsg) = 0;
  virtual std::string GetQueueErrMsg() = 0;
  virtual bool IsEmptyRepo() = 0;
};

class NPUQueueFactoryBase {
 public:
  virtual NPUQueueBase* create() = 0;
  virtual ~NPUQueueFactoryBase() {}
};

class Repository : public NPUQueueBase {
 public:
  Repository() = default;
  ~Repository() override;
  RepoStatus GetStatus() const override;
  void SetStatus(RepoStatus desired) override;
  void ChangeStatus(RepoStatus expected, RepoStatus desired) override;
  void Enqueue(void* cur_paras) override;
  void Dequeue() override;
  NPUStatus MakeSureQueueEmpty(bool check_error = true) override;
  void InitRepo(c10::DeviceIndex device_id) override;
  bool CheckInit() const override;
  std::string GetPara() override;
  void ClearQueue() override;
  void SetQueueErrMsg(const char* errmsg) override;
  std::string GetQueueErrMsg() override;
  bool IsEmptyRepo() override {
    return IsEmptyQueue();
  }

 private:
  void ReleaseResource();
  inline bool IsEmptyQueue() {
    return read_idx.idx.load(std::memory_order_acquire) == write_idx.idx.load(std::memory_order_acquire);
  };
  bool IsFullQueue() const;
  void SetWriteWorking(bool isWorking) {
    write_idx.working.store(isWorking, std::memory_order_relaxed);
  };
  void SetReadWorking(bool isWorking) {
    read_idx.working.store(isWorking, std::memory_order_relaxed);
  };
  bool IsWriteWorking() const {
    return write_idx.working.load(std::memory_order_relaxed);
  };
  bool IsReadWorking() const {
    return read_idx.working.load(std::memory_order_relaxed);
  };
  bool WriteQueue(void* cur_paras);
  bool ReadQueue();
#ifndef BUILD_LIBTORCH
  // Caller holds mu_enqueue; the consumer has released the last occupied slot.
  void ReleaseQueueContextStorageIfIdle();
#endif
  void CheckDeviceError(int ret, std::string& err_msg);
  void ThrowDeviceError(RepoStatus current_status, void* cur_paras);

 private:
  void* data = nullptr;
#ifndef BUILD_LIBTORCH
  // Optional context storage outside QueueParas to preserve the callback ABI.
  // Allocate on the first correlated operation. Reclaim only while inactive
  // and empty, with mu_enqueue held (or after the consumer is joined).
  std::unique_ptr<QueueExecutionContext[]> queue_context_storage_;
  std::atomic<QueueExecutionContext*> queue_context_slots_{nullptr};
#endif
  std::thread consumer;
  int efd_read;
  int efd_write;
  int efd_empty;
  c10::DeviceIndex device_idx;
  std::string error_msg;
  mutable std::mutex error_msg_mutex_;

 private:
  sring_idx read_idx;
  sring_idx write_idx;
  std::atomic<RepoStatus> repo_status;
  std::atomic<bool> need_empty{false};
  bool initialized = false;
  std::mutex mu_empty;
  // In theory, this is not necessary.
  // The logic is ensured by original pytorch, but this is added here just in
  // case.
  std::mutex mu_enqueue;
  ReleaseQueue releaseQueue;
};

using ACL_EXEC_FUNC = std::function<int(void*)>;
using ACL_COPY_FUNC = std::function<void(void*, void*)>;
using ACL_RELEASE_FUNC = std::function<void(void*, ReleaseQueue&)>;
using ACL_NEW_FUNC = std::function<void*(int, int&)>;
using ACL_DELETE_FUNC = std::function<void(void*)>;
using ACL_COPY_RELEASE_PARM_FUNC = std::function<void(void*, void*)>;
using ACL_RELEASE_PARAM_FUNC = std::function<void(void*)>;

namespace register_queue_cb {
class NPUCallBackRegisterBuilder {
 public:
  NPUCallBackRegisterBuilder(
      const ACL_EXEC_FUNC& execF,
      const ACL_COPY_FUNC& copyF,
      const ACL_RELEASE_FUNC& releaseF,
      const ACL_NEW_FUNC& newF,
      const ACL_DELETE_FUNC& deleteF,
      const ACL_COPY_RELEASE_PARM_FUNC& copyReleaseParamF,
      const ACL_RELEASE_PARAM_FUNC& releaseParamF);
  ~NPUCallBackRegisterBuilder() {}
};
} // namespace register_queue_cb

#define REGISTER_QUEUE_FUNC(execF, copyF, releaseF, newF, deleteF, copyReleaseParamF, releaseParamF) \
  static ::c10_npu::register_queue_cb::NPUCallBackRegisterBuilder register_queue_func_builder(       \
      execF, copyF, releaseF, newF, deleteF, copyReleaseParamF, releaseParamF);
} // namespace c10_npu
