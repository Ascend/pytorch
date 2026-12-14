#pragma once

#include <cstdlib>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <variant>
#include <future>
#include <atomic>
#include <sys/stat.h>
#include <unistd.h>

#include <c10/util/StringUtil.h>
#include <c10d/ProcessGroup.hpp>
#include <c10d/Store.hpp>
#include <c10d/Utils.hpp>
#include <c10d/logger.hpp>
#include <c10d/Work.hpp>
#include <torch/csrc/distributed/c10d/FlightRecorder.hpp>
#include <torch/csrc/distributed/c10d/logger.hpp>

#include <hccl/hccl.h>
#include "torch_npu/csrc/logging/LogContext.h"
#include "torch_npu/csrc/core/npu/interface/HcclInterface.h"
#include "torch_npu/csrc/distributed/HCCLUtils.hpp"
#include "torch_npu/csrc/core/npu/NPUEvent.h"

namespace c10d {
// Declare before any NPU recorder use to avoid instantiating the community
// constructor, which reads NCCL legacy variables.
template <>
TORCH_API FlightRecorder<c10_npu::NPUEvent>::FlightRecorder();
} // namespace c10d

inline std::shared_ptr<npu_logging::Logger>& GetLoggerHccl() {
  static std::shared_ptr<npu_logging::Logger> loggerHccl = npu_logging::logging().getLogger("torch.distributed");
  return loggerHccl;
}
// macros for log hccl
#define TORCH_NPU_HCCL_LOGD(format, ...)                    \
  do {                                                      \
    TORCH_NPU_LOGD(GetLoggerHccl(), format, ##__VA_ARGS__); \
    ASCEND_LOGD(format, ##__VA_ARGS__);                     \
  } while (0);

#define TORCH_NPU_HCCL_LOGI(format, ...)                    \
  do {                                                      \
    TORCH_NPU_LOGI(GetLoggerHccl(), format, ##__VA_ARGS__); \
    ASCEND_LOGI(format, ##__VA_ARGS__);                     \
  } while (0);

#define TORCH_NPU_HCCL_LOGW(format, ...)                    \
  do {                                                      \
    TORCH_NPU_LOGW(GetLoggerHccl(), format, ##__VA_ARGS__); \
    ASCEND_LOGW(format, ##__VA_ARGS__);                     \
  } while (0);

#define TORCH_NPU_HCCL_LOGE(format, ...)                    \
  do {                                                      \
    TORCH_NPU_LOGE(GetLoggerHccl(), format, ##__VA_ARGS__); \
    ASCEND_LOGE(format, ##__VA_ARGS__);                     \
  } while (0);

namespace c10_npu {
struct MemPool;
} // namespace c10_npu

namespace c10d_npu {
// Environment variable which controls whether or not wait() is blocking or
// non-blocking. Prefer TORCH_HCCL_BLOCKING_WAIT and keep
// HCCL_BLOCKING_WAIT for backward compatibility.
static std::vector<std::string> TORCH_HCCL_BLOCKING_WAIT = {"TORCH_HCCL_BLOCKING_WAIT", "HCCL_BLOCKING_WAIT"};
constexpr const char* HCCL_BACKEND_NAME = "hccl";

constexpr const char* EXCEPTION_DUMP = "exception_dump";
constexpr const char* kStoreErrorSignalKey = "remote_error";

// Environment variable which controls whether or not we perform Async Error
// Handling with HCCL.
constexpr const char* HCCL_ASYNC_ERROR_HANDLING = "HCCL_ASYNC_ERROR_HANDLING";

// Environment Variable to control whether Desync Debug is enabled.
// This variable must be set together with HCCL_ASYNC_ERROR_HANDLING.
constexpr const char* HCCL_DESYNC_DEBUG = "HCCL_DESYNC_DEBUG";

constexpr const int DEFAULT_TIMEOUT = 30 * 60 * 1000;

// Control whether dumping debug info on watchdog
// timeout is enabled (disabled by default). This variable must be set together with
// TORCH_HCCL_ENABLE_MONITORING=1 and a non-zero shared recorder buffer.
static std::vector<std::string> TORCH_HCCL_DUMP_ON_TIMEOUT = {"TORCH_HCCL_DUMP_ON_TIMEOUT"};

// Best-effort snapshot before the watchdog exits on an exception. This is
// independent of the heartbeat monitor and is disabled by default.
static std::vector<std::string> TORCH_HCCL_EXTRA_DUMP_ON_EXEC = {"TORCH_HCCL_EXTRA_DUMP_ON_EXEC"};

// Enable or disable the heartbeat monitor thread (disabled by default).
// When enabled, it aborts the process when the ProcessGroupHCCL
// Watchdog thread gets stuck and no heartbeat is detected after
// TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC. This can happen due to calling CANN/HCCL
// APIs that may hang. It is Useful to prevent jobs being stuck for a prolonged
// time than necessary tying up cluster resources.
static std::vector<std::string> TORCH_HCCL_ENABLE_MONITORING = {"TORCH_HCCL_ENABLE_MONITORING"};

// The maximum number of events we store in the flight recorder's ring buffer.
// (One event could be the start or end of a collective, for example).
static std::vector<std::string> TORCH_HCCL_TRACE_BUFFER_SIZE = {"TORCH_HCCL_TRACE_BUFFER_SIZE"};

// Enable timing events for Flight Recorder. Desync debugging also enables
// timing so its event state and Flight Recorder duration stay consistent.
static std::vector<std::string> TORCH_HCCL_ENABLE_TIMING = {"TORCH_HCCL_ENABLE_TIMING"};

// Control how much extra time we will wait for dumping the debugging info
// before we exit and throws timeout exception.
static std::vector<std::string> TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC = {"TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC"};

// Control the watchdog heartbeat timeout period after which the monitoring
// thread will abort the process.
static std::vector<std::string> TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC = {"TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC"};

// Control the interval inside the watchdog thread to check the coordinated
// signal from other ranks, e.g. to dump the debugging information.
static std::vector<std::string> TORCH_HCCL_COORD_CHECK_MILSEC = {"TORCH_HCCL_COORD_CHECK_MILSEC"};

// Whether to log C++ stack traces on unclean shutdown (default true).
static std::vector<std::string> TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN = {
    "TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN"};

// Whether the HCCL watchdog rethrows errors caught by its run loop (default true).
static std::vector<std::string> TORCH_HCCL_RETHROW_HCCL_ERRORS = {"TORCH_HCCL_RETHROW_HCCL_ERRORS"};

// Whether to rethrow timeout exceptions independently of the general error setting (default false).
static std::vector<std::string> TORCH_HCCL_TEARDOWN_ON_TIMEOUT = {"TORCH_HCCL_TEARDOWN_ON_TIMEOUT"};

// Whether to propagate detected errors to other ranks through the Store.
static std::vector<std::string> TORCH_HCCL_PROPAGATE_ERROR = {"TORCH_HCCL_PROPAGATE_ERROR"};

// Control whether to always use high priority streams
static std::vector<std::string> TORCH_HCCL_HIGH_PRIORITY = {"TORCH_HCCL_HIGH_PRIORITY"};

using ProcessGroupStatus = c10d::ProcessGroupStatus;

using FlightRecorderNPU = c10d::FlightRecorder<c10_npu::NPUEvent>;
using TraceIdentifier = FlightRecorderNPU::TraceIdentifier;

struct DumpPipe {
  DumpPipe(int rank, const std::string& fileStem, int traceBufferSize) {
    if (fileStem.empty() || traceBufferSize <= 0) {
      return;
    }
    TORCH_CHECK(!fileStem.empty(), "TORCH_HCCL_DEBUG_INFO_TEMP_FILE is empty");
    std::string filename = c10::str(fileStem, rank, ".pipe");
    TORCH_CHECK(unlink(filename.c_str()) != -1 || errno == ENOENT, "Error removing existing named pipe ", filename);
    TORCH_CHECK(mkfifo(filename.c_str(), 0666) != -1, "Error creating named pipe ", filename);
    fd_ = open(filename.c_str(), O_RDONLY | O_NONBLOCK);
    LOG(INFO) << "Pipe file " << filename << " has been opened, write to it to trigger HCCL Debug Dump.";
    TORCH_CHECK(fd_ != -1, "Error opening named pipe ", filename);
  }
  bool shouldDump() {
    if (fd_ == -1) {
      return false;
    }
    char buf[128];
    // non-blocking from O_NONBLOCK above.
    // Ignore EINTR because we already will poll this
    // again later.
    ssize_t bytesRead = read(fd_, &buf, 128);
    return bytesRead > 0;
  }
  ~DumpPipe() {
    if (fd_ != -1) {
      close(fd_);
    }
  }

 private:
  int fd_ = -1;
};

// A shelf for stashing tensors between op call and `work.wait()`.
// Used in case of async ops.
class TensorShelf {
 public:
  // Stash tensors so that CachingAllocator cannot recycle them prematurely.
  void stash(std::vector<at::Tensor>& tensors);
  // Stash tensors from another shelf.
  void stash(TensorShelf& other);
  // Stash a single tensor.
  void stash(const at::Tensor& tensor);
  // Unstage the stashed tensors so that CachingAllocator can recycle them.
  // Same as `clear()`.
  void unstash();
  // Whether shelf is empty.
  bool empty();
  // Clear the shelf.
  void clear();

 protected:
  // Get the inner tensor vector. Use with caution as it is not protected by
  // mutex.
  std::vector<at::Tensor>& get();

 private:
  std::vector<at::Tensor> tVector_;
  // Need a mutex to protect `tVector_` because it can be potentially accessed
  // from both main thread and watchdog thread.
  std::mutex mutex_;
};

// NoHandling: do not handle asynchronous HCCL errors
// TearDown: tear down process upon error, see `WorkHCCL::handleException`
// CleanUpOnly: just clean up collectives and abort communicators without
// tearing down process SkipCleanUp: (this is a temporary option and can be
// removed in future) tear down process without cleaning up HCCL communicators.
// This should be used as a last resort in case `hcclCommAbort` itself is
// hanging
enum ErrorHandlingMode { NoHandling = 0, TearDown = 1, CleanUpOnly = 2, SkipCleanUp = 3 };

enum class HcclCommType { DEFAULT = 0, P2P = 1 };

enum class WatchdogStatus { INIT = 0, RUN = 1, STOP = 2 };

#define SHOULD_CLEAN_UP(a) ((a) != NoHandling && (a) != SkipCleanUp)

#define SHOULD_TEAR_DOWN(a) ((a) != NoHandling && (a) != CleanUpOnly)

// ProcessGroupHCCL implements HCCL bindings for c10d.
//
// All functions of the class are expected to be called in the same order
// across all processes in the process group.  This is the only way that we
// can guarantee to match up the same calls among all processes.
//
// All HCCL functions provided by this class are asynchronous functions. More
// specifically, each HCCL call is scheduled on a separate runtime stream that
// is different from the current runtime stream. This is for the purpose of
// achieving potentially concurrency and better performance. As a result,
// it is the callers' responsibility to make sure that the runtime stream their
// code works on needs to wait for the HCCL operation from
// this class.
//
// This can be done by calling:
//
// either WorkHCCL::wait() or WorkHCCL::synchronize(), both achieves the same
// functionality and are synonyms.
//
// Also note that WorkHCCL::finishedGPUExecution() is a helper function only
// provided by ProcessGroupHCCL to check if the HCCL operation of WorkHCCL has
// finished execution on the NPU (not just scheduled).
//
// Example on using the HCCL process group, use ProcessGroupHCCL pg(store, rank, size) to create,
// and use std::shared_ptr<WorkHCCL> work = pg.allreduce(tensors) to start a work.
//
//   // At this point, HCCL kernel has already by queued successfully
//   // Now, let current stream wait for the HCCL to finish, this function is
//   // async operation as well
//
//   work->wait()
//
//   // Now continue on other work in the current stream.

class C10_NPU_API ProcessGroupHCCL : public c10d::Backend {
 public:
  class WorkHCCL : public c10d::Work, public std::enable_shared_from_this<WorkHCCL> {
   public:
    // Constructor takes a list of NPU devices to adapt framework
    // But HCCL support one device only!!!
    explicit WorkHCCL(
        const std::vector<at::Device>& devices,
        int rank,
        c10d::OpType opType,
        uint64_t seq,
        bool desyncDebug);

    WorkHCCL(const WorkHCCL& w);

    WorkHCCL& operator=(const WorkHCCL& w) = default;

    ~WorkHCCL() override;

    // Checks if the HCCL kernel has started to execute.
    bool isStarted(ErrorHandlingMode errorHandling = SkipCleanUp);

    std::shared_ptr<bool> is_dispatched = std::make_shared<bool>(false);
    bool is_reported = false;

    bool is_dumped = false;

    // Checks if request has completed. In this specific case of HCCL, it checks
    // if the HCCL operation has completed on the NPU in its own HCCL stream.
    // Non-blocking operation.
    bool isCompleted() override;
    bool isCompleted(ErrorHandlingMode errorHandling);

    bool isSuccess() const override;

    // Same as calling synchronize() for HCCL work.
    bool wait(std::chrono::milliseconds timeout) override;

    void abort() override;

    // Let current stream wait on the completing of the HCCL work
    // Throws on exceptions. Blocking operation, which will wait for work
    // completion.
    void synchronize() override;

    void blockCurrentStream() override;

    // Helper function to handle exception (throw if needed).
    void handleException(ErrorHandlingMode asyncErrorHandling);

    // Returns and logs the Python traceback captured for this work by the
    // flight recorder. Symbolization is performed asynchronously by the
    // community recorder to avoid blocking the watchdog on the GIL.
    std::string getTraceback() const;
    void printTraceback() const;

    // Helper function that checks if the HCCL have finished
    // execution on the NPUs
    bool finishedNPUExecution();
    std::vector<at::Tensor> result() override;

    // Extend tensors lifecycle to work.synchronize, the tensors is local
    // variable and recordStream.
    void lazyDestroy(std::vector<at::Tensor> tensors);

    // Helper function that sets an exception_ptr on the WorkHCCL object.
    void setException(std::exception_ptr exception_ptr);

    // Helper function that returns True if the WorkHCCL object has timed out
    // and False otherwise.
    // In case of timeout, set exception on the WorkHCCL object.
    bool checkTimeout(c10::optional<std::chrono::milliseconds> timeout = c10::nullopt);

    void checkDispatch();

    bool checkExec();

    // Return the timing start event for Flight Recorder, or nullptr when
    // timing is disabled. The start event may still exist for status-save and
    // monitor progress tracking.
    c10_npu::NPUEvent* getStartEventForTracing() const;

    // The end event is always present because it also tracks work completion
    // and is used to order the current stream after the HCCL stream.
    c10_npu::NPUEvent* getEndEventForTracing() const;

   protected:
    // The cached list of NPU devices to operate on.
    // HCCL support one device per rank only
    std::vector<at::Device> devices_;

    // The HCCL communicators used for this work item.
    std::vector<std::shared_ptr<HCCLComm>> hcclComms_;

    // // The HCCL communicators used for this work item.
    // std::vector<std::shared_ptr<HCCLComm>> hcclComms_;
    // The HCCL communicators used for this work item. on
    // multiple runtime devices. These start npu events are needed by desync
    // debugging if enabled.
    std::shared_ptr<std::vector<c10_npu::NPUEvent>> hcclStartEvents_;

    // The end npu events of HCCL operator tracking this work item on
    // multiple npu devices.
    std::shared_ptr<std::vector<c10_npu::NPUEvent>> hcclEndEvents_;

    // Tensors used for barrier op
    std::vector<at::Tensor> barrierTensors_;

    // Clone of blockingWait_ from ProcessGroupHCCL.
    bool blockingWait_ = false;

    // Clone of opTimeout_ from ProcessGroupHCCL.
    std::chrono::milliseconds opTimeout_;

    // Ephemeral timeouts are owned by exactly one work,
    // and reset after that work completes.
    // There may be more than one ephemeral timeout active at the same time,
    // and this variable is used to track the ownership of ephemeral timeout.
    std::chrono::milliseconds ownedEphermeralTimeout_ = std::chrono::milliseconds(0);

    // Time point representing when the work started.
    std::chrono::time_point<std::chrono::steady_clock> workStartTime_;

    // Record the collective sequential number.
    uint64_t seq_{0};

    // Indicates if the hccl start event has been updated to the store trace.
    // This will be used by desync debug.
    bool startTraceUpdated_{false};

    // Record collective sizes for debug. We only record the size on the first
    // device as multi-device per process is deprecated
    size_t numelIn_ = -1;
    size_t numelOut_ = -1;

    // Wrapper method for the static checkForHCCLErrors which can be overridden
    // for tests.
    virtual std::exception_ptr checkForHCCLErrors(const std::vector<std::shared_ptr<HCCLComm>>& hcclComms) const;

    friend std::ostream& operator<<(std::ostream& output, const WorkHCCL& workHCCL);

    // AVOID_RECORD_STREAMS implementation helper.
    // Stores references to participating non-output tensors (ie inputs,
    // flattened intermediates).
    // We'll clear this list in synchronizeInternal, just after user-facing
    // stream(s) are synced with the hccl work stream(s).
    // For in-place collectives, some refs stashed here may alias outputs_,
    // but that doesn't do any harm.
    std::shared_ptr<TensorShelf> stashed_for_allocator_safety_;

   private:
    // Helper function for synchronize
    void synchronizeInternal(std::chrono::milliseconds timeout);

    // Helper function shared by synchronizeInternal and blockCurrentStream:
    // establishes stream dependencies on the HCCL end events and releases
    // allocator bookkeeping (recorded streams, stashed tensors). No barrier
    // device sync, no blocking wait, so the host never blocks here.
    void blockStreamsAndCleanupRecords();

    // Checks for HCCL errors and sets an appropriate exception_ptr.
    void checkAndSetException();

    // Checks for HCCL errors and throws an appropriate exception.
    void checkAndThrowException();

    // Just checks whether NPU execution has started, without modifying
    // exception_ptr.
    bool startedNPUExecutionInternal(ErrorHandlingMode errorHandling = SkipCleanUp) const;

    // Just checks whether NPU execution has completed, without modifying
    // exception_ptr.
    bool finishedNPUExecutionInternal(ErrorHandlingMode errorHandling = SkipCleanUp) const;

    // Get a Future object that will be marked as completed internally.
    c10::intrusive_ptr<c10::ivalue::Future> getFuture() override;

    // Get a Future result of each work (e.g. success, different error types).
    // instead of the tensor output.
    c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override;

    // Store a reference to HCCL collective's outputs, used by result and to
    // give a more descriptive message when representing the Work as a string.
    std::shared_ptr<std::vector<at::Tensor>> outputs_;

    // Reference to the store so that we can write aborted communicators
    // to the store.
    c10::intrusive_ptr<c10d::Store> store_;

    // The future returned by getFuture.
    c10::intrusive_ptr<at::ivalue::Future> future_;

    // the future result (e.g., success or failure) of the work
    c10::intrusive_ptr<at::ivalue::Future> futureWorkResult_;

    // save inputs for tensor free when WorkHCCL::wait
    std::vector<std::pair<c10::weak_intrusive_ptr<c10::StorageImpl>, c10_npu::NPUStream>> recorded_inputs_;
    std::vector<void*> recorded_block_ptr_for_inputs_;
    std::vector<std::pair<c10::weak_intrusive_ptr<c10::StorageImpl>, c10_npu::NPUStream>> recorded_outputs_;

    std::vector<at::Tensor> lazy_destroy_tensors_;

    // unique id used to tell the trace buffer that this
    // work has completed
    c10::optional<uint64_t> trace_id_;
    c10::optional<uint64_t> trace_reset_epoch_;

    // Whether timing events are enabled for this work. This is independent
    // from the status-save event used by PTA's desync diagnostics.
    bool timingEnabled_{false};

    mutable std::once_flag print_flag;

    friend class ProcessGroupHCCL;
  };
  struct Options : c10d::Backend::Options {
    explicit Options(bool is_high_priority_stream = false);

    // return intrusive_ptr of the object
    static c10::intrusive_ptr<Options> create(
        bool _is_high_priority_stream = false,
        std::chrono::milliseconds timeout = kNoTimeout) {
      return c10::make_intrusive<Options>(_is_high_priority_stream);
    }

    std::unordered_map<std::string, std::variant<uint32_t, uint64_t, int32_t, std::string>> hccl_config;

    std::chrono::milliseconds opTimeout;
    // Schedule HCCL operations on high priority CUDA streams
    bool is_high_priority_stream;

    std::vector<uint32_t> global_ranks_in_group;

    std::string group_id;
  };

  // Helper class related to TORCH_HCCL_DESYNC_DEBUG.
  class DesyncDebugger {
   public:
    // Initialize and enable DesyncDebugger.
    void init(int rank, int size, int globalRank, size_t pgId, c10::intrusive_ptr<c10d::Store> store);

    // Log work start to the Store.
    void logWorkStart(WorkHCCL& work);

    // Log work end to the Store.
    void logWorkEnd(WorkHCCL& work);

    // Run desync debug. Called by the watchdog when a work times out.
    void run();

   private:
    // Whether desync debug is enabled. If false, all methods are no-op.
    bool enabled_{false};

    // Rank information copied from ProcessGroupHCCL during initialization.
    int rank_;
    int size_;
    int globalRank_;
    size_t pgId_;

    c10::intrusive_ptr<c10d::Store> store_;

    // Store keys for the most recent HCCL collective start and end events.
    std::string traceKeyStart_;
    std::string traceKeyEnd_;
  };

  class HeartbeatMonitor {
   public:
    // Create a monitor for the owning ProcessGroupHCCL.
    HeartbeatMonitor(ProcessGroupHCCL* pg);
    virtual ~HeartbeatMonitor() = default;

    // Start the heartbeat monitor thread.
    void start();

    // Set the stop flag and wake the monitor thread.
    void stop();

    // Wait for the monitor thread and its diagnostic tasks to finish.
    void join();

    // Run the loop that checks watchdog progress and handles dump requests.
    virtual void runLoop();

    // Set the last update time of watchdog thread.
    void setLastWorkListUpdateTime(std::chrono::time_point<std::chrono::steady_clock> time);

    int getDumpTimeout() const;

    // Fault dumps require both the monitor thread and the dump option.
    bool getDumpOnException() const {
      return watchdogHeartbeatMonitorEnabled_ && dumpOnException_;
    }

    // Util function to get the HCCL watchdog timeout error message.
    std::string getHCCLWatchdogTimeoutErrorMsg(const std::string& extraMsg);

    // Util function to get the HCCL watchdog timeout exit message.
    std::string getHCCLWatchdogTimeoutExitMsg(const std::string& exitReason);

   protected:
    // The monitor thread uses the PG to read watchdog state and save diagnostics.
    // The raw pointer is safe because the PG joins this thread before destruction.
    ProcessGroupHCCL* pg_;

   private:
    // Whether to start the heartbeat monitor thread.
    bool watchdogHeartbeatMonitorEnabled_;

    // Whether to print C++ stack traces when the monitor detects an unclean shutdown.
    bool logCppStackOnUncleanShutdown_;

    // The heartbeat monitor thread.
    std::thread hcclHeartbeatMonitorThread_;

    // Whether the monitor thread should stop.
    std::atomic<bool> terminateHeartbeatMonitorThread_{false};

    // Condition variable used to wake the monitor thread early.
    std::condition_variable monitorWakeUpCV_;

    // Used only by the monitor loop when waiting on its condition variable.
    std::mutex monitorMutex_;

    // Last time the watchdog updated its work list.
    std::chrono::time_point<std::chrono::steady_clock> lastWorkListUpdateTime_;

    // Whether to dump debug info on watchdog timeout or HCCL errors.
    bool dumpOnException_;

    // Timeout for deciding that the watchdog has stopped making progress.
    int heartbeatTimeoutInSec_;

    // Maximum time to wait for a diagnostic dump to finish.
    int waitTimeoutDumpInMilSec_;

    // How often to check the Store for coordinated dump requests.
    int coordCheckIntervalMilSec_;
  };

  // Class that runs as a side thread to check whether the HCCL collective
  // is timed out or errors on the cached HCCL communicators.
  class Watchdog {
   public:
    Watchdog(ProcessGroupHCCL* pg);
    virtual ~Watchdog() = default;

    // Start the watchdog thread.
    void start();

    // Join the watchdog thread.
    void join();

    // Function that runs as part of a separate thread and checks for errors on
    // HCCL communicators. We need a separate thread to check for HCCL errors
    // since we can't rely on the user calling certain methods like wait(),
    // isCompleted() etc. to detect and remediate errors. In addition to this,
    // we need a mechanism to safely abort and remove HCCL communicators from
    // our cache. This can be done cleanly by having a thread for the
    // ProcessGroupHCCL class. Attempting to modify the communicator cache from
    // the WorkHCCL class might run into issues with object lifetime since the
    // ProcessGroupHCCL object might get destroyed before the WorkHCCL object.
    void run();

    // Watchdog's inside loop.
    // Takes care of cleaning up completed work, and aborting upon failure or
    // timeout.
    void runLoop();

    // Notify the loop inside watchdog.
    void notify();

    void checkAndSetRemoteError();

    // A helper function to get the src rank of a signal from the Store. This is
    // nonblocking function returning -1 if the signal is not available yet.
    int getSignalSrcRank(c10::intrusive_ptr<c10d::Store>& store, const std::string& signal);

    uint64_t getHeartbt() const;

   private:
    std::thread hcclCommWatchdogThread_;

    // We need to keep a reference to the PG instance so that we can access
    // the member functions of the PG instance. We store a raw pointer on
    // purpose because the watchdog thread now still lives within the
    // lifetime of the PG instance.
    ProcessGroupHCCL* pg_;

    // Whether the HCCL watchdog should rethrow errors caught in run().
    bool rethrowHcclErrors_;

    // Whether timeout exceptions can be rethrown even when general rethrow is disabled.
    bool tearDownOnTimeout_;

    // Set in runLoop() when a timeout should be rethrown by run()'s catch block.
    bool rethrowTimeoutException_ = false;

    std::exception_ptr watchDogException_ = nullptr;

    // Condition Variable for watchdog thread sleep
    std::condition_variable workMetaListCV_;

    // Heartbeat of watchdog thread.
    std::atomic_uint64_t heartbeat_;

    // Whether to propagate detected errors to all ranks in the same PG
    // through TCPStore. Initialized from TORCH_HCCL_PROPAGATE_ERROR.
    bool propagatePgError_;

    // Whether desync debugging is enabled for this watchdog.
    bool desyncDebug_;

    // Helper that records work progress and reports desync information.
    DesyncDebugger desyncDebugger_;
  };

  // If you wish to create multiple process groups, each with a potentially
  // different rank and size, you can do so by passing a new store instance
  // to each one. If you have only a single store object, you can
  // use the `c10d::PrefixStore` to derive scoped instances.
  // This is also what the Python API in torch.distributed does.

  // The process group instance keeps a reference to the store because
  // it may be used long after the constructor runs. In fact, the constructor
  // doesn't create any HCCL communicators. A single HCCL communicator can
  // only be used on a specific set of devices, and are therefore created
  // on-demand when a collective runs. If another collective is executed later,
  // against a different set of devices, the process group creates another HCCL
  // communicator. These HCCL communicators are cached and reused if possible.
  ProcessGroupHCCL(
      const c10::intrusive_ptr<c10d::Store>& store,
      int rank,
      int size,
      c10::intrusive_ptr<Options> options = Options::create());

  // Only used for typedef in CustomRegisterSchema.cpp
  ProcessGroupHCCL(int rank, int size) : c10d::Backend(rank, size) {}

  // This constructor includes the deprecated `groupName` argument.
  // If you have existing code that uses the `groupName`, you can replace
  // it by specifying a `c10d::PrefixStore(groupName, store)` for store.
  C10_DEPRECATED ProcessGroupHCCL(
      const c10::intrusive_ptr<c10d::Store>& store,
      int rank,
      int size,
      const std::string& groupName,
      c10::intrusive_ptr<Options> options = Options::create())
      : ProcessGroupHCCL(store, rank, size, options) {}

  ~ProcessGroupHCCL() override;

  c10::intrusive_ptr<Options> getOptions() {
    return options_;
  }

  const std::string getBackendName() const override {
    return std::string(HCCL_BACKEND_NAME);
  }

  void eagerConnectSingleDevice(at::Device device) override;

  bool supportsCoalescing() const override {
    return true;
  }

  void startCoalescing() override;

  c10::intrusive_ptr<c10d::Work> endCoalescing() override;

  // For specifying a composite optype, such as ALLGATHER and REDUCE_SCATTER
  c10::intrusive_ptr<c10d::Work> endCoalescing(c10d::OpType optype);

  c10::intrusive_ptr<c10d::Work> broadcast(
      std::vector<at::Tensor>& tensors,
      const c10d::BroadcastOptions& opts = c10d::BroadcastOptions()) override;

  c10::intrusive_ptr<c10d::Work> allreduce(
      std::vector<at::Tensor>& tensors,
      const c10d::AllreduceOptions& opts = c10d::AllreduceOptions()) override;

  static at::Tensor prepareFunctionalAllReduceInput(const at::Tensor& input);

  // The independent functional entry supplies prepared input and separate output.
  c10::intrusive_ptr<c10d::Work> allreduce_out(
      const at::Tensor& input,
      at::Tensor& output,
      const c10d::AllreduceOptions& opts);

  c10::intrusive_ptr<c10d::Work> allreduce_coalesced(
      std::vector<at::Tensor>& tensors,
      const c10d::AllreduceCoalescedOptions& opts = c10d::AllreduceCoalescedOptions()) override;

  c10::intrusive_ptr<c10d::Work> reduce(
      std::vector<at::Tensor>& tensors,
      const c10d::ReduceOptions& opts = c10d::ReduceOptions()) override;

  c10::intrusive_ptr<c10d::Work> _reduce_oop(
      at::Tensor& outputTensors,
      at::Tensor& inputTensors,
      const c10d::ReduceOptions& opts = c10d::ReduceOptions());

  c10::intrusive_ptr<c10d::Work> batch_isend_irecv(
      std::vector<std::string>& op_type,
      std::vector<at::Tensor>& tensors,
      std::vector<int64_t> remote_rank_list);

  c10::intrusive_ptr<c10d::Work> batch_isend_irecv_inner(
      std::vector<std::string>& op_type,
      std::vector<at::Tensor>& tensors,
      std::vector<int64_t> remote_rank_list);

  at::Tensor byte_alignment(at::Tensor& tensors) const;

  c10::intrusive_ptr<c10d::Work> _reduce_scatter_base_uneven_inner(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& inputSplitSizes,
      const c10d::ReduceScatterOptions& opts);

  c10::intrusive_ptr<c10d::Work> _reduce_scatter_base_uneven(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& inputSplitSizes,
      const c10d::ReduceScatterOptions& opts);

  c10::intrusive_ptr<c10d::Work> _allgather_base_uneven_inner(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& outputSplitSizes,
      const c10d::AllgatherOptions& opts);

  c10::intrusive_ptr<c10d::Work> _allgather_base_uneven(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& outputSplitSizes,
      const c10d::AllgatherOptions& opts);

  c10::intrusive_ptr<c10d::Work> _alltoallvc_inner(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& sendCountMatrix,
      const c10d::AllToAllOptions& opts);

  c10::intrusive_ptr<c10d::Work> _alltoallvc(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& sendCountMatrix,
      const c10d::AllToAllOptions& opts);

  c10::intrusive_ptr<c10d::Work> allgather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const c10d::AllgatherOptions& opts = c10d::AllgatherOptions()) override;

  c10::intrusive_ptr<c10d::Work> allgather_togather(
      std::vector<at::Tensor>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const c10d::AllgatherOptions& opts = c10d::AllgatherOptions());

  c10::intrusive_ptr<c10d::Work> allgather_into_tensor_coalesced(
      std::vector<at::Tensor>& outputs,
      std::vector<at::Tensor>& inputs,
      const c10d::AllgatherOptions& opts = c10d::AllgatherOptions()) override;

  c10::intrusive_ptr<c10d::Work> _allgather_base(
      at::Tensor& outputbuffer,
      at::Tensor& inputbuffer,
      const c10d::AllgatherOptions& opts = c10d::AllgatherOptions()) override;

  c10::intrusive_ptr<c10d::Work> reduce_scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const c10d::ReduceScatterOptions& opts = c10d::ReduceScatterOptions()) override;

  c10::intrusive_ptr<c10d::Work> _reduce_scatter_base(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      const c10d::ReduceScatterOptions& opts = c10d::ReduceScatterOptions()) override;

  c10::intrusive_ptr<c10d::Work> reduce_scatter_tensor_coalesced(
      std::vector<at::Tensor>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const c10d::ReduceScatterOptions& opts = c10d::ReduceScatterOptions()) override;

  c10::intrusive_ptr<c10d::Work> barrier(const c10d::BarrierOptions& opts = c10d::BarrierOptions()) override;

  // Unsupported Ops
  c10::intrusive_ptr<c10d::Work> gather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const c10d::GatherOptions& opts = c10d::GatherOptions()) override;

  c10::intrusive_ptr<c10d::Work> scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const c10d::ScatterOptions& opts = c10d::ScatterOptions()) override;

  c10::intrusive_ptr<c10d::Work> send(std::vector<at::Tensor>& tensors, int dstRank, int tag) override;

  c10::intrusive_ptr<c10d::Work> recv(std::vector<at::Tensor>& tensors, int srcRank, int tag) override;

  void groupStart();

  void groupEnd();

  c10::intrusive_ptr<c10d::Work> recvAnysource(std::vector<at::Tensor>& tensors, int tag) override;

  c10::intrusive_ptr<c10d::Work> alltoall_base(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& outputSplitSizes,
      std::vector<int64_t>& inputSplitSizes,
      const c10d::AllToAllOptions& opts = c10d::AllToAllOptions()) override;

  c10::intrusive_ptr<c10d::Work> alltoall(
      std::vector<at::Tensor>& output_tensors,
      std::vector<at::Tensor>& input_tensors,
      const c10d::AllToAllOptions& opts = c10d::AllToAllOptions()) override;

  static const int64_t kProcessGroupHCCLOpTimeoutMillis;

  // COMPAT(< 2.14): torch < 2.14's Backend::setSequenceNumberForGroup() throws
  //   unless the backend overrides it (2.14, pytorch#188611, turns it into a
  //   warning no-op and removes the backend overrides), so HCCL keeps this
  //   empty override.
  // CAN REMOVE when MIN_SUPPORTED >= (2, 14)
  void setSequenceNumberForGroup() override;

  // Retrieves the current sequence number for the whole group, which should be
  // in sync. If the returned number is not consistent across the group, it
  // may indicate that there is some sort of collective desynchronization.
  uint64_t getSequenceNumberForGroup() override;

  std::shared_ptr<HCCLComm> getHcclCommByDevicesFromCache(const std::vector<at::Device>& devices);

  std::shared_ptr<HCCLComm> getHcclCommByDevices(const std::vector<at::Device>& devices);

  std::shared_ptr<HCCLComm> tryGetHcclComm(c10::DeviceIndex device);

  int64_t getHcclComm(int rankid);

  void setHcclCommName(const std::string& hccl_comm_name);

  void resumeHcclComm(int device_id);

  void setNSLBCommConfig(HcclCommConfig** commConfig);

  bool setCommWorkingDevNic(
      const HcclComm& comm,
      int nranks,
      std::vector<uint32_t>& ranks,
      std::vector<bool>& useBackup,
      int rankid,
      int hcclCommType,
      int p2pPeer);

  bool setSwitchNicComm(int rankid, int nranks, std::vector<uint32_t>& ranks, std::vector<bool>& useBackup);

  void setWatchdogStatus(int status);

  void clearWorkMetaList();

  std::string getHcclCommName(int rankid, bool init_comm = true);

  // Provides an API to abort the ProcessGroup (similar to hcclCommAbort)
  // instead of relying on ProcessGroupHCCL destructor.
  bool abort(c10::optional<std::string> abortReason = c10::nullopt);

  void shutdown() override;

  void deleteTCPStoreKey();

  void abortAndClearHcclComm(c10::optional<std::string> abortReason);

  std::string getHcclCommNameWithoutInit(std::vector<std::shared_ptr<HCCLComm>>& hcclComms) const;

  // Return the global ranks of a PG
  const std::vector<uint32_t>& groupRanks() const;

  int64_t getStreamId(bool p2p, int peer);

  int64_t getCollStreamId(at::Device device);

  int64_t getP2PStreamId(at::Device device, int peer, int is_batched);

  void windowRegisterAndExchange(int64_t windowSize, std::vector<uint32_t>& peerRanks);

  const at::Tensor& getWindowMem();

  std::shared_ptr<c10::Allocator> getMemAllocator() override;

  void registerMemPool(c10_npu::MemPool* pool, bool symm = false);
  void deregisterMemPool(c10_npu::MemPool* pool);

  void setTimeout(std::chrono::milliseconds timeout);

  // This method adds a temporary extension for the timeout period,
  // applying to all collectives between the calling of this API and
  // the completion of the first collective on the GPU. While this feature
  // provides flexibility in specific scenarios, it introduces statefulness
  // to timeout setting. Therefore, it is advisable to use this API sparingly
  // and consider alternative approaches, such as directly setting the timeout
  // or utilizing a barrier collective (one can set any timeout to the barrier),
  // whenever feasible.
  void addEphemeralTimeout(const std::chrono::milliseconds& timeout);

  c10d::ErrorType getError() override;

 protected:
  // Helper that broadcasts HCCL Master ID to all ranks through the store
  void broadcastMasterID(HcclRootInfo* hcclID, bool isSingleP2POp, const std::string& devicesKey, int p2pRank);

  // All-gathers scalable root infos from the selected roots through the process-group store.
  void allgatherScalableRootInfos(int rootIdx, HcclRootInfo* rootInfo, std::vector<HcclRootInfo>& rootInfoList);

  // Helper that either looks up the cached HCCL communicators or creates
  // a new set of HCCL communicators as a cache entry
  std::vector<std::shared_ptr<HCCLComm>>& getHCCLComm(
      const std::string& devicesKey,
      const std::vector<at::Device>& devices,
      HcclCommType commType = HcclCommType::DEFAULT,
      HcclCommConfig* commConfig = nullptr,
      int p2pRank = 0);

  // Get the data vol for HCCL operators.
  void recordDataVol(
      std::string opName,
      const std::string dataVol,
      const int currRank,
      std::vector<std::shared_ptr<HCCLComm>>& hcclComms);

  // Get the comm for HCCL operators.
  void recordComm(
      std::string filename,
      std::string opName,
      const int currRank,
      std::vector<std::shared_ptr<HCCLComm>>& hcclComms);

  // Wrapper method which can be overridden for tests.
  virtual std::exception_ptr checkForHCCLErrors(const std::vector<std::shared_ptr<HCCLComm>>& hcclComms);

  virtual c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL> initWork(
      std::vector<at::Device> devices,
      int rank,
      c10d::OpType opType,
      bool isP2P = false,
      const char* profilingTitle = nullptr,
      const std::vector<at::Tensor>& inputs = {},
      const std::vector<at::Tensor>& outputs = {},
      bool record = false);

  void setGroupDesc(const std::string& desc) {
    pg_desc_ = desc;
  }

  const std::string& getGroupDesc() const {
    return pg_desc_;
  }

  void setP2pPeer(int newPeer) {
    peer_ = newPeer;
  }

  const int getP2pPeer() const {
    return peer_;
  }

  // In the timeout case and we will dump debug info such as the NCCL flight
  // recorder to storage. Down the road, if we have more complicated or blocking
  // operations, we might need to use a side thread to do it.
  bool dumpDebuggingInfo(bool includeStack = true, bool onlyActive = false);
  void dumpExtraDebuggingInfo();
  std::future<bool> launchAsyncPythonTracebackDump();
  bool dumpPythonTraceback();

  // Broadcast a flight-recorder dump request to this process and other ranks.
  void broadcastDumpSignal();

  // Broadcast a signal from a source rank to the ranks sharing the Store.
  void broadcastSignal(c10::intrusive_ptr<c10d::Store>& store, const std::string& signal, int srcRank);

  // Instance of the heartbeat monitor thread.
  std::unique_ptr<HeartbeatMonitor> heartbeatMonitor_;

  // Protects the PG-level error state.
  std::mutex errorMutex_;

  // The first error reported for this process group.
  c10d::ErrorType error_ = c10d::ErrorType::SUCCESS;
  static std::atomic<bool> shouldDumpEarly_;

  // Instance of the watchdog thread.
  std::unique_ptr<Watchdog> watchdog_;
  // Function that directly trigger std::abort so that the whole process
  // gets terminated.
  virtual void terminateProcess(std::string errMsg);

  // A helper function to wait for a future to complete or timeout.
  bool waitForFutureOrTimeout(
      std::future<bool>& fut,
      const std::chrono::milliseconds& timeOutMilSec,
      const std::string& futDescription,
      ::c10d::C10dLoggingData& debugLog,
      bool throwException = false);

  // Do not call this directly, use ProcessGroup::setGroupName instead.
  void setGroupName(const std::string& name) {
    pg_name_ = name;
  }

  const std::string& getGroupName() const {
    return pg_name_;
  }

  static const int64_t kWatchdogThreadSleepMillis;

  // The store is used to broadcast the HCCL unique ID of rank 0. This store
  // comes with prefix and it is different across ProcessGroup HCCL instances
  // (aka, different ProcessGroups).
  c10::intrusive_ptr<c10d::Store> store_;

  // Reference to the store without prefix so that keys are same across all
  // ProcessGroup HCCL instances and (key, value) pairs written to the store are
  // global.
  c10::intrusive_ptr<c10d::Store> globalStore_;

  // The lock which protects the write/read of
  // ephemeralTimeoutActive_/ephemeralTimeoutInflight_.
  std::mutex mtxTimeoutExtension_;

  // The ephemeral timeout added on top of existing timeout for works issued
  // before first work finishes.
  std::chrono::milliseconds ephemeralTimeoutActive_ = std::chrono::milliseconds(0);

  // The ephemeral timeout addition which has been already applied to work.
  std::chrono::milliseconds ephemeralTimeoutInflight_ = std::chrono::milliseconds(0);

  const c10::intrusive_ptr<Options> options_;

  // The number of HCCL communicators that have been created during
  // the lifetime of this process group. This sequence number is
  // used to scope keys used in the store.
  uint64_t hcclCommCounter_{0};

  // The HCCL communicator that the process group has cached.
  // The key is a list of NPU devices that an operation is operating on
  // The NPU devices are stored in a device sequence and the cache HCCL
  // communicator is associated with this NPU device sequence

  // e.g. If the process group op only uses device 0, then the value of
  // the used device string stored (value of the hashmap) would be "0".

  //      If the process group op uses device 0 - 7 and the each tensor of the
  //      input tensor list is on device, 0, 1, 2, 3, 4, 5, 6, 7 separately,
  //      then the value of the used device string (key) stored would be
  //      "0,1,2,3,4,5,6,7"

  //      If the process group op uses device 0 - 7 and the each tensor of the
  //      input tensor list is on device, 0, 4, 5, 6, 7, 1, 2, 3 separately,
  //      then the value of the used device string stored would be
  //      "0,4,5,6,7,1,2,3"
  //
  //      Note that the order of the device for the tensor list matters.
  std::unordered_map<std::string, std::vector<std::shared_ptr<HCCLComm>>> devHCCLCommMap_;

  std::unordered_set<std::string> reportedErrorComms_;

  std::unordered_map<int, std::vector<std::string>> p2pSendRecvKeys_;

  std::unordered_map<std::string, std::string> devHCCLCommNameMap_;

  std::unordered_set<std::string> TCPStoreKeyList_;

  // Mutex to guard maps like devHCCLCommMap_.
  std::mutex mutex_;

  // Size of ring buffer where we store HCCL Traces for debugging.
  int hcclTraceBufferSize_;

  // Stores TORCH_HCCL_DEBUG_INFO_PIPE_FILE value, cached in constructor
  // for thread-safe access in heartbeatMonitor thread.
  std::string debugInfoPipeFile_;

  // Whether or not we should terminate the watchdog and workCleanup threads.
  std::atomic<bool> terminateProcessGroup_;

  // This is the signal from watchdog threads to indicate whether the monitor
  // thread should dump. Making it static so that it is accessible from all the
  // PGs. With this flag, monitor thread would dump debug info under any one of
  // the 3 conditions: 1: this flag is set to true by the watchdog thread when
  // it detects a timeout. 2: timeout signal is received from
  // other ranks through tcpstore 3: no heartbeat of watchdog Note that only the
  // monitor thread from PG0 should dump the debug info and only once
  static std::atomic<bool> shouldDump_;

  // Vector to Store WorkHCCL pointers
  std::list<ProcessGroupHCCL::WorkHCCL> workMetaList_;

  // Mutex to Guard workMetaList_
  std::mutex workMetaListMutex_;

  // Add Work Pointer to workVector
  void workEnqueue(c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>);

  // Condition variable to control how long the  watchdog thread waits.
  std::condition_variable watchdogCV_;

  // Mutex for watchdog.
  std::mutex watchdogCVMutex_;

  // The NPU streams used by HCCL kernels
  std::unordered_map<std::string, std::vector<c10_npu::NPUStream>> hcclStreams_;

  // The NPU events used to sync HCCL streams
  std::unordered_map<std::string, std::vector<c10_npu::NPUEvent>> hcclEvents_;

  // The NPU events used to control task rate to protect streams
  std::unordered_map<std::string, std::vector<c10_npu::NPUEvent>> rateCtrlEvents_;

  std::unordered_map<std::string, std::vector<uint64_t>> collectiveCnts_;

  // Device Indexes used for all collectives in this group
  std::set<int> usedDeviceIdxs_;

  int coalescing_state_ = 0;

  at::Device coalescedDevice_ = at::Device("npu");

  std::shared_ptr<HCCLComm> coalescedComm_ = nullptr;

  TensorShelf coalescedTensors_;

  // Recv tensors of internal (non-base) format coalesced in the current group,
  // paired as {user_tensor, base_format_buffer}. The format cast back into the
  // user tensor must be deferred until endCoalescing(), after the grouped HCCL
  // recv ops are actually submitted by hcclGroupEnd().
  std::vector<std::pair<at::Tensor, at::Tensor>> coalescedP2PFormatCasts_;

  // map from the key: "group name + pg counter (ID)" to the
  // HCCL Master ID count. This needs to be group and pg specific

  // For each process group, we need a uniform unique HCCL Master ID counter to
  // ensure that HCCL operation in this process group can be completed
  // successfully. Since each process group ID belongs to a group name, the key
  // to this map is a combination of group name and ProcessGroupHCCL ID.
  static std::unordered_map<std::string, ssize_t> pgUniqueHCCLIDCnt_;

  // map from group name to the pg counter (ID) within that group

  // For each group with the "group name" (which is the key), we need to
  // keep track of a unique process group ID when creating a new
  // ProcessGroupHCCL for this "group name". Therefore, the value of this
  // map keeps the unique ProcessGroupHCCL's ID for a specific group with
  // the "group name". The reason we need a per-group process group ID counter
  // is that different group can have different ranks and we need ensure that
  // each group has its own uniform process group ID for all its ranks.
  static std::unordered_map<std::string, ssize_t> processGroupCounterMap_;

  // Some ops may have completed, but user still hasn't called `work.wait()`.
  // When watchdog detects this, it transfers the TensorShelf from `work` to
  // this `shelves` structure. Next time we execute ProcessGroupNCCL's methods
  // on main thread, we clear the `shelves` in one shot. This is mainly because
  // watchdog (a side thread) unstashing the shelf directly seems to cause some
  // problem.
  std::vector<std::shared_ptr<TensorShelf>> shelvesToUnstash_;
  std::mutex shelvesMutex_;

  // Whether or not wait() and synchronize() are blocking operations that wait
  // for the operation to complete.
  bool blockingWait_ = false;

  // Whether or not the workCleanupThread is used to perform async error
  // handling.
  ErrorHandlingMode asyncErrorHandling_ = NoHandling;

  // Whether or not to enable timeout root cause analysis.
  bool desyncDebug_;

  // the perfdump path
  static std::string perfdumppath;

  struct CommStruct {
    std::string comm_name;
    std::string op_name;

    bool operator<(const CommStruct& other) const {
      return std::tie(comm_name, op_name) < std::tie(other.comm_name, other.op_name);
    }
  };

  std::set<CommStruct> commset;

  // Temporarily not implemented: std::unordered_set<std::string> abortedComms_;

  // The number of active hcclGroupStart() calls. This counter will be increased
  // by 1 when hcclGroupStart() is called and decreased by 1 when hcclGroupEnd()
  // is called.
  static thread_local uint64_t hcclActiveGroupCounter_;

  // Counting for the sequential number of HCCL collective call.
  // (specifically, how many actual kernels we launched, which differs from
  // op_id_ when coalescing is enabled)
  uint64_t seqCollective_{0};

  // Counting for the sequential number of HCCL P2P calls.
  uint64_t seqP2P_{0};

  // Compatibility-only layout slot. Community semantics use seqCollective_ /
  // seqP2P_ for Work and FR entries, and no runtime path reads or increments
  // this field. Keep it until a separately reviewed ABI cleanup.
  uint64_t seq_{0};

  // Incrementing counter for logical operations (collective or p2p) issued on
  // the ProcessGroup
  uint64_t op_id_{0};

  std::string pg_name_;

  int peer_;

  std::vector<uint32_t> global_ranks_in_group;

  std::exception_ptr watchDogException_ = nullptr;

  std::shared_ptr<ProcessGroupStatus> pgStatus_ = std::make_shared<ProcessGroupStatus>();

  struct StatusStruct {
    uint64_t seq = 0;
    std::string pgId;
    std::string opType;
    std::string commIds;
    std::string status;
  };

  StatusStruct StatusInfo;

  bool refreshStatusInfo(ProcessGroupHCCL::WorkHCCL work, std::string status);

  bool is_refreshed = false;

  static std::unordered_map<std::string, StatusStruct> StatusOutput_;

  static std::mutex StatusMapmutex_;

  void updateStatusOutput();

  bool recordHcclStatus(const std::string path, bool end = false, bool error = false);

  static int deviceId_;

  static int numRanks_;

  static std::string exceptionMessage_;

  size_t uid_;

  std::string logPrefix_;

  std::string pg_desc_;

  std::string tcpMasterAddr;

  uint32_t tcpMasterPort;

 private:
  inline static const std::shared_ptr<npu_logging::Logger> loggerHccl =
      npu_logging::logging().getLogger("torch_npu.hccl");

  std::string hcclRankPrefixForLog(const char* role = nullptr, int64_t targetRank = -1) const {
    const auto pgRank = getRank();
    const auto& ranks = options_->global_ranks_in_group;
    int globalRank = -1;
    if (pgRank >= 0 && (ranks.empty() || static_cast<size_t>(pgRank) < ranks.size())) {
      globalRank = ranks.empty() ? pgRank : static_cast<int>(ranks[pgRank]);
    }

    const auto* rankEnv = std::getenv("RANK");
    char* end = nullptr;
    const bool rankInLogger = rankEnv != nullptr && globalRank >= 0 && std::strtol(rankEnv, &end, 10) == globalRank &&
        end != rankEnv && *end == '\0';
    auto prefix = rankInLogger ? c10::str("[", pg_name_, " pg_rank=", pgRank, "] ")
                               : c10::str("[", pg_name_, " global_rank=", globalRank, " pg_rank=", pgRank, "] ");
    if (role == nullptr) {
      return prefix;
    }

    const auto rankCount = ranks.empty() ? static_cast<size_t>(getSize()) : ranks.size();
    int64_t targetGlobalRank = -1;
    if (static_cast<uint64_t>(targetRank) < rankCount) {
      targetGlobalRank = ranks.empty() ? targetRank : ranks[targetRank];
    }
    return c10::str(prefix, "[", role, " global rank ", targetGlobalRank, ", ", role, " PG rank ", targetRank, "] ");
  }

  // Helper that encapsulates work shared across all collective communication
  // primitives.
  template <typename Fn>
  c10::intrusive_ptr<c10d::Work> collective(
      std::vector<at::Tensor>& input,
      std::vector<at::Tensor>& output,
      Fn fn,
      c10d::OpType opType,
      bool asyncOp = false);

  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<c10d::Work> collective(
      std::vector<at::Tensor>& input,
      std::vector<at::Tensor>& output,
      Fn fn,
      PreProcess pre,
      PostProcess post,
      c10d::OpType opType,
      bool asyncOp = false);

  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<c10d::Work> collectiveCoalesced(
      std::vector<at::Tensor>& input,
      std::vector<at::Tensor>& output,
      Fn fn,
      PreProcess pre,
      PostProcess post,
      c10d::OpType opType,
      bool asyncOp = false,
      const char* profilingTitle = "");

  std::vector<std::shared_ptr<HCCLComm>>& createHCCLComm(
      const std::string& devicesKey,
      const std::vector<at::Device>& devices,
      HcclCommType commType = HcclCommType::DEFAULT,
      HcclCommConfig* commConfig = nullptr,
      int p2pRank = 0);

  void createHCCLCommOrigin(
      const std::string& devicesKey,
      const std::vector<at::Device>& devices,
      HcclCommType commType,
      HcclCommConfig* commConfig,
      std::vector<std::shared_ptr<HCCLComm>>& hcclComms,
      std::vector<c10_npu::NPUStream>& streamVal,
      int p2pRank);

  void createHCCLCommScalable(
      const std::vector<at::Device>& devices,
      HcclCommConfig* commConfig,
      std::vector<std::shared_ptr<HCCLComm>>& hcclComms,
      std::vector<c10_npu::NPUStream>& streamVal,
      uint32_t numRoots);

  bool createHCCLCommEx(
      const std::string& devicesKey,
      const std::vector<at::Device>& devices,
      HcclCommType commType,
      HcclCommConfig* commConfig,
      std::vector<std::shared_ptr<HCCLComm>>& hcclComms,
      std::vector<c10_npu::NPUStream>& streamVal,
      int p2pRank);

  bool createHCCLCommSub(
      const std::string& devicesKey,
      const std::vector<at::Device>& devices,
      HcclCommType commType,
      HcclCommConfig* commConfig,
      std::vector<std::shared_ptr<HCCLComm>>& hcclComms,
      std::vector<c10_npu::NPUStream>& streamVal,
      int p2pRank,
      bool isOrigin = false);

  void createHCCLCommForZeroCopy(
      std::vector<std::shared_ptr<HCCLComm>>& hcclComms,
      std::unordered_map<std::string, std::string>& envMap);

  // Helper that encapsulates work shared across point-to-point communication
  // primitives. It is the same structure as the helper used for collective
  // communication primitives.
  template <typename Fn>
  c10::intrusive_ptr<c10d::Work> pointToPoint(std::vector<at::Tensor>& tensor, Fn fn, int peer, c10d::OpType opType);

  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<c10d::Work> pointToPoint(
      std::vector<at::Tensor>& tensor,
      Fn fn,
      int peer,
      c10d::OpType opType,
      PreProcess pre,
      PostProcess post);

  // Checks for HCCL errors on each of the communicators and returns an
  // appropriate exception_ptr (nullptr if no errors).
  static std::exception_ptr checkForHCCLErrorsInternal(const std::vector<std::shared_ptr<HCCLComm>>& hcclComms);

  // Checks for HCCLL errors via devHCCLCommMap_ instead of WorkHCCL
  void checkHcclComms();

  // Function that runs as part of a separate thread and checks for errors on
  // HCCL communicators. We need a separate thread to check for HCCL errors
  // since we can't rely on the user calling certain methods like wait(),
  // isCompleted() etc. to detect and remediate errors. In addition to this, we
  // need a mechanism to safely abort and remove HCCL communicators from our
  // cache. This can be done cleanly by having a thread for the ProcessGroupHCCL
  // class. Attempting to modify the communicator cache from the WorkHCCL class
  // might run into issues with object lifetime since the ProcessGroupHCCL
  // object might get destroyed before the WorkHCCL object.
  void hcclCommWatchdog();

  // Watchdog's inside loop.
  // Takes care of cleaning up completed work, and aborting upon failure or
  // timeout.
  void workCleanupLoop();

  // Generates a prefix that is unique to this process group and rank, for
  // disambiguating logs
  std::string createLogPrefix() const;

  // Returns the unique prefix created in createLogPrefix
  const std::string& logPrefix() const;

  // Returns the global rank of the device. This function assumes that users
  // always create a default global process group(PG) which includes all
  // devices. It is called in the constructor of ProcessGroupHCCL, so it always
  // return the rank_ of the the very first PG created, aka, default global PG.
  const int& globalRank() const;

  // Util function to assign timeout to each work.
  void assignTimeoutToWork(
      const c10::intrusive_ptr<ProcessGroupHCCL::WorkHCCL>& work,
      const c10::intrusive_ptr<Options>& option);

  void silenceCheck(at::Tensor& input, c10d::OpType opType);

  HcclCommConfig createHcclCommConfigWithOptions();

  c10_npu::NPUStream getHcclNPUStream(const at::Device& device);

  static std::string getMstxHcclMsg(
      const std::string& opName,
      uint64_t dataCnt,
      HcclDataType hcclType,
      HcclComm comm,
      int64_t streamId,
      int srcRank,
      int dstRank);

  std::unordered_map<c10d::OpType, std::pair<at::Tensor, at::Tensor>> silenceCheckCache_;

  std::atomic<WatchdogStatus> watchdogStatus{WatchdogStatus::RUN};

  static ProcessGroupHCCL* global_;

  // window memory
  void* windowHandle_ = nullptr;

  c10::optional<at::Tensor> windowMem_;

  uint32_t cached_aic_num;

  uint32_t cached_aiv_num;
};

// Dumps the HCCL comm traces and additional information about the Process
// Group.
TORCH_API std::string dump_hccl_trace(bool includeCollectives, bool includeStackTraces, bool onlyActive);

// Resets all HCCL Flight Recorder entries and starts a new reset epoch.
TORCH_API void reset_hccl_trace();

// Dumps the HCCL comm traces and additional information about the Process
// Group in JSON formatted string.
// We don't include stack traces in JSON format as it is far too much data.
TORCH_API std::string dump_hccl_trace_json(bool includeCollectives, bool onlyActive);

// Gets a mutable reference to a global optional function.Heartbeat Monitor
// will use this function to dump traces, if available. Inside fbcode, we
// store a function here that uses an internal tool for process tracing
TORCH_API c10::optional<std::function<void(std::function<void(const std::string&)>)>>& get_cpp_trace_dumper();

// Similar to get_cpp_trace_dumper, this stores a function defined in
// torch-python layer that lets us check whether the GIL can be acquired,
// helpful for instrumenting in cases where a hang was observed.
typedef bool (*gil_checker_t)();

TORCH_API gil_checker_t& get_gil_checker();
} // namespace c10d_npu
