#include "torch_npu/csrc/profiler/mspti_activity_profiler.h"
#include "torch_npu/csrc/profiler/mspti_correlation_context.h"

#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <limits>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "libkineto.h"
#include "GenericTraceActivity.h"
#include "torch_npu/csrc/framework/interface/MsptiInterface.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/toolkit/profiler/common/utils.h"

namespace torch_npu {
namespace profiler {
namespace detail {
std::atomic<uint64_t> msptiCorrelationEpoch{0};
} // namespace detail
namespace {

constexpr size_t kBufferSize = 8 * 1024 * 1024; // 8 MiB

std::mutex g_mtx;
std::vector<MsptiEvent> g_events;
msptiSubscriberHandle g_subscriber = nullptr;

std::unordered_map<uint64_t, uint64_t> g_externalByCorrelation;

// Native MSPTI tokens are unique across sessions, independently of Kineto IDs.
struct LaunchSite {
  uint64_t cpuId = 0;
  int64_t timestamp_ns = 0;
  int64_t processId = 0;
  int64_t threadId = 0;
};
std::unordered_map<uint64_t, LaunchSite> g_launchSites;
uint64_t g_nextNativeToken = 0; // guarded by g_mtx; never reset on stop/start

// Approximate, per-session cap on retained MSPTI-owned records (not process RSS).
// String allocations, hash-map node/bucket overhead and vector spare capacity
// are excluded; this is a soft cap, not an RSS bound.
constexpr size_t kMiB = 1024 * 1024;
constexpr size_t kDefaultMaxDeviceBufferBytes = 128 * kMiB;
constexpr char kDeviceBufferSizeEnv[] = "ACTIVITIES_MAX_NPU_BUFFER_SIZE_MB";
size_t g_maxDeviceBufferBytes = kDefaultMaxDeviceBufferBytes;
size_t g_retainedBytes = 0;
uint64_t g_receivedRecords = 0; // Counts delivered records, including dropped ones.
uint64_t g_droppedDeviceRecords = 0;
uint64_t g_droppedCorrelationRecords = 0;
bool g_warnedDeviceBufferCap = false;

// The owner remains valid until its trace is processed or the object is
// destroyed. Only callbacks delivered before the final flush is closed may
// retain records. The owner and receive gate are protected by g_mtx.
MsptiActivityProfiler* g_sessionOwner = nullptr;
bool g_acceptRecords = false;

// Drop both elements and backing allocations, unlike container::clear().
// Must be called while holding g_mtx.
void releaseRetainedRecordsLocked() {
  std::vector<MsptiEvent>().swap(g_events);
  std::unordered_map<uint64_t, uint64_t>().swap(g_externalByCorrelation);
  std::unordered_map<uint64_t, LaunchSite>().swap(g_launchSites);
  g_retainedBytes = 0;
}

// All helpers below are called with g_mtx held, except parseDeviceBufferBytes().
size_t parseDeviceBufferBytes() {
  const char* raw = std::getenv(kDeviceBufferSizeEnv);
  if (raw == nullptr || *raw == '\0' || *raw == '-') {
    return kDefaultMaxDeviceBufferBytes;
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long mib = std::strtoull(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0' || mib > std::numeric_limits<size_t>::max() / kMiB) {
    return kDefaultMaxDeviceBufferBytes;
  }
  return static_cast<size_t>(mib) * kMiB;
}

bool wouldExceedDeviceBufferCap(size_t additional) {
  // Subtraction avoids overflow in g_retainedBytes + additional.
  return additional > g_maxDeviceBufferBytes || g_retainedBytes > g_maxDeviceBufferBytes - additional;
}

void warnDeviceBufferCapOnce() {
  if (g_warnedDeviceBufferCap) {
    return;
  }
  g_warnedDeviceBufferCap = true;
  ASCEND_LOGW(
      "mspti: retained records reached the %zu MiB soft buffer limit; "
      "additional MSPTI records are being dropped (configure %s to increase it)",
      g_maxDeviceBufferBytes / kMiB,
      kDeviceBufferSizeEnv);
}

// Direct CANN launches use the producer's native correlation stack.
// Queued launches also capture the producer's logical scope and restore it on
// the consumer's independent native stack.
struct ProducerCorrelationScope {
  uint64_t token = 0;
  uint64_t epoch = 0;
  uint64_t nativeHandle = 0;
};
thread_local std::vector<ProducerCorrelationScope> g_producerCorrelationStack;
bool g_sessionActive = false; // guarded by g_mtx

// Only the thread that owns a native Push can Pop it. Late scopes may outlive
// profiling, and Kineto may no longer dispatch their matching Pop. Retire
// them on this thread before admitting its first scope in a newer epoch.
void retireStaleProducerScopes(uint64_t epoch) {
  while (!g_producerCorrelationStack.empty() && g_producerCorrelationStack.back().epoch != epoch) {
    const auto scope = g_producerCorrelationStack.back();
    g_producerCorrelationStack.pop_back();
    ReleaseMsptiNativeCorrelationScope(scope.nativeHandle);
  }
}

int64_t g_corrCounter = 1LL << 30; // 1,073,741,824  (< 2^32 - 1)

std::vector<msptiActivityKind> computeEnabledKinds(const std::set<libkineto::ActivityType>& acts) {
  using AT = libkineto::ActivityType;
  std::vector<msptiActivityKind> ks;
  if (acts.count(AT::CONCURRENT_KERNEL) != 0) {
    ks.push_back(MSPTI_ACTIVITY_KIND_KERNEL);
    ks.push_back(MSPTI_ACTIVITY_KIND_COMMUNICATION);
    ks.push_back(MSPTI_ACTIVITY_KIND_ACL_API);
    ks.push_back(MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
  }
  if (acts.count(AT::GPU_MEMCPY) != 0) {
    ks.push_back(MSPTI_ACTIVITY_KIND_MEMCPY);
  }
  if (acts.count(AT::GPU_MEMSET) != 0) {
    ks.push_back(MSPTI_ACTIVITY_KIND_MEMSET);
  }
  return ks;
}

void bufferRequested(uint8_t** buffer, size_t* size, size_t* maxNumRecords) {
  void* p = nullptr;
  if (posix_memalign(&p, 8, kBufferSize) != 0 || p == nullptr) {
    ASCEND_LOGE("mspti bufferRequested: failed to allocate %zu bytes", kBufferSize);
    *buffer = nullptr;
    *size = 0;
    *maxNumRecords = 0;
    return;
  }
  *buffer = static_cast<uint8_t*>(p);
  *size = kBufferSize;
  *maxNumRecords = 0;
}

int64_t nextCorrelationId() {
  return g_corrCounter++;
}

void bufferCompleted(uint8_t* buffer, size_t /*size*/, size_t validSize) {
  msptiActivity* record = nullptr;
  std::lock_guard<std::mutex> lk(g_mtx);
  // MSPTI may deliver a callback after the final flush. Always return its
  // buffer, but never repopulate records after the collection window closes.
  if (g_sessionOwner == nullptr || !g_acceptRecords) {
    ::free(buffer);
    return;
  }
  MsptiActivityProfiler* session = g_sessionOwner;
  while (at_npu::native::MsptiActivityGetNextRecord(buffer, validSize, &record) && record) {
    ++g_receivedRecords;
    switch (record->kind) {
      case MSPTI_ACTIVITY_KIND_KERNEL: {
        auto* k = reinterpret_cast<msptiActivityKernel*>(record);
        // Check before creating std::string fields in MsptiEvent. Dropped
        // records should not require avoidable temporary host allocations.
        if (wouldExceedDeviceBufferCap(sizeof(MsptiEvent))) {
          ++g_droppedDeviceRecords;
          warnDeviceBufferCapOnce();
          break;
        }
        MsptiEvent e;
        e.name = (k->name != nullptr && k->name[0] != '\0') ? k->name
            : (k->type != nullptr && k->type[0] != '\0')    ? k->type
                                                            : "mspti_kernel";
        e.start_ns = static_cast<int64_t>(k->start);
        e.end_ns = static_cast<int64_t>(k->end);
        e.device = k->ds.deviceId;
        e.resource = k->ds.streamId;
        e.correlation = nextCorrelationId();
        e.msptiCorrelation = static_cast<int64_t>(k->correlationId);
        e.atype = libkineto::ActivityType::CONCURRENT_KERNEL;
        e.kernelType = (k->type != nullptr) ? k->type : "";
        e.streamId = static_cast<int64_t>(k->ds.streamId);
        g_retainedBytes += sizeof(MsptiEvent);
        g_events.push_back(std::move(e));
        if (session != nullptr) {
          // Preserve the kernel lanes needed by Kineto after records are freed.
          session->noteDeviceAndLane(k->ds.deviceId, k->ds.streamId);
        }
        break;
      }
      case MSPTI_ACTIVITY_KIND_COMMUNICATION: {
        auto* c = reinterpret_cast<msptiActivityCommunication*>(record);
        if (wouldExceedDeviceBufferCap(sizeof(MsptiEvent))) {
          ++g_droppedDeviceRecords;
          warnDeviceBufferCapOnce();
          break;
        }
        MsptiEvent e;
        e.name = (c->name != nullptr && c->name[0] != '\0') ? c->name : "mspti_communication";
        e.start_ns = static_cast<int64_t>(c->start);
        e.end_ns = static_cast<int64_t>(c->end);
        e.device = c->ds.deviceId;
        e.resource = c->ds.streamId;
        e.correlation = nextCorrelationId();
        e.atype = libkineto::ActivityType::COLLECTIVE_COMM;
        e.commName = (c->commName != nullptr) ? c->commName : "";
        e.streamId = static_cast<int64_t>(c->ds.streamId);
        g_retainedBytes += sizeof(MsptiEvent);
        g_events.push_back(std::move(e));
        if (session != nullptr) {
          // Communication activities also require device/stream lane metadata.
          session->noteDeviceAndLane(c->ds.deviceId, c->ds.streamId);
        }
        break;
      }
      case MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
        auto* x = reinterpret_cast<msptiActivityExternalCorrelation*>(record);
        // MSPTI activity records may be packed: copy the fields before
        // passing them to std::unordered_map APIs that take references.
        if (x->externalKind != MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0) {
          break;
        }
        const uint64_t correlationId = x->correlationId;
        const uint64_t externalId = x->externalId;
        auto it = g_externalByCorrelation.find(correlationId);
        if (it != g_externalByCorrelation.end()) {
          // Conflicting reports cannot identify a unique CPU launch.
          // Do not let an old token overwrite a valid new-session token
          // (or vice versa). Keep the ambiguity until the trace is cleared.
          if (it->second != externalId) {
            it->second = 0;
          }
        } else if (wouldExceedDeviceBufferCap(sizeof(std::pair<const uint64_t, uint64_t>))) {
          ++g_droppedCorrelationRecords;
          warnDeviceBufferCapOnce();
        } else {
          g_externalByCorrelation.emplace(correlationId, externalId);
          g_retainedBytes += sizeof(std::pair<const uint64_t, uint64_t>);
        }
        break;
      }
      default:
        break;
    }
  }
  ::free(buffer);
}

} // namespace

MsptiCorrelationSnapshot CurrentMsptiCorrelationSnapshot() {
  const uint64_t epoch = detail::msptiCorrelationEpoch.load(std::memory_order_acquire);
  if ((epoch & 1U) == 0) {
    return {}; // profiler inactive: do not access TLS in the hot path
  }
  if (!g_producerCorrelationStack.empty() && g_producerCorrelationStack.back().epoch == epoch) {
    return {g_producerCorrelationStack.back().token, epoch};
  }
  return {};
}

bool IsMsptiCorrelationEpochActive(uint64_t epoch) {
  return (epoch & 1U) != 0 && detail::msptiCorrelationEpoch.load(std::memory_order_acquire) == epoch;
}

MsptiActivityProfiler::~MsptiActivityProfiler() {
  // A session can be abandoned without a matching processTrace() (e.g., an
  // exception during profiler teardown). Drain and deactivate before its
  // callback metadata becomes dangling, then release any unconsumed records.
  if (status_ == libkineto::TraceStatus::RECORDING) {
    stop();
  }
  std::lock_guard<std::mutex> lk(g_mtx);
  if (g_sessionOwner == this) {
    g_sessionOwner = nullptr;
    g_acceptRecords = false;
    if (g_sessionActive) {
      g_sessionActive = false;
      detail::msptiCorrelationEpoch.fetch_add(1, std::memory_order_release); // odd -> even
    }
    releaseRetainedRecordsLocked();
  }
}

void MsptiActivityProfiler::start() {
  if (!at_npu::native::IsSupportMsptiFunc()) {
    errors_.emplace_back("libmspti.so not available - mspti session inactive");
    return;
  }
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    // The global MSPTI buffers belong to one session through processTrace().
    // Claim ownership under the same lock as the cleanup: a new start must
    // never erase another session's as-yet-unprocessed trace. This also
    // serializes concurrent attempts to start profiling.
    if (g_sessionOwner != nullptr) {
      errors_.emplace_back("mspti: previous session has not finished processing its trace");
      return;
    }
    g_sessionOwner = this;
    g_acceptRecords = false; // Reserve first; callbacks are enabled below.
    g_sessionActive = false;
    device_ = 0;
    hasDevice_ = false;
    lanes_.clear();
    releaseRetainedRecordsLocked();
    g_maxDeviceBufferBytes = parseDeviceBufferBytes();
    g_warnedDeviceBufferCap = false;
    g_receivedRecords = 0;
    g_droppedDeviceRecords = 0;
    g_droppedCorrelationRecords = 0;
  }
  // Subscription/registration can fail after ownership has been reserved.
  // Release only our reservation, never another session's state.
  const auto abandonStart = [this]() {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_sessionOwner == this) {
      g_sessionOwner = nullptr;
      g_acceptRecords = false;
    }
  };
  msptiSubscriberHandle subscriber = nullptr;
  if (!at_npu::native::MsptiSubscribe(&subscriber)) {
    abandonStart();
    errors_.emplace_back("msptiSubscribe failed");
    return;
  }
  if (!at_npu::native::MsptiActivityRegisterCallbacks(bufferRequested, bufferCompleted)) {
    if (subscriber != nullptr) {
      at_npu::native::MsptiUnsubscribe(subscriber);
    }
    abandonStart();
    errors_.emplace_back("msptiActivityRegisterCallbacks failed");
    return;
  }
  g_subscriber = subscriber;
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_acceptRecords = true;
  }
  // Teardown remains possible if enabling activities fails partway
  // through start().
  status_ = libkineto::TraceStatus::RECORDING;
  for (auto k : computeEnabledKinds(activities_)) {
    if (!at_npu::native::MsptiActivityEnable(k)) {
      errors_.emplace_back(std::string("msptiActivityEnable failed for kind ") + std::to_string(static_cast<int>(k)));
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (!g_sessionActive) {
      const auto epoch = detail::msptiCorrelationEpoch.fetch_add(1, std::memory_order_release) + 1; // even -> odd
      sessionEpoch_.store(epoch, std::memory_order_release);
      g_sessionActive = true;
    }
  }
  // This thread may still carry scopes from an earlier recording. Other
  // producers retire their stale scopes lazily, on their own threads.
  retireStaleProducerScopes(sessionEpoch_.load(std::memory_order_acquire));
}

void MsptiActivityProfiler::stop() {
  if (status_ != libkineto::TraceStatus::RECORDING) {
    // start() can fail before a subscriber/session is installed.
    status_ = libkineto::TraceStatus::PROCESSING;
    return;
  }
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_sessionOwner != this) {
      status_ = libkineto::TraceStatus::PROCESSING;
      return;
    }
    if (g_sessionActive) {
      g_sessionActive = false;
      detail::msptiCorrelationEpoch.fetch_add(1, std::memory_order_release); // odd -> even
    }
  }
  // Do not wait for arbitrary producer scopes or queue callbacks here. An
  // admitted old token can be pushed or popped after this point, but cannot
  // resolve to a CPU operation in a later recording.

  constexpr auto kDrainInterval = std::chrono::milliseconds(25);
  constexpr int kRequiredEmptyStreak = 3;
  constexpr int kSafetyIterations = 400;

  size_t prev = 0;
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    prev = g_receivedRecords;
  }
  int emptyStreak = 0;
  int iterations = 0;
  while (iterations++ < kSafetyIterations) {
    at_npu::native::MsptiActivityFlushAll(1);
    std::this_thread::sleep_for(kDrainInterval);
    size_t now = 0;
    {
      std::lock_guard<std::mutex> lk(g_mtx);
      now = g_receivedRecords; // Still changes if records were dropped at the cap.
    }
    if (now == prev) {
      if (++emptyStreak >= kRequiredEmptyStreak) {
        break;
      }
    } else {
      emptyStreak = 0;
      prev = now;
    }
  }
  if (iterations >= kSafetyIterations) {
    ASCEND_LOGW(
        "mspti: drain hit the safety bound after %d polls with %zu received records; records may still have been arriving",
        iterations,
        prev);
  }

  for (auto k : computeEnabledKinds(activities_)) {
    at_npu::native::MsptiActivityDisable(k);
  }
  if (g_subscriber != nullptr) {
    at_npu::native::MsptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
  }
  // Flush once more after unsubscribe to drain the final batch of records.
  // If this fails, report the possible loss before closing the receive gate.
  if (!at_npu::native::MsptiActivityFlushAll(1)) {
    ASCEND_LOGW("mspti: final activity flush failed; trace may be incomplete");
  }
  std::this_thread::sleep_for(kDrainInterval);
  // The final flush has completed. Keep ownership until processTrace() or
  // destruction, but reject any subsequent MSPTI callbacks.
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_sessionOwner == this) {
      g_acceptRecords = false;
    }
  }
  status_ = libkineto::TraceStatus::PROCESSING;
}

void MsptiActivityProfiler::pushCorrelationId(uint64_t id) {
  uint64_t epoch = 0;
  uint64_t token = 0;
  {
    // Allocate a unique native token and register its CPU ID under the same
    // lock as the session admission/close gate. Never hold this lock across a
    // native Push/Pop or a CANN invocation.
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_sessionOwner != this || !g_sessionActive) {
      // An inactive Push may still be paired with a Pop. Preserve any
      // outstanding scope from this session rather than popping it early.
      const auto previousEpoch = sessionEpoch_.load(std::memory_order_acquire);
      if (previousEpoch != 0 && !g_producerCorrelationStack.empty() &&
          g_producerCorrelationStack.back().epoch == previousEpoch) {
        g_producerCorrelationStack.push_back(ProducerCorrelationScope{0, previousEpoch, 0});
      }
      return;
    }
    epoch = detail::msptiCorrelationEpoch.load(std::memory_order_relaxed);
    if (g_nextNativeToken != std::numeric_limits<uint64_t>::max()) {
      token = ++g_nextNativeToken;
    }
    if (token != 0 && !wouldExceedDeviceBufferCap(sizeof(std::pair<const uint64_t, LaunchSite>))) {
      g_launchSites.emplace(
          token,
          LaunchSite{
              id,
              static_cast<int64_t>(torch_npu::toolkit::profiler::Utils::GetClockTime()),
              static_cast<int64_t>(torch_npu::toolkit::profiler::Utils::GetPid()),
              static_cast<int64_t>(torch_npu::toolkit::profiler::Utils::GetTid())});
      g_retainedBytes += sizeof(std::pair<const uint64_t, LaunchSite>);
    } else {
      ++g_droppedCorrelationRecords;
      warnDeviceBufferCapOnce();
    }
  }

  retireStaleProducerScopes(epoch);
  // Native stacks are thread-local. Even if stop/start occurs before Push
  // returns, this token cannot match an entry in the new session.
  g_producerCorrelationStack.push_back(ProducerCorrelationScope{token, epoch, 0});
  g_producerCorrelationStack.back().nativeHandle = PushMsptiNativeCorrelationToken(token);
}

void MsptiActivityProfiler::popCorrelationId() {
  // A late Pop may be delivered after stop(), but a different profiler
  // instance (including one reusing the same address) must not remove it.
  if (g_producerCorrelationStack.empty() ||
      g_producerCorrelationStack.back().epoch != sessionEpoch_.load(std::memory_order_acquire)) {
    return;
  }
  const auto scope = g_producerCorrelationStack.back();
  g_producerCorrelationStack.pop_back();
  ReleaseMsptiNativeCorrelationScope(scope.nativeHandle);
}

std::vector<std::string> MsptiActivityProfiler::errors() {
  return errors_;
}

void MsptiActivityProfiler::processTrace(libkineto::ActivityLogger& logger) {
  processTraceImpl(logger, 0, 0);
}

void MsptiActivityProfiler::processTrace(
    libkineto::ActivityLogger& logger,
    libkineto::getLinkedActivityCallback /*getLinkedActivity*/,
    int64_t startTime,
    int64_t endTime) {
  processTraceImpl(logger, startTime, endTime);
}

void MsptiActivityProfiler::processTraceImpl(libkineto::ActivityLogger& logger, int64_t startTime, int64_t endTime) {
  std::lock_guard<std::mutex> lk(g_mtx);
  if (g_sessionOwner != this) {
    // For example, start() was rejected while another session owns the trace.
    // Do not export or release records belonging to the other session.
    return;
  }
  if (g_acceptRecords) {
    ASCEND_LOGW("mspti: cannot process the trace before stop() completes");
    return;
  }
  const bool haveWindow = (startTime > 0 && endTime > startTime);
  size_t emitted = 0;
  size_t dropped = 0;
  size_t linked = 0;
  std::set<uint64_t> startedFlows;

  for (const auto& e : g_events) {
    if (haveWindow && (e.end_ns < startTime || e.start_ns > endTime)) {
      ++dropped;
      continue;
    }
    libkineto::GenericTraceActivity act;
    act.activityType = e.atype;
    act.activityName = e.name;
    act.startTime = e.start_ns;
    act.endTime = e.end_ns;
    act.id = static_cast<int32_t>(e.correlation);
    act.device = static_cast<int32_t>(e.device);
    act.resource = static_cast<int32_t>(e.resource);

    // Only tokens registered in this recording can produce a CPU-NPU flow.
    // Old scopes and records that outlive stop/start remain unlinked, even
    // when Kineto reuses a CPU ID. Export the original Kineto ID, not the
    // internal MSPTI token.
    uint64_t token = static_cast<uint64_t>(e.externalId);
    if (token == 0 && e.msptiCorrelation != 0) {
      auto found = g_externalByCorrelation.find(static_cast<uint64_t>(e.msptiCorrelation));
      if (found != g_externalByCorrelation.end()) {
        token = found->second;
      }
    }
    const auto site = g_launchSites.find(token);
    if (site != g_launchSites.end() && site->second.cpuId != 0) {
      const auto cpuId = site->second.cpuId;
      act.flow.id = static_cast<uint32_t>(cpuId);
      act.flow.type = libkineto::kLinkAsyncCpuGpu;
      act.flow.start = 0;
      ++linked;

      if (startedFlows.insert(cpuId).second) {
        libkineto::GenericTraceActivity tail;
        tail.activityType = libkineto::ActivityType::PRIVATEUSE1_RUNTIME;
        tail.activityName = e.name;
        tail.startTime = e.start_ns;
        tail.endTime = e.start_ns;
        tail.id = static_cast<int32_t>(cpuId);
        tail.device = static_cast<int32_t>(site->second.processId);
        tail.resource = static_cast<int32_t>(site->second.threadId);
        tail.flow.id = static_cast<uint32_t>(cpuId);
        tail.flow.type = libkineto::kLinkAsyncCpuGpu;
        tail.flow.start = 1;
        tail.log(logger);
      }
    }

    if (e.atype == libkineto::ActivityType::CONCURRENT_KERNEL) {
      if (!e.kernelType.empty()) {
        act.addMetadataQuoted("type", e.kernelType);
      }
      act.addMetadata("streamId", e.streamId);
    } else if (e.atype == libkineto::ActivityType::COLLECTIVE_COMM) {
      if (!e.commName.empty()) {
        act.addMetadataQuoted("commName", e.commName);
      }
      act.addMetadata("streamId", e.streamId);
    }
    act.log(logger);
    ++emitted;
  }
  // Kineto has consumed the parsed records. The device and stream lanes are
  // cached in the session, so the next metadata queries need no g_events.
  // A callback that arrives after this point cannot repopulate the globals.
  g_acceptRecords = false;
  g_sessionOwner = nullptr;
  releaseRetainedRecordsLocked();
  ASCEND_LOGI(
      "mspti: emitted %zu activities, %zu linked to a launching operation across %zu flows "
      "(%zu outside capture window)",
      emitted,
      linked,
      startedFlows.size(),
      dropped);
  if (g_droppedDeviceRecords != 0 || g_droppedCorrelationRecords != 0) {
    ASCEND_LOGI(
        "mspti: dropped %llu device and %llu correlation records due to the %zu MiB soft cap",
        static_cast<unsigned long long>(g_droppedDeviceRecords),
        static_cast<unsigned long long>(g_droppedCorrelationRecords),
        g_maxDeviceBufferBytes / kMiB);
  }
}

std::unique_ptr<libkineto::DeviceInfo> MsptiActivityProfiler::getDeviceInfo() {
  // Above any real process id, so the NPU lane renders below the CPU lane.
  constexpr int64_t kNpuSortIndex = 0x1000000;
  std::lock_guard<std::mutex> lk(g_mtx);
  return std::make_unique<libkineto::DeviceInfo>(
      libkineto::DeviceInfo{device_, kNpuSortIndex, std::string("NPU"), std::string("Ascend NPU")});
}

void MsptiActivityProfiler::noteDeviceAndLane(int64_t device, int64_t resource) {
  // Called by bufferCompleted() with g_mtx already held.
  if (!hasDevice_) {
    device_ = device;
    hasDevice_ = true;
  }
  lanes_.emplace(device, resource);
}

std::vector<libkineto::ResourceInfo> MsptiActivityProfiler::getResourceInfos() {
  std::lock_guard<std::mutex> lk(g_mtx);
  std::vector<libkineto::ResourceInfo> out;
  for (const auto& lane : lanes_) {
    const int64_t device = lane.first;
    const int64_t resource = lane.second;
    out.push_back(
        libkineto::ResourceInfo{resource, resource, device, std::string("NPU stream ") + std::to_string(resource)});
  }
  return out;
}

std::unique_ptr<libkineto::CpuTraceBuffer> MsptiActivityProfiler::getTraceBuffer() {
  return nullptr;
}

} // namespace profiler
} // namespace torch_npu
