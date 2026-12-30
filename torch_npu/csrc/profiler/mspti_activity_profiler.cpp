#include "torch_npu/csrc/profiler/mspti_activity_profiler.h"
#include "torch_npu/csrc/profiler/mspti_correlation_context.h"
#include "torch_npu/csrc/profiler/mstx_mgr.h"
#include "torch_npu/csrc/profiler/profiler_api.h"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <limits>
#include <mutex>
#include <set>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "libkineto.h"
#include "GenericTraceActivity.h"
#include "output_base.h"
#include "ThreadUtil.h"
#include "torch_npu/csrc/framework/interface/MsptiInterface.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/core/npu/npu_log.h"

namespace torch_npu {
namespace profiler {
namespace detail {
std::atomic<uint64_t> msptiCorrelationEpoch{0};
} // namespace detail
namespace {

constexpr size_t kBufferSize = 8 * 1024 * 1024; // 8 MiB
// Reserve separate display PID ranges above Linux PIDs for host MSTX and CANN.
constexpr int64_t kMstxPidOffset = 0x400000;
constexpr int64_t kCannPidOffset = 0x800000;
constexpr int64_t kNpuSortIndex = 0x1000000;
// Kineto exports negative resource IDs as positive, so -1 would alias stream 1.
constexpr int32_t kNoStreamLane = std::numeric_limits<int32_t>::max();

std::mutex g_mtx;
std::vector<MsptiEvent> g_events;

libkineto::DeviceInfo npuDeviceInfo(int64_t device) {
  return {device, kNpuSortIndex + device, "Ascend Hardware", "NPU " + std::to_string(device)};
}

// Stream markers share an ID and host-provided text, but the host and device
// have independent timestamps and lanes. Buffers can arrive in either order.
struct MarkerSpan {
  int64_t start = 0;
  int64_t end = 0;
  int64_t pid = 0;
  int64_t tid = 0;
};
struct Marker {
  std::string name;
  std::string domain;
  MarkerSpan host;
  MarkerSpan device;
  bool instant = false;
  bool withDevice = false;
};
using MarkerMap = std::unordered_map<uint64_t, Marker>;
MarkerMap g_markers;
std::vector<int32_t> g_memoryDeviceIds;
msptiSubscriberHandle g_subscriber = nullptr;

std::unordered_map<uint64_t, uint64_t> g_externalByCorrelation;

// Native MSPTI tokens are unique across sessions, independently of Kineto IDs.
std::unordered_map<uint64_t, uint64_t> g_cpuIdByToken;
uint64_t g_nextNativeToken = 0; // guarded by g_mtx; never reset on stop/start

// Approximate, per-session cap on retained MSPTI-owned records (not process RSS).
// String allocations, hash-map node/bucket overhead and vector spare capacity
// are excluded; this is a soft cap, not an RSS bound.
constexpr size_t kMiB = 1024 * 1024;
constexpr size_t kDefaultMaxDeviceBufferBytes = 128 * kMiB;
constexpr char kDeviceBufferSizeEnv[] = "ACTIVITIES_MAX_NPU_BUFFER_SIZE_MB";
size_t g_maxDeviceBufferBytes = kDefaultMaxDeviceBufferBytes;
size_t g_retainedBytes = 0;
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
  MarkerMap().swap(g_markers);
  std::unordered_map<uint64_t, uint64_t>().swap(g_externalByCorrelation);
  std::unordered_map<uint64_t, uint64_t>().swap(g_cpuIdByToken);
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

constexpr int32_t kFirstCorrelationId = 1 << 30;
int64_t g_corrCounter = kFirstCorrelationId;

std::vector<msptiActivityKind> computeEnabledKinds(const std::set<libkineto::ActivityType>& acts) {
  using AT = libkineto::ActivityType;
  // start() enables OVERHEAD separately before these activities to capture their setup costs.
  std::vector<msptiActivityKind> ks;
  if (acts.count(AT::CONCURRENT_KERNEL) != 0) {
    ks.push_back(MSPTI_ACTIVITY_KIND_KERNEL);
    ks.push_back(MSPTI_ACTIVITY_KIND_COMMUNICATION);
    ks.push_back(MSPTI_ACTIVITY_KIND_ACL_API);
    ks.push_back(MSPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION);
  }
  if (acts.count(AT::GPU_USER_ANNOTATION) != 0) {
    ks.push_back(MSPTI_ACTIVITY_KIND_MARKER);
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
  static_assert(alignof(std::max_align_t) >= ACTIVITY_STRUCT_ALIGNMENT, "Insufficient MSPTI buffer alignment");
  void* p = std::malloc(kBufferSize);
  if (p == nullptr) {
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

int32_t nextCorrelationId() {
  constexpr int64_t maxId = std::numeric_limits<int32_t>::max();
  if (g_corrCounter > maxId) {
    if (g_corrCounter == maxId + 1) {
      ASCEND_LOGW("MSPTI activity IDs exhausted, remaining activities will have ID 0");
      ++g_corrCounter;
    }
    return 0;
  }
  return static_cast<int32_t>(g_corrCounter++);
}

const char* overheadName(msptiActivityOverheadKind kind) {
  switch (kind) {
    case MSPTI_ACTIVITY_OVERHEAD_MSPTI_RESOURCE:
      return "MSPTI Resource";
    case MSPTI_ACTIVITY_OVERHEAD_ACTIVITY_BUFFER_REQUEST:
      return "MSPTI Buffer Request";
    case MSPTI_ACTIVITY_OVERHEAD_ACTIVITY_BUFFER_FLUSH:
      return "MSPTI Buffer Flush";
    default:
      return "MSPTI Overhead";
  }
}

const char* memcpyName(msptiActivityMemcpyKind kind) {
  switch (kind) {
    case MSPTI_ACTIVITY_MEMCPY_KIND_HTOH:
      return "Memcpy HtoH";
    case MSPTI_ACTIVITY_MEMCPY_KIND_HTOD:
      return "Memcpy HtoD";
    case MSPTI_ACTIVITY_MEMCPY_KIND_DTOH:
      return "Memcpy DtoH";
    case MSPTI_ACTIVITY_MEMCPY_KIND_DTOD:
      return "Memcpy DtoD";
    case MSPTI_ACTIVITY_MEMCPY_KIND_DEFAULT:
      return "Memcpy Default";
    default:
      return "Memcpy Unknown";
  }
}

// Memory records use user device IDs, while kernels use logical IDs. Resolve
// the mapping before subscribing so the buffer callback never calls ACL.
std::vector<int32_t> memoryDeviceIds() {
  uint32_t count = 0;
  if (std::getenv("ASCEND_RT_VISIBLE_DEVICES") == nullptr || aclrtGetDeviceCount(&count) != ACL_SUCCESS) {
    return {};
  }
  std::vector<int32_t> ids(count);
  for (uint32_t i = 0; i < count; ++i) {
    if (c10_npu::acl::AclrtGetLogicDevIdByUserDevId(i, &ids[i]) != ACL_SUCCESS) {
      ids[i] = static_cast<int32_t>(i);
    }
  }
  return ids;
}

template <typename T>
void setMemoryActivity(MsptiEvent& e, const T& record) {
  e.start_ns = static_cast<int64_t>(record.start);
  e.end_ns = static_cast<int64_t>(record.end);
  e.device = record.deviceId < g_memoryDeviceIds.size() ? g_memoryDeviceIds[record.deviceId] : record.deviceId;
  e.streamId = record.streamId;
  e.resource = record.streamId == MSPTI_INVALID_STREAM_ID ? kNoStreamLane : e.streamId;
  e.bytes = record.bytes;
  e.isAsync = record.isAsync != 0;
  e.msptiCorrelation = record.correlationId;
}

void recordMarker(const msptiActivityMarker& record) {
  const bool device = record.sourceKind == MSPTI_ACTIVITY_SOURCE_KIND_DEVICE;
  const auto flag = record.flag;
  const bool withDevice = flag == MSPTI_ACTIVITY_FLAG_MARKER_INSTANTANEOUS_WITH_DEVICE ||
      flag == MSPTI_ACTIVITY_FLAG_MARKER_START_WITH_DEVICE || flag == MSPTI_ACTIVITY_FLAG_MARKER_END_WITH_DEVICE;
  const bool end = flag == MSPTI_ACTIVITY_FLAG_MARKER_END || flag == MSPTI_ACTIVITY_FLAG_MARKER_END_WITH_DEVICE;
  const uint64_t id = record.id;
  auto it = g_markers.find(id);
  if (it == g_markers.end()) {
    if (wouldExceedDeviceBufferCap(sizeof(MarkerMap::value_type))) {
      ++g_droppedDeviceRecords;
      warnDeviceBufferCapOnce();
      return;
    }
    it = g_markers.try_emplace(id).first;
    g_retainedBytes += sizeof(MarkerMap::value_type);
  }
  auto& marker = it->second;
  if (!device && !end) {
    marker.name = record.name ? record.name : "";
    marker.domain = record.domain ? record.domain : "";
  }
  marker.withDevice = withDevice || device;
  auto& span = device ? marker.device : marker.host;
  if (end) {
    span.end = record.timestamp;
    return;
  }
  marker.instant =
      flag == MSPTI_ACTIVITY_FLAG_MARKER_INSTANTANEOUS || flag == MSPTI_ACTIVITY_FLAG_MARKER_INSTANTANEOUS_WITH_DEVICE;
  span.start = record.timestamp;
  span.pid = device ? record.objectId.ds.deviceId : kMstxPidOffset + record.objectId.pt.processId;
  span.tid = device ? record.objectId.ds.streamId : record.objectId.pt.threadId;
}

void logMarkers(
    MsptiActivityProfiler& session,
    libkineto::ActivityLogger& logger,
    int64_t startTime,
    int64_t endTime,
    size_t& emitted,
    size_t& dropped) {
  using AT = libkineto::ActivityType;
  const bool haveWindow = startTime > 0 && endTime > startTime;
  auto logSpan = [&](const Marker& marker, const MarkerSpan& span, AT rangeType) {
    if (marker.name.empty() || span.start == 0 || (!marker.instant && span.end < span.start)) {
      return;
    }
    const auto end = marker.instant ? span.start : span.end;
    if (haveWindow && (end < startTime || span.start > endTime)) {
      ++dropped;
      return;
    }
    libkineto::GenericTraceActivity act;
    act.activityType = marker.instant ? AT::CPU_INSTANT_EVENT : rangeType;
    act.activityName = marker.name;
    act.startTime = span.start;
    act.endTime = end;
    act.id = nextCorrelationId();
    act.device = span.pid;
    act.resource = span.tid;
    session.noteDeviceAndLane(span.pid, span.tid);
    if (!marker.domain.empty()) {
      act.addMetadataQuoted("domain", marker.domain);
    }
    act.log(logger);
    ++emitted;
  };
  for (const auto& entry : g_markers) {
    const auto& marker = entry.second;
    // Kineto already records the original record_function on the CPU.
    if (marker.domain != DOMAIN_RECORD_FUNCTION || !marker.withDevice || marker.instant) {
      logSpan(marker, marker.host, AT::USER_ANNOTATION);
    }
    if (marker.withDevice) {
      logSpan(marker, marker.device, AT::GPU_USER_ANNOTATION);
    }
  }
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
    switch (record->kind) {
      case MSPTI_ACTIVITY_KIND_MARKER:
        recordMarker(*reinterpret_cast<const msptiActivityMarker*>(record));
        break;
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
        e.msptiCorrelation = k->correlationId;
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
      case MSPTI_ACTIVITY_KIND_ACL_API: {
        if (wouldExceedDeviceBufferCap(sizeof(MsptiEvent))) {
          ++g_droppedDeviceRecords;
          warnDeviceBufferCapOnce();
          break;
        }
        const auto* api = reinterpret_cast<const msptiActivityApi*>(record);
        MsptiEvent e;
        e.atype = libkineto::ActivityType::PRIVATEUSE1_RUNTIME;
        e.name = api->name && api->name[0] ? api->name : "ACL API";
        e.start_ns = static_cast<int64_t>(api->start);
        e.end_ns = static_cast<int64_t>(api->end);
        e.device = kCannPidOffset + api->pt.processId;
        e.resource = api->pt.threadId;
        e.correlation = nextCorrelationId();
        e.msptiCorrelation = api->correlationId;
        g_retainedBytes += sizeof(MsptiEvent);
        g_events.push_back(std::move(e));
        break;
      }
      case MSPTI_ACTIVITY_KIND_MEMCPY:
      case MSPTI_ACTIVITY_KIND_MEMSET: {
        if (wouldExceedDeviceBufferCap(sizeof(MsptiEvent))) {
          ++g_droppedDeviceRecords;
          warnDeviceBufferCapOnce();
          break;
        }
        MsptiEvent e;
        e.correlation = nextCorrelationId();
        if (record->kind == MSPTI_ACTIVITY_KIND_MEMCPY) {
          const auto* copy = reinterpret_cast<const msptiActivityMemcpy*>(record);
          e.atype = libkineto::ActivityType::GPU_MEMCPY;
          e.name = memcpyName(copy->copyKind);
          setMemoryActivity(e, *copy);
        } else {
          const auto* fill = reinterpret_cast<const msptiActivityMemset*>(record);
          e.atype = libkineto::ActivityType::GPU_MEMSET;
          e.name = "Memset";
          e.memsetValue = fill->value;
          setMemoryActivity(e, *fill);
        }
        // An invalid device ID becomes Kineto's overhead PID (-1) on export.
        if (e.device == MSPTI_INVALID_DEVICE_ID) {
          break;
        }
        session->noteDeviceAndLane(e.device, e.resource);
        g_retainedBytes += sizeof(MsptiEvent);
        g_events.push_back(std::move(e));
        break;
      }
      case MSPTI_ACTIVITY_KIND_OVERHEAD: {
        if (wouldExceedDeviceBufferCap(sizeof(MsptiEvent))) {
          ++g_droppedDeviceRecords;
          warnDeviceBufferCapOnce();
          break;
        }
        const auto* h = reinterpret_cast<const msptiActivityOverhead*>(record);
        MsptiEvent e;
        e.name = overheadName(h->overheadKind);
        e.start_ns = static_cast<int64_t>(h->start);
        e.end_ns = static_cast<int64_t>(h->end);
        e.atype = libkineto::ActivityType::OVERHEAD;
        e.correlation = nextCorrelationId();
        // Kineto's handleOverheadInfo reserves PID -1 and TID 0 for profiler overhead.
        e.device = -1;
        e.resource = 0;
        g_retainedBytes += sizeof(MsptiEvent);
        g_events.push_back(std::move(e));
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
  if (resourcesActive_) {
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
    status_ = libkineto::TraceStatus::ERROR;
    return;
  }
  std::vector<int32_t> deviceIds;
  if (activities_.count(libkineto::ActivityType::GPU_MEMCPY) ||
      activities_.count(libkineto::ActivityType::GPU_MEMSET)) {
    try {
      deviceIds = memoryDeviceIds();
    } catch (const c10::Error&) {
      ASCEND_LOGW("mspti: device ID mapping unavailable, keeping reported memory device IDs");
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    // The global MSPTI buffers belong to one session through processTrace().
    // Claim ownership under the same lock as the cleanup: a new start must
    // never erase another session's as-yet-unprocessed trace. This also
    // serializes concurrent attempts to start profiling.
    if (g_sessionOwner != nullptr) {
      if (g_sessionOwner == this && resourcesActive_) {
        // A repeated start must not turn a live session into ERROR: stop() and
        // the destructor rely on the active-resource state to tear it down.
        errors_.emplace_back("mspti: start called while this session is already active");
        return;
      }
      errors_.emplace_back("mspti: previous session has not finished processing its trace");
      status_ = libkineto::TraceStatus::ERROR;
      return;
    }
    g_sessionOwner = this;
    g_corrCounter = kFirstCorrelationId;
    g_memoryDeviceIds = std::move(deviceIds);
    g_acceptRecords = false; // Reserve first; callbacks are enabled below.
    g_sessionActive = false;
    device_ = 0;
    hasDevice_ = false;
    lanes_.clear();
    releaseRetainedRecordsLocked();
    g_maxDeviceBufferBytes = parseDeviceBufferBytes();
    g_warnedDeviceBufferCap = false;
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
    status_ = libkineto::TraceStatus::ERROR;
    return;
  }
  if (!at_npu::native::MsptiActivityRegisterCallbacks(bufferRequested, bufferCompleted)) {
    if (subscriber != nullptr) {
      at_npu::native::MsptiUnsubscribe(subscriber);
    }
    abandonStart();
    errors_.emplace_back("msptiActivityRegisterCallbacks failed");
    status_ = libkineto::TraceStatus::ERROR;
    return;
  }
  g_subscriber = subscriber;
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_acceptRecords = true;
  }
  resourcesActive_ = true;
  // Teardown remains possible if enabling activities fails partway
  // through start().
  status_ = libkineto::TraceStatus::RECORDING;
  // Enable first to capture setup costs of the other activity kinds.
  overheadEnabled_ = at_npu::native::IsSupportMsptiOverhead() &&
      at_npu::native::MsptiActivityEnable(MSPTI_ACTIVITY_KIND_OVERHEAD) == MSPTI_SUCCESS;
  for (auto k : computeEnabledKinds(activities_)) {
    const auto result = at_npu::native::MsptiActivityEnable(k);
    if (result == MSPTI_SUCCESS) {
      if (k == MSPTI_ACTIVITY_KIND_MARKER) {
        mstxCallback_ = registerMstxOnlyCallback({at::RecordScope::USER_SCOPE}, /*mspti=*/true);
      }
      continue;
    }
    std::string message = "msptiActivityEnable failed for kind " + std::to_string(static_cast<int>(k)) +
        ", msptiResult=" + std::to_string(static_cast<int>(result));
    if (result == MSPTI_ERROR_WITHOUT_LD_PRELOAD) {
      if (k == MSPTI_ACTIVITY_KIND_MEMCPY || k == MSPTI_ACTIVITY_KIND_MEMSET) {
        message += ". Native memory reporting requires a detected CANN runtime version >= 9.2";
      }
      message +=
          ". MSPTI_ERROR_WITHOUT_LD_PRELOAD: run the following command before restarting the process:\n"
          "export LD_PRELOAD=\"$ASCEND_HOME_PATH/lib64/libmspti.so${LD_PRELOAD:+:$LD_PRELOAD}\"\n";
    }
    ASCEND_LOGW("%s", message.c_str());
    errors_.emplace_back(std::move(message));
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
  if (!resourcesActive_) {
    // start() can fail before a subscriber/session is installed.
    if (status_ != libkineto::TraceStatus::ERROR) {
      status_ = libkineto::TraceStatus::PROCESSING;
    }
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

  if (mstxCallback_ != 0) {
    at::removeCallback(mstxCallback_);
    mstxCallback_ = 0;
  }
  if (overheadEnabled_) {
    at_npu::native::MsptiActivityDisable(MSPTI_ACTIVITY_KIND_OVERHEAD);
    overheadEnabled_ = false;
  }
  for (auto k : computeEnabledKinds(activities_)) {
    const auto result = at_npu::native::MsptiActivityDisable(k);
    if (result != MSPTI_SUCCESS) {
      ASCEND_LOGW(
          "msptiActivityDisable failed for kind %d, msptiResult=%d", static_cast<int>(k), static_cast<int>(result));
    }
  }
  if (g_subscriber != nullptr) {
    at_npu::native::MsptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
  }
  // Flush after unsubscribe so the last device records are available.
  // If this fails, report the possible loss before closing the receive gate.
  if (!at_npu::native::MsptiActivityFlushAll(1)) {
    ASCEND_LOGW("mspti: final activity flush failed; trace may be incomplete");
  }
  // The final flush has completed. Keep ownership until processTrace() or
  // destruction, but reject any subsequent MSPTI callbacks.
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_sessionOwner == this) {
      g_acceptRecords = false;
    }
  }
  resourcesActive_ = false;
  if (status_ != libkineto::TraceStatus::ERROR) {
    status_ = libkineto::TraceStatus::PROCESSING;
  }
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
    if (token != 0 && !wouldExceedDeviceBufferCap(sizeof(std::pair<const uint64_t, uint64_t>))) {
      g_cpuIdByToken.emplace(token, id);
      g_retainedBytes += sizeof(std::pair<const uint64_t, uint64_t>);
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
  processTraceImpl(logger, {}, 0, 0);
}

void MsptiActivityProfiler::processTrace(
    libkineto::ActivityLogger& logger,
    libkineto::getLinkedActivityCallback getLinkedActivity,
    int64_t startTime,
    int64_t endTime) {
  processTraceImpl(logger, std::move(getLinkedActivity), startTime, endTime);
}

void MsptiActivityProfiler::processTraceImpl(
    libkineto::ActivityLogger& logger,
    libkineto::getLinkedActivityCallback getLinkedActivity,
    int64_t startTime,
    int64_t endTime) {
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
  bool hasOverhead = false;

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
    act.id = e.correlation;
    act.device = static_cast<int32_t>(e.device);
    act.resource = static_cast<int32_t>(e.resource);

    // Only link kernels to CPU ops. ACL API and memory activities may
    // reuse a previous kernel's correlation ID, causing incorrect links.
    if (e.atype == libkineto::ActivityType::CONCURRENT_KERNEL && getLinkedActivity && e.msptiCorrelation != 0) {
      const auto token = g_externalByCorrelation.find(e.msptiCorrelation);
      if (token != g_externalByCorrelation.end() && token->second != 0) {
        const auto cpuId = g_cpuIdByToken.find(token->second);
        if (cpuId != g_cpuIdByToken.end() && cpuId->second != 0) {
          act.linked = getLinkedActivity(static_cast<int32_t>(cpuId->second));
          if (act.linked != nullptr) {
            ++linked;
          }
        }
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
    } else if (e.atype == libkineto::ActivityType::OVERHEAD) {
      hasOverhead = true;
    } else if (e.atype == libkineto::ActivityType::PRIVATEUSE1_RUNTIME) {
      lanes_.emplace(e.device, e.resource);
      act.addMetadata("correlation", e.msptiCorrelation);
    } else if (e.atype == libkineto::ActivityType::GPU_MEMCPY || e.atype == libkineto::ActivityType::GPU_MEMSET) {
      act.addMetadata("correlation", e.msptiCorrelation);
      act.addMetadata("bytes", e.bytes);
      act.addMetadata("isAsync", e.isAsync);
      if (e.streamId != MSPTI_INVALID_STREAM_ID) {
        act.addMetadata("streamId", e.streamId);
      }
      if (e.atype == libkineto::ActivityType::GPU_MEMSET) {
        act.addMetadata("value", e.memsetValue);
      }
    }
    act.log(logger);
    ++emitted;
  }
  logMarkers(*this, logger, startTime, endTime, emitted, dropped);

  // lanes_ is sorted by PID, then TID. Kineto gets the first NPU via getDeviceInfo().
  int64_t previous = -1;
  int64_t lastNpu = device_;
  for (const auto& lane : lanes_) {
    const auto pid = lane.first;
    if (pid == previous) {
      continue;
    }
    previous = pid;
    if (pid >= kMstxPidOffset) {
      const auto name =
          pid >= kCannPidOffset ? "CANN" : libkineto::processName(static_cast<int32_t>(pid - kMstxPidOffset));
      logger.handleDeviceInfo({pid, pid, name, "CPU"}, startTime);
    } else {
      lastNpu = pid;
      if (pid != device_) {
        logger.handleDeviceInfo(npuDeviceInfo(pid), startTime);
      }
    }
  }
  if (hasOverhead) {
    // The in-memory export path does not retain handleOverheadInfo metadata.
    logger.handleDeviceInfo({-1, kNpuSortIndex + lastNpu + 1, "MSPTI Overhead", ""}, startTime);
    logger.handleResourceInfo({0, 0, -1, "Overhead"}, startTime);
  }
  // Kineto has consumed the parsed records. The device and stream lanes are
  // cached in the session, so the next metadata queries need no g_events.
  // A callback that arrives after this point cannot repopulate the globals.
  g_acceptRecords = false;
  g_sessionOwner = nullptr;
  releaseRetainedRecordsLocked();
  ASCEND_LOGI(
      "mspti: emitted %zu activities, %zu linked to CPU operations "
      "(%zu outside capture window)",
      emitted,
      linked,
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
  std::lock_guard<std::mutex> lk(g_mtx);
  return std::make_unique<libkineto::DeviceInfo>(npuDeviceInfo(device_));
}

void MsptiActivityProfiler::noteDeviceAndLane(int64_t device, int64_t resource) {
  if (!hasDevice_ && device < kMstxPidOffset) {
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
    if (device >= kMstxPidOffset) {
      out.push_back(libkineto::ResourceInfo{resource, resource, device, "Thread " + std::to_string(resource)});
      continue;
    }
    const std::string name =
        resource == kNoStreamLane ? "NPU memory (no stream)" : "Stream " + std::to_string(resource);
    out.push_back(libkineto::ResourceInfo{resource, resource, device, name});
  }
  return out;
}

std::unique_ptr<libkineto::CpuTraceBuffer> MsptiActivityProfiler::getTraceBuffer() {
  return nullptr;
}

} // namespace profiler
} // namespace torch_npu
