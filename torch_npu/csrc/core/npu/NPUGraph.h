#pragma once

#include <ATen/Tensor.h>
#include <ATen/core/ATen_fwd.h>
#include <c10/core/Device.h>
#include <c10/util/flat_hash_map.h>

#include <cstdint>
#include <stack>
#include <string_view>
#include <tuple>
#include <vector>
#include <functional>
#include <limits>

#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#include <acl/super_kernel.h>
#include "torch_npu/csrc/_compat/version.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/core/npu/interface/SkInterface.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/logging/LogContext.h"

namespace npu_logging {
class Logger;
}

inline std::shared_ptr<npu_logging::Logger>& GetNPUGraphLogger() {
  static std::shared_ptr<npu_logging::Logger> logger = npu_logging::logging().getLogger("torch_npu.npugraph");
  return logger;
}

#define NPUGRAPH_LOGD(format, ...)                              \
  do {                                                          \
    TORCH_NPU_LOGD(GetNPUGraphLogger(), format, ##__VA_ARGS__); \
  } while (0);

#define NPUGRAPH_LOGI(format, ...)                              \
  do {                                                          \
    TORCH_NPU_LOGI(GetNPUGraphLogger(), format, ##__VA_ARGS__); \
  } while (0);

#define NPUGRAPH_LOGE(format, ...)                              \
  do {                                                          \
    TORCH_NPU_LOGE(GetNPUGraphLogger(), format, ##__VA_ARGS__); \
  } while (0);

namespace at {
struct Generator;
}

namespace at_npu {
struct NPUGeneratorImpl;
struct NPUGeneratorState;
} // namespace at_npu
namespace c10_npu {
// Standalone way to get a unique mempool id usable as a pool=... argument
// to NPUGraph::capture_begin
TORCH_NPU_API MempoolId_t graph_pool_handle();

struct TORCH_NPU_API NPUTaskGroupHandle {
  aclrtTaskGrp task_group;
};

typedef TORCH_NPU_API void (*NPUCallbackFunc)(void* fnData);

TORCH_NPU_API void graph_task_group_begin(c10_npu::NPUStream stream);
TORCH_NPU_API NPUTaskGroupHandle graph_task_group_end(c10_npu::NPUStream stream);
TORCH_NPU_API void graph_task_update_begin(c10_npu::NPUStream stream, NPUTaskGroupHandle handle);
TORCH_NPU_API void graph_task_update_end(c10_npu::NPUStream stream);

// Core-side forwarder for the ACLGraph fia fast path. op_api:: kernels are
// declared OP_PLUGIN_HIDDEN, so their definitions must be resolved inside
// this so; the pybind11 binding in libtorch_npu_python.so calls this
// function instead of the hidden symbol (a hidden undefined reference there
// is silently mis-linked by mold into a branch to the so base address).
TORCH_NPU_API ::std::tuple<at::Tensor&, at::Tensor&> npu_fused_infer_attention_score_out_for_graph(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const c10::optional<at::Tensor>& pse_shift,
    const c10::optional<at::Tensor>& atten_mask,
    at::OptionalSymIntArrayRef actual_seq_lengths,
    at::OptionalSymIntArrayRef actual_seq_lengths_kv,
    const c10::optional<at::Tensor>& dequant_scale1,
    const c10::optional<at::Tensor>& quant_scale1,
    const c10::optional<at::Tensor>& dequant_scale2,
    const c10::optional<at::Tensor>& quant_scale2,
    const c10::optional<at::Tensor>& quant_offset2,
    const c10::optional<at::Tensor>& antiquant_scale,
    const c10::optional<at::Tensor>& antiquant_offset,
    const c10::optional<at::Tensor>& key_antiquant_scale,
    const c10::optional<at::Tensor>& key_antiquant_offset,
    const c10::optional<at::Tensor>& value_antiquant_scale,
    const c10::optional<at::Tensor>& value_antiquant_offset,
    const c10::optional<at::Tensor>& block_table,
    const c10::optional<at::Tensor>& query_padding_size,
    const c10::optional<at::Tensor>& kv_padding_size,
    const c10::optional<at::Tensor>& key_shared_prefix,
    const c10::optional<at::Tensor>& value_shared_prefix,
    at::OptionalSymIntArrayRef actual_shared_prefix_len,
    const c10::optional<at::Tensor>& query_rope,
    const c10::optional<at::Tensor>& key_rope,
    const c10::optional<at::Tensor>& key_rope_antiquant_scale,
    int64_t num_heads,
    double scale,
    int64_t pre_tokens,
    int64_t next_tokens,
    std::string_view input_layout,
    int64_t num_key_value_heads,
    int64_t sparse_mode,
    int64_t inner_precise,
    int64_t block_size,
    int64_t antiquant_mode,
    int64_t key_antiquant_mode,
    int64_t value_antiquant_mode,
    bool softmax_lse_flag,
    const c10::optional<at::Tensor>& workspace,
    at::Tensor& attention_out,
    at::Tensor& softmax_lse);
TORCH_NPU_API void super_kernel_scope_begin(const char* scope_name);
TORCH_NPU_API void super_kernel_scope_end(const char* scope_name);

TORCH_NPU_API void launch_callback(c10_npu::NPUStream stream, NPUCallbackFunc func, void* fnData);
TORCH_NPU_API void launch_host_func(c10_npu::NPUStream stream, NPUCallbackFunc func, void* fnData);

// Save/print tensor helper stream of the conditional body being captured; nullopt elsewhere.
TORCH_NPU_API std::optional<NPUStream> currentConditionalSaveStream();
TORCH_NPU_API void subscribe_report(uint64_t threadId, c10_npu::NPUStream stream);
TORCH_NPU_API void unsubscribe_report(uint64_t threadId, c10_npu::NPUStream stream);

struct TORCH_NPU_API NPUGraph {
  NPUGraph();
  ~NPUGraph();
  NPUGraph(const NPUGraph&) = delete;
  NPUGraph& operator=(const NPUGraph&) = delete;
  NPUGraph(NPUGraph&&) = delete;
  NPUGraph& operator=(NPUGraph&&) = delete;

  static NPUGraph* get_currently_capturing_graph();
  // Returns the currently capturing NPUGraph. Throws if it is owned by
  // torch.accelerator.Graph to prevent a potential use-after-free.
  static NPUGraph* get_currently_capturing_npu_graph();

  void register_generator_state(c10::intrusive_ptr<at_npu::NPUGeneratorState> state);
  void capture_begin(
      MempoolId_t pool = {0, 0},
      aclmdlRICaptureMode capture_mode = aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_GLOBAL,
      bool report_shape = true);
  void capture_end();
  void replay();
  void reset();
  MempoolId_t pool() const;
  MempoolId_t pool();
  bool has_graph_exec() const;
  // Returns the underlying aclmdlRI handle as an integer. The handle is valid
  // only after a successful capture_end() and before reset().
  uintptr_t raw_npu_graph_exec() const;
  std::optional<c10_npu::NPUStream> current_conditional_save_stream();
  void enable_debug_mode();
  void debug_dump(const std::string& debug_path);
  void super_kernel_optimize(const aclskOptions* options);
  void route_pool_to_innermost_capture(aclmdlRI child_model_ri = nullptr);
  void begin_capture_to_if_node(const at::Tensor& scalar_npu_pred_tensor);
  // COMPAT(>= 2.14): NPUGraph WHILE capture entry points.
#if TORCH_NPU_VERSION_GE(2, 14)
  void begin_capture_to_while_node(const at::Tensor& scalar_npu_pred_tensor);
  void set_conditional_handle_for_current_node(const at::Tensor& scalar_npu_pred_tensor);
#endif
  void end_capture_to_conditional_node();
  void set_conditional_handle(aclmdlRICondHandle handle, const at::Tensor& scalar_npu_pred_tensor);

 private:
  void begin_capture_to_conditional_node(const at::Tensor& pred, aclmdlRICondTaskType type);
  std::function<bool(aclrtStream)> create_allocate_filter() const;
  std::function<bool(aclrtStream)> create_child_allocate_filter(aclmdlRI child_model_ri) const;

 protected:
  aclmdlRI model_ri_ = nullptr;

  // Set to true in capture_end if NPU graph is captured succeeded
  bool has_graph_exec_ = false;

  // the ID assigned by NPU runtime during graph capture,
  // used to identify when a stream is participating in capture
  CaptureId_t capture_id_ = std::numeric_limits<CaptureId_t>::max();

  // uuid used to request a particular private mempool from NPUCachingAllocator.
  // By default, this will be set to {id_, 0}.
  //
  // If capture_begin is called with "pool=other_graph.pool()", this graph's
  // mempool_id_ will be set to the other graph's mempool_id_, and therefore
  // share a mempool with the other graph.
  //
  // If capture_begin is called with "pool=handle" where "handle" came from
  // graph_pool_handle(), it will share a mempool with any other captures that
  // used "pool=handle".
  //
  // Sharing a mempool across graphs saves memory, and it's safe if you
  // know you'll replay those graphs in the same order you captured them.
  MempoolId_t mempool_id_;

  // Stream on which capture began
  NPUStream capture_stream_;
  aclmdlRICaptureMode capture_mode_{};

  std::stack<NPUStreamGuard> conditional_node_streams_;
  std::stack<aclmdlRI> conditional_model_ri_stack_;
  // COMPAT(>= 2.14): Track the conditional handle for each active subgraph.
#if TORCH_NPU_VERSION_GE(2, 14)
  std::stack<aclmdlRICondHandle> conditional_node_handles_;
#endif

  // Raw aclrtStreams of conditional-node bodies: torch_npu creates them, so torch_npu destroys
  // them -- on reset(), on destruction, and on any path that unwinds out of a capture.
  // Mirrors OwnedCUDAStream of pytorch/pytorch#185836.
  struct OwnedNPUStream {
    aclrtStream stream = nullptr;
    OwnedNPUStream() = default;
    explicit OwnedNPUStream(aclrtStream s) : stream(s) {}
    ~OwnedNPUStream() {
      if (stream != nullptr) {
        NPU_CHECK_WARN(c10_npu::acl::AclrtDestroyStreamForce(stream));
      }
    }
    OwnedNPUStream(const OwnedNPUStream&) = delete;
    OwnedNPUStream& operator=(const OwnedNPUStream&) = delete;
    OwnedNPUStream(OwnedNPUStream&& other) noexcept : stream(other.stream) {
      other.stream = nullptr;
    }
    OwnedNPUStream& operator=(OwnedNPUStream&& other) noexcept {
      if (this != &other) {
        if (stream != nullptr) {
          NPU_CHECK_WARN(c10_npu::acl::AclrtDestroyStreamForce(stream));
        }
        stream = other.stream;
        other.stream = nullptr;
      }
      return *this;
    }
  };
  std::stack<OwnedNPUStream> conditional_node_raw_streams_;

  // One save-tensor helper stream per conditional body that saves a tensor, created on first
  // use and owned like the body stream above.
  std::stack<OwnedNPUStream> conditional_save_raw_streams_;

  // Device where capture occurred. Right now, for simplicity, we require all
  // ops in a capture to run on the same device, but this is a limitation of
  // NPUGraph, not NPU itself. We can straightforwardly modify NPUGraph to
  // support multi-device captures if needed.
  int capture_dev_;

  ska::flat_hash_map<c10::intrusive_ptr<at_npu::NPUGeneratorState>, uint64_t> captured_generator_states_;
};

} // namespace c10_npu
