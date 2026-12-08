#pragma once

#include "cstddef"
#include "cstdint"

namespace c10d {
namespace symmetric_memory {

enum class Phase : uint8_t { Put, Wait, Done };
struct PeerState {
  Phase phase;
  uint64_t started;
};

// Keep the device workspace layout behind the host launch interface.
// Launchers enqueue on the supplied stream and return the ACL submission error.
struct NPUSHMEMSignalKernels {
  size_t (*barrier_workspace_size)(int world_size);
  int32_t (*put_signal)(void* peer_signal_pad, uint64_t signal_index, uint64_t timeout_ms, void* stream);
  int32_t (*wait_signal)(void* local_signal_pad, uint64_t signal_index, uint64_t timeout_ms, void* stream);
  int32_t (*barrier)(
      void** signal_pads,
      void* peer_states,
      int channel,
      int rank,
      int world_size,
      uint64_t timeout_ms,
      void* stream);
};

extern const NPUSHMEMSignalKernels torch_npu_symm_signal_kernels;

} // namespace symmetric_memory
} // namespace c10d
