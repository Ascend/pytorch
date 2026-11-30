// Copyright (c) 2026 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/profiler/aclprof_activity_profiler.h"

#include "libkineto.h"
#include <filesystem>
#include <nlohmann/json.hpp>
#include "torch_npu/csrc/profiler/profiler_api.h"
#include "torch_npu/csrc/profiler/profiler_callbacks.h"
#include "torch_npu/csrc/profiler/profiler_mgr.h"
#include <c10/util/Exception.h>

namespace torch_npu {
namespace profiler {

AclprofActivityProfiler::AclprofActivityProfiler(std::set<libkineto::ActivityType>) {}

void AclprofActivityProfiler::reportFailure(const char* stage, const char* reason) noexcept {
  status_ = libkineto::TraceStatus::ERROR;
  try {
    errors_.emplace_back(std::string("ACLprof ") + stage + " failed: " + reason);
    TORCH_WARN(errors_.back());
  } catch (...) {
    // A warning handler must not interrupt the Kineto transition.
  }
}

void AclprofActivityProfiler::finish(bool complete) noexcept {
  using python_tracer::Command;
  auto* mgr = ProfilerMgr::GetInstance();
  auto attempt = [&](const char* stage, auto action) {
    try {
      action();
    } catch (const std::exception& error) {
      reportFailure(stage, error.what());
    } catch (...) {
      reportFailure(stage, "unknown error");
    }
  };
  if (opCallback_ != 0) {
    attempt("remove operator callback", [&] {
      TORCH_CHECK(callbackThread_ == std::this_thread::get_id(), "ACLprof operator callback belongs to another thread");
      at::removeCallback(opCallback_);
      opCallback_ = 0;
    });
  }
  if (ownsPython_) {
    attempt("stop Python tracer", [] { python_tracer::call(Command::kStop); });
    attempt("clear Python tracer", [] { python_tracer::call(Command::kClear); });
    ownsPython_ = false;
  }
  if (ownsGc_) {
    attempt("stop GC callback", [] {
      TORCH_CHECK(python_tracer::call(Command::kStopGC), "ACLprof GC callback is unavailable");
    });
    ownsGc_ = false;
  }
  attempt("finish CANN capture", [&] {
    mgr->FinishAclprof(this, &ownsNative_, complete && status_ != libkineto::TraceStatus::ERROR);
  });
}

AclprofActivityProfiler::~AclprofActivityProfiler() {
  // Failed CANN teardown has no general retry guarantee. Leave it to explicit cleanup.
  if (ownsNative_ && status_ != libkineto::TraceStatus::ERROR) {
    finish();
  }
}

void AclprofActivityProfiler::configure(const libkineto::Config& config) {
  TORCH_CHECK(!ownsNative_, "ACLprof session already owns native resources");
  const auto json = nlohmann::json::parse(config.getCustomConfig());
  NpuTraceConfig trace{};
  trace.trace_level = json.value("profiler_level", std::string("Level0"));
  trace.metrics = json.value("aic_metrics", std::string("ACL_AICORE_NONE"));
  trace.npu_memory = json.value("profile_memory", false);
  trace.record_shapes = json.value("record_shapes", false);
  profileMemory_ = trace.npu_memory;
  recordShapes_ = trace.record_shapes;
  withStack_ = json.value("with_stack", false);
  recordGc_ = json.value("record_python_gc_info", false);
  trace.l2_cache = json.value("l2_cache", false);
  trace.msprof_tx = json.value("mstx", false);
  TORCH_CHECK(!json.value("record_op_args", false), "ACLprof native capture does not collect operator arguments");
  trace.op_attr = json.value("op_attr", false);
  trace.mstx_domain_include = json.value("mstx_domain_include", std::vector<std::string>{});
  trace.mstx_domain_exclude = json.value("mstx_domain_exclude", std::vector<std::string>{});
  trace.host_sys = json.value("host_sys", std::vector<std::string>{});
  trace.sys_io = json.value("sys_io", false);
  trace.sys_interconnection = json.value("sys_interconnection", false);
  auto path = json.value("output_path", std::string{});
  try {
    if (path.empty()) {
      path = std::filesystem::current_path().string();
      TORCH_WARN("ACLprof output_path is missing; writing native capture to the current directory");
    }
    ProfilerMgr::GetInstance()->PrepareAclprof(
        this,
        path,
        json.value("worker_name", std::string{}),
        json.value("handler_id", std::string{}),
        config.requestTraceID(),
        trace,
        &ownsNative_);
  } catch (const std::exception& error) {
    reportFailure("prepare", error.what());
    if (ownsNative_) {
      finish();
    }
  }
}

void AclprofActivityProfiler::start() {
  using python_tracer::Command;
  if (status_ == libkineto::TraceStatus::ERROR) {
    return;
  }
  try {
    TORCH_CHECK(ownsNative_, "ACLprof session is not prepared");
    const auto frameworkPath = ProfilerMgr::GetInstance()->StartAclprof(this, profileMemory_);
    callbackThread_ = std::this_thread::get_id();
    opCallback_ = registerFrameworkOpCallback(recordShapes_);
    if (recordGc_) {
      ownsGc_ = python_tracer::call(Command::kStartGC, frameworkPath);
      TORCH_CHECK(ownsGc_, "ACLprof GC callback is unavailable");
    }
    if (withStack_) {
      ownsPython_ = python_tracer::call(Command::kStartAll);
    }
    status_ = libkineto::TraceStatus::RECORDING;
  } catch (const std::exception& error) {
    reportFailure("start", error.what());
    if (ownsNative_) {
      finish();
    }
  }
}

void AclprofActivityProfiler::stop() {
  if (status_ == libkineto::TraceStatus::ERROR) {
    return;
  }
  if (ownsNative_) {
    finish(status_ == libkineto::TraceStatus::RECORDING);
  }
  if (status_ != libkineto::TraceStatus::ERROR) {
    status_ = libkineto::TraceStatus::PROCESSING;
  }
}

std::vector<std::string> AclprofActivityProfiler::errors() {
  return errors_;
}

void AclprofActivityProfiler::processTrace(libkineto::ActivityLogger&) {
  // Native device records are written by ACLprof; no Kineto events are materialized.
}

void AclprofActivityProfiler::processTrace(
    libkineto::ActivityLogger& logger,
    libkineto::getLinkedActivityCallback,
    int64_t,
    int64_t) {
  processTrace(logger);
}

std::unique_ptr<libkineto::DeviceInfo> AclprofActivityProfiler::getDeviceInfo() {
  return nullptr;
}

std::vector<libkineto::ResourceInfo> AclprofActivityProfiler::getResourceInfos() {
  return {};
}

std::unique_ptr<libkineto::CpuTraceBuffer> AclprofActivityProfiler::getTraceBuffer() {
  return nullptr;
}

} // namespace profiler
} // namespace torch_npu
