#include "gpu.hpp"

#include "hosohoso/core/card_link.hpp"
#include "hosohoso/kernels/wait_abort.hpp"
#include "hosohoso/log.hpp"
#include "hosohoso/model/adapter.hpp"
#include "hosohoso/model/multi_gpu.hpp"
#include "hosohoso/platform/memory.hpp"
#include "hosohoso/platform/system.hpp"
#include "hosohoso/program/options.hpp"

#include <cstdio>
#include <cuda_runtime.h>
#include <string>

namespace hosohoso::program::cli {

std::optional<int> select_gpus(CommonOptions &o,
                               std::vector<GpuCard> &chosen_cards,
                               const model::ModelAdapter *adapter) {
  namespace bp = hosohoso::program;
  bp::GpuSpec spec;
  bp::GpuMode mode = bp::GpuMode::One;
  std::string gerr;
  if (!bp::parse_gpu_spec(o.gpu, spec, gerr) ||
      !bp::parse_gpu_mode(o.gpu_mode, mode, gerr)) {
    if (o.gpu_plan) {
      bp::GpuChoice bad;
      bad.error = gerr;
      std::printf("%s\n", bp::gpu_plan_json({}, bad).c_str());
    } else {
      hosohoso::log::error("hosohoso", "%s", gerr.c_str());
    }
    return 2;
  }
  bool known = false;
  const std::vector<bp::GpuCard> visible = bp::visible_gpus(known);
  bp::GpuChoice choice =
      bp::choose_gpus(spec, mode, o.gpu_share, visible, known);
  if (choice.error.empty() && adapter != nullptr)
    choice.error = bp::check_gpu_modes(choice, o.model_name,
                                       adapter->gpu_modes(), visible);
  if (o.gpu_plan) {
    std::string lossy;
    for (const auto &f : o.lossy)
      lossy += (lossy.empty() ? "" : ",") + f.flag;
    std::printf("%s\n",
                bp::gpu_plan_json(visible, choice, o.arch, o.quality_flags,
                                  o.quality_window, o.plan_spec, o.max_context,
                                  o.model_name, lossy, o.community_kv)
                    .c_str());
    return choice.error.empty() ? 0 : 2;
  }
  if (!choice.error.empty()) {
    hosohoso::log::error("hosohoso", "%s", choice.error.c_str());
    return 2;
  }
  for (const std::string &s : choice.notes)
    hosohoso::log::info("hosohoso", "%s", s.c_str());
  if (!choice.warning.empty())
    hosohoso::log::warn("hosohoso", "%s", choice.warning.c_str());
  bp::apply_gpus(visible, choice.cards);
  int seen = 0;
  if (cudaGetDeviceCount(&seen) != cudaSuccess ||
      seen < (int)choice.cards.size()) {
    hosohoso::log::error(
        "hosohoso", "gpu %s: CUDA sees %d of the %zu GPUs chosen",
        o.gpu.empty() ? "0" : o.gpu.c_str(), seen, choice.cards.size());
    return 2;
  }
  // the cards the load receives: with several, each one's free memory before
  // anything is loaded; the shares as given
  hosohoso::model::GpuCards &gc = o.gpus;
  gc = {};
  gc.mode = choice.mode;
  gc.given = choice.shares;
  gc.diag_cut = o.diag_gpu_cut;
  gc.diag_same = o.diag_gpu_same;
  for (size_t d = 0; d < choice.cards.size(); ++d) {
    const int i = choice.cards[d];
    hosohoso::model::GpuCards::Card c;
    c.device = (int)d;
    c.info = (size_t)i < visible.size() ? visible[(size_t)i] : bp::GpuCard{};
    c.index = i;
    c.label = bp::gpu_label(visible, i);
    if (choice.cards.size() > 1)
      c.free = hosohoso::core::card_free_bytes(
          (int)d); // (one card: no context made here)
    gc.cards.push_back(c);
    chosen_cards.push_back(c.info);
  }
  int drv = 0, rt = 0;
  (void)cudaDriverGetVersion(&drv);
  (void)cudaRuntimeGetVersion(&rt);
  hosohoso::log::info("hosohoso",
                      "system: %s, CUDA driver %d.%d / runtime %d.%d",
                      hosohoso::platform::host_os_name().c_str(), drv / 1000,
                      (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
  hosohoso::log::info("hosohoso", "%s",
                      hosohoso::model::gpu_start_line(gc).c_str());
  // An integrated GPU takes its memory from the system's: what the driver
  // reports for it, beside the RAM the host has and the reserve the planner
  // keeps clear of that report.
  for (size_t d = 0; d < gc.cards.size(); ++d) {
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, (int)d) !=
            cudaSuccess ||
        integrated == 0) {
      (void)cudaGetLastError();
      continue;
    }
    int prev = 0;
    (void)cudaGetDevice(&prev);
    size_t free_b = 0, total_b = 0;
    const bool read = cudaSetDevice((int)d) == cudaSuccess &&
                      cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    const std::string why = read ? "" : cudaGetErrorString(cudaGetLastError());
    (void)cudaSetDevice(prev);
    if (!read) {
      hosohoso::log::warn(
          "hosohoso",
          "gpu %zu is an integrated GPU and its memory is not readable: %s", d,
          why.c_str());
      continue;
    }
    hosohoso::log::info(
        "hosohoso",
        "gpu %zu is integrated: cudaMemGetInfo %llu MiB free of %llu MiB; host "
        "RAM %llu MiB available "
        "of %llu MiB; --vram-reserve-mib %d",
        d, (unsigned long long)(free_b >> 20),
        (unsigned long long)(total_b >> 20),
        (unsigned long long)(hosohoso::platform::available_memory() >> 20),
        (unsigned long long)(hosohoso::platform::total_physical_memory() >> 20),
        o.vram_reserve_mib);
  }
  // a split hands a window's activations from one card to the next and a peer
  // reads its experts device to device: both want peer access, which every pair
  // opts into once per process
  if (gc.cards.size() > 1) {
    int tried = 0;
    const int pairs =
        hosohoso::core::enable_peer_access((int)gc.cards.size(), tried);
    if (tried > 0)
      hosohoso::log::info("hosohoso",
                          "peer access: %d of %d ordered pairs enabled", pairs,
                          tried);
  }
  // Pre-allocate the 64-byte mapped wait-abort word on each chosen card before
  // model loading claims VRAM/pinned RAM. An opted-in model sets its stack
  // limit before the load measures VRAM (never raising above the driver
  // default).
  const size_t stack_bytes =
      adapter != nullptr ? adapter->kernel_stack_limit_bytes() : 0;
  bool stack_set = false;
  int prev = 0;
  const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
  if (!have_prev)
    (void)cudaGetLastError();
  for (const auto &c : gc.cards) {
    if (cudaSetDevice(c.device) != cudaSuccess) {
      (void)cudaGetLastError();
      continue;
    }
    (void)hosohoso::kernels::wait_abort_try_init();
    if (!stack_bytes)
      continue;
    size_t cur_limit = 0;
    if (cudaDeviceGetLimit(&cur_limit, cudaLimitStackSize) != cudaSuccess) {
      (void)cudaGetLastError();
      continue;
    }
    if (stack_bytes >= cur_limit)
      continue;
    if (const cudaError_t e =
            cudaDeviceSetLimit(cudaLimitStackSize, stack_bytes);
        e != cudaSuccess) {
      hosohoso::log::warn("hosohoso",
                          "gpu %d: stack limit %zu bytes refused: %s", c.device,
                          stack_bytes, cudaGetErrorString(e));
      (void)cudaGetLastError();
    } else {
      stack_set = true;
    }
  }
  if (have_prev)
    (void)cudaSetDevice(prev);
  if (stack_set)
    hosohoso::log::info("hosohoso", "gpu stack limit: %zu bytes a thread",
                        stack_bytes);
  return std::nullopt;
}

} // namespace hosohoso::program::cli
