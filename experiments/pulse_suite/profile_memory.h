#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace gaffa_benchmark::suite {

struct HostMemory {
  std::size_t rss = 0;
  std::size_t peak = 0;
};

inline HostMemory host_memory() {
  std::ifstream source("/proc/self/status");
  HostMemory result;
  for (std::string line; std::getline(source, line);) {
    if (line.starts_with("VmRSS:")) result.rss = 1024 * std::stoull(line.substr(6));
    if (line.starts_with("VmHWM:")) result.peak = 1024 * std::stoull(line.substr(6));
    if (result.rss && result.peak) return result;
  }
  throw std::runtime_error("cannot read Linux process RSS and peak RSS");
}

inline void reset_host_peak() {
  std::ofstream reset("/proc/self/clear_refs");
  reset.exceptions(std::ios::failbit | std::ios::badbit);
  // Linux selector 5 resets the resident high-water mark to current RSS.
  reset << "5\n";
  reset.close();
}

// Sample whole-device usage on a dedicated GPU, including transient growth
// between host calls. Boundary readings supplement the periodic samples.
class DeviceMemoryPeak {
 public:
  explicit DeviceMemoryPeak(int device)
      : worker_([this, device](std::stop_token stop) {
          auto status = cudaSetDevice(device);
          if (status != cudaSuccess) {
            std::lock_guard lock(mutex_);
            status_ = status;
            return;
          }
          while (!stop.stop_requested()) {
            {
              std::lock_guard lock(mutex_);
              sample_locked();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
        }) {}

  std::size_t current(bool reset = false) {
    std::lock_guard lock(mutex_);
    sample_locked();
    check_status();
    if (reset) peak_ = current_;
    return current_;
  }

  std::size_t peak() {
    std::lock_guard lock(mutex_);
    sample_locked();
    check_status();
    return peak_;
  }

 private:
  void sample_locked() {
    if (status_ != cudaSuccess) return;
    std::size_t free = 0, total = 0;
    status_ = cudaMemGetInfo(&free, &total);
    if (status_ == cudaSuccess) {
      current_ = total - free;
      peak_ = std::max(peak_, current_);
    }
  }

  void check_status() {
    if (status_ != cudaSuccess) {
      throw std::runtime_error(std::string("CUDA memory probe: ") + cudaGetErrorString(status_));
    }
  }

  std::mutex mutex_;
  std::size_t current_ = 0;
  std::size_t peak_ = 0;
  cudaError_t status_ = cudaSuccess;
  std::jthread worker_;
};

}  // namespace gaffa_benchmark::suite
