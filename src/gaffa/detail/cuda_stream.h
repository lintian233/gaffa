#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace gaffa::detail {

// Uses the driver API so this check also works with CUDA runtimes older
// than the introduction of cudaStreamGetDevice.
inline bool stream_matches_current_context(cudaStream_t stream) {
  if (stream == nullptr) return true;
  CUcontext current = nullptr;
  CUcontext owner = nullptr;
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS &&
         cuStreamGetCtx(stream, &owner) == CUDA_SUCCESS &&
         current != nullptr && current == owner;
}

}  // namespace gaffa::detail
