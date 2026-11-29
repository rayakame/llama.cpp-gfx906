#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

// input state read from cache rows instead of the gathered src[5]: sequence s reads row rows[s] of data
struct ggml_cuda_gated_delta_net_state_rows {
    const float *   data;
    const int32_t * rows;
};

// fused q/k L2 norm + scale inside gated_delta_net (RMS_NORM(eps) + SCALE(scale) on raw q and k)
struct ggml_cuda_gated_delta_net_qk_l2 {
    const ggml_tensor * src_q;
    const ggml_tensor * src_k;
    float               q_eps;
    float               q_scale;
    float               k_eps;
    float               k_scale;
};

bool ggml_cuda_gdn_colthread_can_run(const ggml_tensor * dst, const ggml_tensor * src_q, const ggml_tensor * src_k,
                                     const void * state_data);

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                  const ggml_cuda_gated_delta_net_state_rows * state_rows = nullptr,
                                  const ggml_cuda_gated_delta_net_qk_l2 * qk_l2 = nullptr);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache,
                                              const ggml_cuda_gated_delta_net_state_rows * state_rows = nullptr,
                                              const ggml_cuda_gated_delta_net_qk_l2 * qk_l2 = nullptr);
