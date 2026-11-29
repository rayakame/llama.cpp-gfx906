#include "common.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// q8: optional buffer for a q8_1 copy of the result (layout 0: quantize_q8_1, 1+ds: quantize_mmq_q8_1); returns whether it was written
bool ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 void * q8 = nullptr, int q8_layout = 0, int64_t q8_ne0 = 0, int64_t q8_ne1 = 0);

// add -> rms_norm -> mul in one kernel: writes the sum to add and the normed product to mul_tensor (q8 as above)
bool ggml_cuda_op_add_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul_tensor,
                                     void * q8 = nullptr, int q8_layout = 0, int64_t q8_ne0 = 0, int64_t q8_ne1 = 0);

// rms_norm -> mul(w) -> mul(silu(z)) in one kernel for 128-element heads (q8 as above)
bool ggml_cuda_op_rms_norm_mul_silu_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul_w,
                                          ggml_tensor * silu, ggml_tensor * mul_gate,
                                          void * q8 = nullptr, int q8_layout = 0, int64_t q8_ne0 = 0, int64_t q8_ne1 = 0);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
