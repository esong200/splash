#include <metal_stdlib>
using namespace metal;

// Inspect exponent bits even under the compiler's fast-math assumptions.
inline bool nonfinite_half(half v) {
  return (as_type<ushort>(v) & 0x7c00u) == 0x7c00u;
}

// The ANE reads QSA operands as [outputs,hidden] and [hidden,tokens]. All
// dimensions and strides are whole 32-element tiles. A retired evaluation
// may still hold the surfaces: never touch them again after its deadline.
kernel void ane_qsa_input(device const bfloat *x [[buffer(0)]], device half *surface [[buffer(1)]],
                          device atomic_uint *status [[buffer(2)]], constant uint &stride [[buffer(3)]],
                          uint2 i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(status, memory_order_relaxed)) return;
  const half v = half(float(x[i.y * 2560 + i.x]));
  if (nonfinite_half(v)) atomic_store_explicit(status, 1u, memory_order_relaxed);
  surface[i.x * stride + i.y] = v;
}

template <typename T>
inline void qsa_pack_weights(device const T *w, device half *surface, device atomic_uint *status, uint i) {
  if (atomic_load_explicit(status, memory_order_relaxed)) return;
  const half v = half(float(w[i]));
  if (nonfinite_half(v)) atomic_store_explicit(status, 1u, memory_order_relaxed);
  surface[i] = v;
}
#define WEIGHT(name, type) kernel void name(device const type *w [[buffer(0)]], device half *s [[buffer(1)]], \
  device atomic_uint *status [[buffer(2)]], uint i [[thread_position_in_grid]]) { qsa_pack_weights(w,s,status,i); }
WEIGHT(ane_qsa_weight_f32, float)
WEIGHT(ane_qsa_weight_bf16, bfloat)

// Any nonfinite output routes the complete projection through the original
// Metal kernel. The indirect grid is consumed only after this pass ends.
kernel void ane_qsa_output(device const half *surface [[buffer(0)]], device float *out [[buffer(1)]],
                           device atomic_uint *status [[buffer(2)]], device atomic_uint *fallback [[buffer(3)]],
                           constant uint &stride [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(status, memory_order_relaxed)) return;
  const half v = surface[i.x * stride + i.y];
  if (nonfinite_half(v)) {
    atomic_store_explicit(status, 1u, memory_order_relaxed);
    atomic_store_explicit(fallback, atomic_load_explicit(fallback + 3, memory_order_relaxed), memory_order_relaxed);
  }
  out[i.y * 512 + i.x] = v;
}
