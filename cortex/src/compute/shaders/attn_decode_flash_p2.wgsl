// Flash-Decoding Pass 2: combine N_SPLITS = 32 partial online-softmax outputs
// into the final packed-f16 attention output [n_heads, head_dim/2].
// Dispatched as (n_heads, 1, 1) with @workgroup_size(128):
//   - Threads 0..31 load the 32 partial (m_s, l_s) pairs, find global max m,
//     compute normalized split weights `scale_s = exp(m_s - m_global) / total_l`.
//   - Threads 0..hd_half-1 sum `scale_s * partial_o[head, s, d_pair]` and pack f16.

struct Params {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scores_stride: u32,
    heads_per_kv: u32,
    kv_dim_half: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read>       partial_o:  array<f32>;
@group(0) @binding(1) var<storage, read>       partial_ml: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> output:     array<u32>;
@group(0) @binding(3) var<uniform>             params:     Params;

const N_SPLITS: u32 = 32u;

var<workgroup> sh_m: array<f32, 32>;
var<workgroup> sh_l: array<f32, 32>;
var<workgroup> sh_w: array<f32, 32>;

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.x;
    if (head >= params.n_heads) { return; }

    let tid = lid.x;
    let hd = params.head_dim;
    let hd_half = hd >> 1u;
    let head_ml_base = head * N_SPLITS;

    if (tid < N_SPLITS) {
        let ml = partial_ml[head_ml_base + tid];
        sh_m[tid] = ml.x;
        sh_l[tid] = ml.y;
    }
    workgroupBarrier();

    if (tid == 0u) {
        var m_max: f32 = -1.0e30;
        for (var s: u32 = 0u; s < N_SPLITS; s = s + 1u) {
            if (sh_l[s] > 0.0) {
                m_max = max(m_max, sh_m[s]);
            }
        }
        var total_l: f32 = 0.0;
        for (var s: u32 = 0u; s < N_SPLITS; s = s + 1u) {
            let ls = sh_l[s];
            if (ls > 0.0) {
                let f = exp(sh_m[s] - m_max);
                sh_w[s] = f;
                total_l += ls * f;
            } else {
                sh_w[s] = 0.0;
            }
        }
        let inv_l = select(0.0, 1.0 / total_l, total_l > 0.0);
        for (var s: u32 = 0u; s < N_SPLITS; s = s + 1u) {
            sh_w[s] *= inv_l;
        }
    }
    workgroupBarrier();

    if (tid < hd_half) {
        let d0 = tid << 1u;
        let d1 = d0 + 1u;
        var sum0: f32 = 0.0;
        var sum1: f32 = 0.0;
        for (var s: u32 = 0u; s < N_SPLITS; s = s + 1u) {
            let w = sh_w[s];
            if (w > 0.0) {
                let base = (head_ml_base + s) * hd;
                sum0 = fma(w, partial_o[base + d0], sum0);
                sum1 = fma(w, partial_o[base + d1], sum1);
            }
        }
        output[head * hd_half + tid] = pack2x16float(vec2<f32>(sum0, sum1));
    }
}
