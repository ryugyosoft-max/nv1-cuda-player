// NV1 voice kernel (same as nv1cuda.py). Compiled to PTX by build.rs.

__device__ __forceinline__ double vib_c(double x, double d, double w) {
    // integral of sin(w (t-d)) for t in [d, x]  (0 before the delay)
    if (w <= 0.0 || x <= d) return 0.0;
    return (1.0 - cos(w * (x - d))) / w;
}

extern "C" __global__
void nv1_voices(const short* __restrict__ wt,          // all samples, int16, VRAM
                const long long* __restrict__ vstart,   // prefix sum of frames per voice (nv+1)
                const int nvoices,
                const long long* __restrict__ vparam_i, // out_start, wt_off, ln, ls, ll, n_on, seg0, nseg
                const float* __restrict__ vparam_f,     // att, dec, sus_db, rel, looped, drum,
                                                        // vib_w, vib_d, trem_depth, trem_w, fade_start
                const int* __restrict__ seg_i0,
                const double* __restrict__ seg_pos0,
                const double* __restrict__ seg_inc,
                const float* __restrict__ seg_k,        // vibrato depth (relative pitch, per segment)
                const float* __restrict__ seg_gl,
                const float* __restrict__ seg_gr,
                const long long total,
                const long long out_len,
                float* __restrict__ out)                // interleaved stereo
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    int lo = 0, hi = nvoices - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (vstart[mid] <= gid) lo = mid; else hi = mid - 1;
    }
    const int v = lo;
    const long long i = gid - vstart[v];
    const long long n_total = vstart[v + 1] - vstart[v];
    const long long* P = vparam_i + 8LL * v;
    const float* F = vparam_f + 11LL * v;
    const long long o = P[0] + i;
    if (o >= out_len) return;

    int a = (int)P[6], b = (int)P[6] + (int)P[7] - 1;
    while (a < b) {
        int m = (a + b + 1) >> 1;
        if (seg_i0[m] <= i) a = m; else b = m - 1;
    }
    const double w = F[6], d = F[7];
    double pos = seg_pos0[a] + seg_inc[a] * ((double)(i - seg_i0[a])
                 + (double)seg_k[a] * (vib_c((double)i, d, w) - vib_c((double)seg_i0[a], d, w)));
    const long long ln = P[2], ls = P[3], ll = P[4];
    if (F[4] > 0.5f) {
        if (pos >= (double)(ls + ll)) pos = ls + fmod(pos - ls, (double)ll);
    } else if (pos >= (double)ln) return;
    if (pos < 0.0) pos = 0.0;
    long long ip = (long long)pos;
    float fr = (float)(pos - ip);
    const short* x = wt + P[1];
    float y0 = x[ip] * (1.0f / 32768.0f);
    long long i1 = ip + 1;
    if (F[4] > 0.5f && i1 >= ls + ll) i1 = ls;  // interpolate across the loop seam
    float y1 = (i1 < ln) ? x[i1] * (1.0f / 32768.0f) : 0.0f;
    float sig = y0 * (1.0f - fr) + y1 * fr;

    const float att = F[0], dec = F[1], sus_db = F[2], rel = F[3];
    const long long n_on = P[5];
    auto env_at = [&](float t) -> float {
        if (t < att) return t / att;
        float db = fmaxf(sus_db, (t - att) / dec * sus_db);
        return powf(10.0f, db / 20.0f);
    };
    float amp;
    if (F[5] < 0.5f && i >= n_on) {
        float lvl = n_on > 0 ? env_at((float)(n_on - 1)) : 0.0f;
        amp = lvl * powf(10.0f, (-100.0f * (float)(i - n_on) / rel) / 20.0f);
    } else {
        amp = env_at((float)i);
    }
    if (F[8] > 0.0f)  // tremolo (LFO2)
        amp *= 1.0f - F[8] * (0.5f - 0.5f * cosf(F[9] * (float)i));
    if (F[10] >= 0.0f && (float)i >= F[10])  // stolen voice: short fade-out
        amp *= (float)(n_total - i) / fmaxf(1.0f, (float)n_total - F[10]);
    float g = sig * amp;
    atomicAdd(&out[2 * o],     g * seg_gl[a]);
    atomicAdd(&out[2 * o + 1], g * seg_gr[a]);
}

// ---------------------------------------------------------------------------
// Real-time block kernel: renders one audio block (nframes) for every sounding
// voice. Voice state (age, sample position, release point, fades) lives on the
// host and is advanced block by block, like a hardware synth's channel state.
//   I[7*v]  : a0 (age at block start, may be <0 = starts inside block), wt_off,
//             ln, ls, ll, rel_age (-1 = key still held), end_age (exclusive)
//   D[2*v]  : pos at max(a0,0), phase increment (samples / frame)
//   F[17*v] : k(vib), w, d, att, dec, sus_db, rel, looped, trem_depth, trem_w,
//             fade_start, fade_len, fadein_start, gl, gr, reverb send, chorus send
//   out     : 6 floats / frame = dry L R, reverb bus L R, chorus bus L R
extern "C" __global__
void nv1_rt(const short* __restrict__ wt, const int nvoices, const int nframes,
            const long long* __restrict__ I, const double* __restrict__ D,
            const float* __restrict__ F, float* __restrict__ out)
{
    long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long)nvoices * nframes) return;
    const int v = (int)(gid / nframes), f = (int)(gid % nframes);
    const long long* P = I + 7LL * v;
    const float* G = F + 17LL * v;
    const long long a0 = P[0], age = a0 + f;
    if (age < 0 || age >= P[6]) return;
    const long long as = a0 > 0 ? a0 : 0;
    const double w = G[1], d = G[2];
    double pos = D[2 * v] + D[2 * v + 1] * ((double)(age - as)
                 + (double)G[0] * (vib_c((double)age, d, w) - vib_c((double)as, d, w)));
    const long long ln = P[2], ls = P[3], ll = P[4];
    if (G[7] > 0.5f) {
        if (pos >= (double)(ls + ll)) pos = ls + fmod(pos - ls, (double)ll);
    } else if (pos >= (double)ln) return;
    if (pos < 0.0) pos = 0.0;
    long long ip = (long long)pos;
    float fr = (float)(pos - ip);
    const short* x = wt + P[1];
    float y0 = x[ip] * (1.0f / 32768.0f);
    long long i1 = ip + 1;
    if (G[7] > 0.5f && i1 >= ls + ll) i1 = ls;  // interpolate across the loop seam
    float y1 = (i1 < ln) ? x[i1] * (1.0f / 32768.0f) : 0.0f;
    float sig = y0 * (1.0f - fr) + y1 * fr;

    const float att = G[3], dec = G[4], sus_db = G[5], rel = G[6];
    auto env_at = [&](float t) -> float {
        if (t < att) return t / att;
        float db = fmaxf(sus_db, (t - att) / dec * sus_db);
        return powf(10.0f, db / 20.0f);
    };
    const long long ra = P[5];
    float amp;
    if (ra >= 0 && age >= ra) {
        float lvl = ra > 0 ? env_at((float)(ra - 1)) : 0.0f;
        amp = lvl * powf(10.0f, (-100.0f * (float)(age - ra) / rel) / 20.0f);
    } else {
        amp = env_at((float)age);
    }
    if (G[8] > 0.0f) amp *= 1.0f - G[8] * (0.5f - 0.5f * cosf(G[9] * (float)age));
    if (G[10] >= 0.0f && (float)age >= G[10]) amp *= fmaxf(0.0f, 1.0f - ((float)age - G[10]) / G[11]);
    if (G[12] >= 0.0f) amp *= fminf(1.0f, ((float)age - G[12]) / 220.0f);
    const float l = sig * amp * G[13], r = sig * amp * G[14];
    float* o = out + 6LL * f;
    atomicAdd(&o[0], l);
    atomicAdd(&o[1], r);
    if (G[15] > 0.0f) { atomicAdd(&o[2], l * G[15]); atomicAdd(&o[3], r * G[15]); }
    if (G[16] > 0.0f) { atomicAdd(&o[4], l * G[16]); atomicAdd(&o[5], r * G[16]); }
}
