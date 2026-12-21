/* SPDX-License-Identifier: Apache-2.0
 * Packed-real radix-2 DIT FFT source-filter DSP core for Tiny Voca (E04).
 * Supports both late STFT/iSTFT (`filter`) and compact cepstrum+STFT (`compact_filter`)
 * backends for 24 kHz audio (harmonic: window 512, hop=128; noise: window 256, hop=64).
 * `filter_pad` (1, 2 or 4) zero-pads each window to pad * window points (linear instead of circular
 * convolution inside the window, as torch.stft with n_fft > win_length); the `_mixed` variants add the
 * fixed per-speaker aperiodicity: pulse and aperiodic-noise spectra mixed bin by bin before the response.
 */
#include <math.h>
#include <stdint.h>

enum { MAX_FFT = 2048, ACOUSTIC_HOP = 256, RATE = 24000 };

typedef struct {
    int n, m, win, hop;
    uint16_t reverse[MAX_FFT / 2];
    float cosines[MAX_FFT / 2], sines[MAX_FFT / 2];
    float rotating_real[MAX_FFT / 2 + 1], rotating_imag[MAX_FFT / 2 + 1];
    float window[MAX_FFT], norm[MAX_FFT / 4], first_norm[MAX_FFT / 4];
} Plan;

typedef struct {
    float r[MAX_FFT / 2 + 1];
    float i[MAX_FFT / 2 + 1];
} Spectrum;

static Plan plans[2];
static float lifter[3][80];

static void plan_init(Plan *p, int n, int win, const float *window) {
    p->n = n;
    p->m = n / 2;
    p->win = win;
    p->hop = win / 4;
    const float tau = 6.2831853071795864769f;
    for (int k = 0; k < p->m; ++k) {
        int reversed = 0;
        for (int b = p->m, i = k; b > 1; b >>= 1, i >>= 1)
            reversed = 2 * reversed + (i & 1);
        p->reverse[k] = (uint16_t)reversed;
    }
    for (int half = 1; half < p->m; half *= 2) {
        for (int j = 0; j < half; ++j) {
            p->cosines[half - 1 + j] = cosf(-tau * j / (2 * half));
            p->sines[half - 1 + j] = sinf(-tau * j / (2 * half));
        }
    }
    for (int k = 0; k <= p->m; ++k) {
        p->rotating_real[k] = cosf(-tau * k / n);
        p->rotating_imag[k] = sinf(-tau * k / n);
    }
    /* The window sits centred in the n-point frame (torch.stft); its support, hence the overlap-add
     * normalisation, is that of the unpadded window. */
    const int margin = (n - win) / 2;
    for (int i = 0; i < n; ++i)
        p->window[i] = (i >= margin && i < margin + win) ? window[i - margin] : 0.0f;
    for (int i = 0; i < win / 4; ++i) {
        float weight = 0.0f;
        for (int j = i; j < 3 * win / 4; j += win / 4)
            weight += window[j] * window[j];
        p->first_norm[i] = 1.0f / weight;
        float last = window[i + 3 * win / 4];
        p->norm[i] = 1.0f / (weight + last * last);
    }
}

void initialize(int pad, const float *harmonic_window, const float *noise_window,
                const float *causal, const float *anti, const float *noise) {
    plan_init(&plans[0], 512 * pad, 512, harmonic_window);
    plan_init(&plans[1], 256 * pad, 256, noise_window);
    for (int i = 0; i < 80; ++i) lifter[0][i] = causal[i];
    for (int i = 0; i < 16; ++i) lifter[1][i] = anti[i];
    for (int i = 0; i < 32; ++i) lifter[2][i] = noise[i];
}

static void butterflies(const Plan *p, float *restrict r, float *restrict i) {
    for (int half = 1; half < p->m; half *= 2) {
        const float *cosine = p->cosines + half - 1;
        const float *sine = p->sines + half - 1;
        for (int block = 0; block < p->m; block += 2 * half) {
            for (int j = 0; j < half; ++j) {
                int a = block + j;
                int b = a + half;
                float tr = r[b] * cosine[j] - i[b] * sine[j];
                float ti = r[b] * sine[j] + i[b] * cosine[j];
                r[b] = r[a] - tr;
                i[b] = i[a] - ti;
                r[a] += tr;
                i[a] += ti;
            }
        }
    }
}

static void real_fft(const Plan *p, const float *signal, int start, int samples,
                     const float *window, Spectrum *out) {
    float r[MAX_FFT / 2], i[MAX_FFT / 2];
    if (start >= 0 && start + p->n <= samples) {
        for (int j = 0; j < p->m; ++j) {
            int a = 2 * p->reverse[j];
            r[j] = signal[start + a] * (window ? window[a] : 1.0f);
            i[j] = signal[start + a + 1] * (window ? window[a + 1] : 1.0f);
        }
    } else {
        for (int j = 0; j < p->m; ++j) {
            int a = 2 * p->reverse[j];
            int x = start + a;
            r[j] = (unsigned)x < (unsigned)samples ? signal[x] * (window ? window[a] : 1.0f) : 0.0f;
            i[j] = (unsigned)(x + 1) < (unsigned)samples ? signal[x + 1] * (window ? window[a + 1] : 1.0f) : 0.0f;
        }
    }
    butterflies(p, r, i);
    out->r[0] = r[0] + i[0];
    out->r[p->m] = r[0] - i[0];
    out->i[0] = out->i[p->m] = 0.0f;
    for (int k = 1; k < p->m; ++k) {
        float dr = r[k] - r[p->m - k];
        float di = i[k] + i[p->m - k];
        out->r[k] = 0.5f * (r[k] + r[p->m - k] + di * p->rotating_real[k] + dr * p->rotating_imag[k]);
        out->i[k] = 0.5f * (i[k] - i[p->m - k] - dr * p->rotating_real[k] + di * p->rotating_imag[k]);
    }
}

static void inverse_add(const Plan *p, const Spectrum *x, int start, int samples, float *out) {
    float r[MAX_FFT / 2], i[MAX_FFT / 2];
    for (int j = 0; j < p->m; ++j) {
        int k = p->reverse[j];
        int other = p->m - k;
        float dr = x->r[k] - x->r[other];
        float di = x->i[k] + x->i[other];
        r[j] = 0.5f * (x->r[k] + x->r[other] - di * p->rotating_real[k] + dr * p->rotating_imag[k]);
        i[j] = -0.5f * (x->i[k] - x->i[other] + dr * p->rotating_real[k] + di * p->rotating_imag[k]);
    }
    butterflies(p, r, i);
    const float scale = 1.0f / p->m;
    if (start >= 0 && start + p->n <= samples) {
        for (int j = 0; j < p->m; ++j) {
            out[start + 2 * j] += (r[j] * scale) * p->window[2 * j];
            out[start + 2 * j + 1] -= (i[j] * scale) * p->window[2 * j + 1];
        }
    } else {
        for (int j = 0; j < p->m; ++j) {
            int a = 2 * j;
            int dst = start + a;
            if ((unsigned)dst < (unsigned)samples)
                out[dst] += (r[j] * scale) * p->window[a];
            if ((unsigned)(dst + 1) < (unsigned)samples)
                out[dst + 1] -= (i[j] * scale) * p->window[a + 1];
        }
    }
}

static void multiply(const Plan *p, Spectrum *x, const float *real, const float *imag) {
    for (int k = 0; k <= p->m; ++k) {
        float r = x->r[k];
        float i = x->i[k];
        x->r[k] = r * real[k] - i * imag[k];
        x->i[k] = r * imag[k] + i * real[k];
    }
    x->i[0] = x->i[p->m] = 0.0f;
}

static void finish(const Plan *p, int samples, float *out) {
    const int hop = p->hop;
    for (int i = 0; i < hop && i < samples; ++i)
        out[i] *= p->first_norm[i];
    if (samples <= hop)
        return;
    const int end = (samples / hop) * hop;
    for (int offset = hop; offset < end; offset += hop) {
        for (int j = 0; j < hop; ++j)
            out[offset + j] *= p->norm[j];
    }
    for (int j = 0; j < samples - end; ++j)
        out[end + j] *= p->norm[j];
}

/* spectrum = pulse_gain * spectrum + aperiodic_gain * STFT(aperiodic), bin by bin. */
static void mix_aperiodic(const Plan *p, Spectrum *spectrum, const float *aperiodic, int start, int samples,
                          const float *pulse_gain, const float *aperiodic_gain) {
    Spectrum other;
    real_fft(p, aperiodic, start, samples, p->window, &other);
    for (int k = 0; k <= p->m; ++k) {
        spectrum->r[k] = spectrum->r[k] * pulse_gain[k] + other.r[k] * aperiodic_gain[k];
        spectrum->i[k] = spectrum->i[k] * pulse_gain[k] + other.i[k] * aperiodic_gain[k];
    }
}

static void filter_core(int branch, int samples, const float *source, const float *aperiodic,
                        const float *pulse_gain, const float *aperiodic_gain, const float *response_real,
                        const float *response_imag, float *out) {
    const Plan *p = &plans[branch];
    const int hop = p->hop;
    for (int k = 0; k < samples; ++k)
        out[k] = 0.0f;
    for (int frame = 0; frame * hop < samples + p->win / 2; ++frame) {
        int start = frame * hop - p->n / 2;
        Spectrum spectrum;
        real_fft(p, source, start, samples, p->window, &spectrum);
        if (aperiodic)
            mix_aperiodic(p, &spectrum, aperiodic, start, samples, pulse_gain, aperiodic_gain);
        multiply(p, &spectrum, response_real + frame * (p->m + 1), response_imag + frame * (p->m + 1));
        inverse_add(p, &spectrum, start, samples, out);
    }
    finish(p, samples, out);
}

void filter(int branch, int samples, const float *source, const float *response_real,
            const float *response_imag, float *out) {
    filter_core(branch, samples, source, 0, 0, 0, response_real, response_imag, out);
}

/* Harmonic branch with the per-speaker aperiodicity: gains are [bins] for the chosen voice. */
void filter_mixed(int samples, const float *source, const float *aperiodic, const float *pulse_gain,
                  const float *aperiodic_gain, const float *response_real, const float *response_imag, float *out) {
    filter_core(0, samples, source, aperiodic, pulse_gain, aperiodic_gain, response_real, response_imag, out);
}

static void cepstrum(const Plan *p, int branch, const float *here, const float *next,
                     Spectrum *response) {
    float coefficients[MAX_FFT] = {0};
    if (branch == 0) {
        for (int k = 0; k < 80; ++k)
            coefficients[k] = (0.5f * (here[k] + next[k])) * lifter[0][k];
        for (int k = 0; k < 16; ++k)
            coefficients[p->n - 1 - k] = (0.5f * (here[80 + k] + next[80 + k])) * lifter[1][k];
    } else {
        for (int k = 0; k < 32; ++k)
            coefficients[k] = here[k] * lifter[2][k];
    }
    real_fft(p, coefficients, 0, p->n, 0, response);
}

static void compact_core(int branch, int frames, const float *source, const float *aperiodic,
                         const float *pulse_gain, const float *aperiodic_gain, const float *head, float *out) {
    const Plan *p = &plans[branch];
    const int samples = frames * ACOUSTIC_HOP;
    const int hop = p->hop;
    const int steps = ACOUSTIC_HOP / hop;
    const int width = branch ? 36 : 98;
    const int split = width - steps;
    Spectrum response, phase;
    for (int k = 0; k < samples; ++k)
        out[k] = 0.0f;
    for (int frame = 0; frame * hop < samples + p->win / 2; ++frame) {
        const int sub = frame < frames * steps ? frame : frames * steps - 1;
        const int t = sub / steps;
        const float *here = head + t * width;
        if (frame < frames * steps && (branch == 0 || frame % steps == 0)) {
            int next = (sub + 1) / steps;
            if (next >= frames)
                next = frames - 1;
            cepstrum(p, branch, here, head + next * width, &response);
            for (int k = 0; k <= p->m; ++k) {
                phase.r[k] = cosf(response.i[k]);
                phase.i[k] = sinf(response.i[k]);
            }
        }
        const float gain = here[split + sub % steps];
        Spectrum spectrum, transfer;
        real_fft(p, source, frame * hop - p->n / 2, samples, p->window, &spectrum);
        if (aperiodic)
            mix_aperiodic(p, &spectrum, aperiodic, frame * hop - p->n / 2, samples, pulse_gain, aperiodic_gain);
        for (int k = 0; k <= p->m; ++k) {
            float log_magnitude = response.r[k] + gain;
            if (log_magnitude > 6.0f)
                log_magnitude = 6.0f;
            if (log_magnitude < -14.0f)
                log_magnitude = -14.0f;
            float magnitude = expf(log_magnitude);
            transfer.r[k] = magnitude * phase.r[k];
            transfer.i[k] = magnitude * phase.i[k];
        }
        multiply(p, &spectrum, transfer.r, transfer.i);
        inverse_add(p, &spectrum, frame * hop - p->n / 2, samples, out);
    }
    finish(p, samples, out);
}

void compact_filter(int branch, int frames, const float *source, const float *head, float *out) {
    compact_core(branch, frames, source, 0, 0, 0, head, out);
}

void compact_filter_mixed(int frames, const float *source, const float *aperiodic, const float *pulse_gain,
                          const float *aperiodic_gain, const float *head, float *out) {
    compact_core(0, frames, source, aperiodic, pulse_gain, aperiodic_gain, head, out);
}

void mix(int samples, float *restrict a, const float *restrict b) {
    for (int i = 0; i < samples; ++i)
        a[i] += b[i];
}
