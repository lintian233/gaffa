// Experiment-only CPU transport for the existing PRESTO reference and full-time
// harmonic projections. Build as a local shared object; see chirp_trial.py.
#include "../whitening/presto_whitening.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <span>

namespace {
constexpr int H = 32, Q = 20, L = 128, tile = 128;
constexpr double tau = 2 * std::numbers::pi;
// Samples are at (i+.5)/n. A sample exactly on a boundary goes to the right.
std::int64_t edge(std::int64_t n, int leaf) {
  return (2*n*leaf + L-1)/(2*L);
}
}

extern "C" int whiten(std::complex<float>* spectrum, std::int64_t n, double duration) {
  try {
    gaffa_benchmark::whitening::whiten_spectrum(
        std::span(spectrum, static_cast<std::size_t>((n+1)/2)), duration);
    spectrum[0] = {};
    if (n%2 == 0) spectrum[n/2] = {};
    return 0;
  } catch (...) { return 1; }
}

// Moments for the analytic screen, with exactly the normalization used by moments().
extern "C" void abs_time_moments(const float* x, std::int64_t n, double* out) {
  const double inv_n = 1. / n;
  double m1 = 0., m2 = 0.;
  #pragma omp parallel for simd reduction(+:m1,m2)
  for (std::int64_t i = 0; i < n; ++i) {
    const double u = (i + .5) * inv_n - .5, a = std::abs(static_cast<double>(x[i]));
    m1 += a * std::abs(u);
    m2 += a * u * u;
  }
  const double norm = 1. / std::sqrt(static_cast<double>(n));
  out[0] = norm * m1;
  out[1] = .5 * norm * m2;
}

// output[leaf,harmonic-1,order] = sum x * exp(-i h phase) * T_order(v) / sqrt(n).
extern "C" void moments(const float* x, std::int64_t n, double r, double z,
                        std::complex<double>* output) {
  const double inv_n = 1./n, norm = 1./std::sqrt(static_cast<double>(n));
  #pragma omp parallel for schedule(static)
  for (int b=0; b<L; ++b) {
    auto* out = output+b*H*Q;
    std::fill_n(out, H*Q, std::complex<double>{});
    for (auto start=edge(n,b); start<edge(n,b+1); start+=tile) {
      const int len = static_cast<int>(std::min<std::int64_t>(tile, edge(n,b+1)-start));
      alignas(64) double c[tile], s[tile], re[tile], im[tile], t[Q][tile];
      for (int j=0; j<len; ++j) {
        const double u = (start+j+.5)*inv_n-.5;
        const double v = (u+.5)*(2*L)-(2*b+1);
        const double angle = -tau*(r*u+.5*z*u*u);
        c[j]=std::cos(angle); s[j]=std::sin(angle);
        re[j]=x[start+j]; im[j]=0;
        t[0][j]=1; t[1][j]=v;
      }
      for (int k=2; k<Q; ++k)
        for (int j=0; j<len; ++j)
          t[k][j]=2*t[1][j]*t[k-1][j]-t[k-2][j];
      for (int h=0; h<H; ++h) {
        #pragma omp simd
        for (int j=0; j<len; ++j) {
          const double next = re[j]*c[j]-im[j]*s[j];
          im[j]=re[j]*s[j]+im[j]*c[j]; re[j]=next;
        }
        for (int k=0; k<Q; ++k) {
          double a=0, d=0;
          #pragma omp simd reduction(+:a,d)
          for (int j=0; j<len; ++j) {
            a+=t[k][j]*re[j]; d+=t[k][j]*im[j];
          }
          out[h*Q+k]+=std::complex<double>(a,d);
        }
      }
    }
    for (int j=0; j<H*Q; ++j) out[j]*=norm;
  }
}

// Independent direct time sum: no moments, interpolation, or pruning. Return
// the two contributions in the parent frame so cancellation cannot hide error.
extern "C" void spot(const float* x, std::int64_t n, double r, double z,
                     std::complex<double>* output) {
  std::array<std::array<std::complex<double>,H>,L> parts{};
  #pragma omp parallel for schedule(static)
  for (int b=0; b<L; ++b) {
    auto& row = parts[b];
    for (auto i=edge(n,b); i<edge(n,b+1); ++i) {
      const double u=(i+.5)/static_cast<double>(n)-.5;
      const auto base=std::polar(1., -tau*u*(r+.5*z*u));
      std::complex<double> a(x[i],0);
      for (auto& v : row) { a*=base; v+=a; }
    }
  }
  std::fill_n(output,2*H,std::complex<double>{});
  for (int b=0; b<L; ++b)
    for (int h=0; h<H; ++h)
      output[(b/(L/2))*H+h]+=parts[b][h]/std::sqrt(static_cast<double>(n));
}
