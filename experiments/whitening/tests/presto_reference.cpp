// SPDX-License-Identifier: GPL-3.0-only
// Copyright (c) 1998-2026 Scott M. Ransom <sransom@nrao.edu>
// PRESTO permits GPL version 2 or (at your option) any later version.
// Extracted from src/misc_utils.c at 280e822d1ef8186eff04ef692ba385374435493e.
// https://github.com/scottransom/presto/tree/280e822d1ef8186eff04ef692ba385374435493e
// No warranty; see the repository LICENSE for the GPLv3 terms used here.
// Test-only reference. Engine, adapters and invsqrtf are unchanged.
// Allocation helpers replaced with calloc/free; GSL median replaced with a
// sorted median with double-precision averaging. The array wrapper is new.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
struct fcomplex { float r, i; };
fcomplex* gen_cvect(int count) {
    auto* result = static_cast<fcomplex*>(calloc(count, sizeof(fcomplex)));
    if (!result) throw std::bad_alloc();
    return result;
}
float* gen_fvect(int count) {
    auto* result = static_cast<float*>(calloc(count, sizeof(float)));
    if (!result) throw std::bad_alloc();
    return result;
}
void vect_free(void* pointer) { free(pointer); }
float median(float* data, int count) {
    std::sort(data, data + count);
    return count % 2 ? data[count / 2]
        : static_cast<float>((static_cast<double>(data[count / 2 - 1]) +
                              data[count / 2]) / 2.0);
}
float invsqrtf(float x)
// See http://en.wikipedia.org/wiki/Fast_inverse_square_root
{
    union {
        float f;
        int i;
    } tmp;
    tmp.f = x;
    tmp.i = 0x5f3759df - (tmp.i >> 1);
    float y = tmp.f;
    return y * (1.5f - 0.5f * x * y * y);
}



typedef long (*dered_read_fn) (void *ctx, fcomplex * buf, long nbins);
typedef void (*dered_write_fn) (void *ctx, fcomplex * buf, long nbins);

typedef struct {
    fcomplex *fft;              /* the array of amplitudes            */
    long numbins;               /* its length in complex bins         */
    long rpos, wpos;            /* current read and write positions   */
} dered_mem_ctx;


static long dered_mem_read(void *ctx, fcomplex * buf, long nbins)
{
    dered_mem_ctx *m = (dered_mem_ctx *) ctx;
    long numtoread = m->numbins - m->rpos;

    if (numtoread > nbins)
        numtoread = nbins;
    if (numtoread <= 0)
        return 0;
    memcpy(buf, m->fft + m->rpos, numtoread * sizeof(fcomplex));
    m->rpos += numtoread;
    return numtoread;
}

static void dered_mem_write(void *ctx, fcomplex * buf, long nbins)
{
    dered_mem_ctx *m = (dered_mem_ctx *) ctx;

    if (nbins <= 0)
        return;
    memcpy(m->fft + m->wpos, buf, nbins * sizeof(fcomplex));
    m->wpos += nbins;
}


static long dered_engine(void *ctx, dered_read_fn readbins, dered_write_fn writebins,
                         int startwidth, int endwidth, double endfreq, double T)
/* Do the actual red noise removal.  Amplitudes are pulled in and pushed */
/* back out through the adapters, in blocks whose length grows           */
/* logarithmically with frequency (from startwidth bins near DC up to    */
/* endwidth bins by endfreq Hz).  Each block is divided by the square    */
/* root of a running median of the local power, linearly interpolated    */
/* between the midpoints of neighboring blocks.  Returns the number of   */
/* bins written, or -1 on error.                                        */
{
    long binnum = 1, numwrote = 0;
    int bufflen, nblk_old, nblk_new, mid_old, mid_new;
    int ii, ind;
    float mean_old, mean_new, dslope = 1.0, norm, powr, powi;
    /* The window growth used to be stopped using a single-precision T, */
    /* so keep doing that in order to pick the same transition bin.     */
    const float Tf = (float) T;
    float *powbuf;
    fcomplex *newbuf, *oldbuf, *inbuf1, *inbuf2, *outbuf, *tmpbuf;

    inbuf1 = gen_cvect(endwidth);
    inbuf2 = gen_cvect(endwidth);
    outbuf = gen_cvect(endwidth);
    powbuf = gen_fvect(endwidth);
    oldbuf = inbuf1;
    newbuf = inbuf2;

    /* Takes care of the DC offset and Nyquist */
    if (readbins(ctx, oldbuf, 1) != 1) {
        printf("\nError in deredden():  could not read the first bin.\n\n");
        goto error;
    }
    oldbuf[0].r = 1.0;
    oldbuf[0].i = 0.0;
    writebins(ctx, oldbuf, 1);
    numwrote += 1;

    // Calculates the first mean
    bufflen = startwidth;
    nblk_old = readbins(ctx, oldbuf, bufflen);
    if (nblk_old != bufflen) {
        printf("\nError in deredden():  number read (%d) != bufflen (%d)\n\n",
               nblk_old, bufflen);
        goto error;
    }
    // Buffer bin of the ~midpoint of the current block
    mid_old = nblk_old / 2;

    // Compute the powers
    for (ii = 0; ii < nblk_old; ii++) {
        powr = oldbuf[ii].r;
        powi = oldbuf[ii].i;
        powbuf[ii] = powr * powr + powi * powi;
    }
    mean_old = median(powbuf, nblk_old) / log(2.0);

    // Write out the first half of the normalized block
    // Note that this does *not* include a slope, but since it
    // is only a few bins, that is probably OK.
    norm = invsqrtf(mean_old);
    for (ii = 0; ii < mid_old; ii++) {
        outbuf[ii].r = oldbuf[ii].r * norm;
        outbuf[ii].i = oldbuf[ii].i * norm;
    }
    writebins(ctx, outbuf, mid_old);
    numwrote += mid_old;

    // This is the Fourier bin index for the next read
    binnum += nblk_old;
    // This updates the length of the median block logarithmically
    bufflen = startwidth * log(binnum);
    if (bufflen > endwidth)
        bufflen = endwidth;

    while ((nblk_new = readbins(ctx, newbuf, bufflen))) {
        mid_new = nblk_new / 2;
        for (ii = 0; ii < nblk_new; ii++) {
            powr = newbuf[ii].r;
            powi = newbuf[ii].i;
            powbuf[ii] = powr * powr + powi * powi;
        }
        mean_new = median(powbuf, nblk_new) / log(2.0);

        // The slope between the last block median and the current median
        dslope = (mean_new - mean_old) / (0.5 * (nblk_old + nblk_new));

        // Correct the last-half of the old block...
        for (ii = 0, ind = mid_old; ind < nblk_old; ii++, ind++) {
            norm = invsqrtf(mean_old + dslope * ii);
            outbuf[ii].r = oldbuf[ind].r * norm;
            outbuf[ii].i = oldbuf[ind].i * norm;
        }
        // ...and the first-half of the new block
        for (ind = 0; ind < mid_new; ii++, ind++) {
            norm = invsqrtf(mean_old + dslope * ii);
            outbuf[ii].r = newbuf[ind].r * norm;
            outbuf[ii].i = newbuf[ind].i * norm;
        }
        // Write the normalized amplitudes
        writebins(ctx, outbuf, ii);
        numwrote += ii;

        // Update the variables and pointers

        binnum += nblk_new;
        if ((float) binnum / Tf < endfreq) {
            bufflen = startwidth * log(binnum);
            if (bufflen > endwidth)
                bufflen = endwidth;
        } else {
            bufflen = endwidth;
        }
        tmpbuf = oldbuf;
        oldbuf = newbuf;
        newbuf = tmpbuf;
        nblk_old = nblk_new;
        mean_old = mean_new;
        mid_old = mid_new;
    }
    // Deal with the last chunk (assume same slope as before)
    for (ii = 0, ind = mid_old; ind < nblk_old; ii++, ind++) {
        norm = invsqrtf(mean_old + dslope * ii);
        outbuf[ii].r = oldbuf[ind].r * norm;
        outbuf[ii].i = oldbuf[ind].i * norm;
    }
    writebins(ctx, outbuf, nblk_old - mid_old);
    numwrote += nblk_old - mid_old;

    vect_free(inbuf1);
    vect_free(inbuf2);
    vect_free(outbuf);
    vect_free(powbuf);
    return numwrote;

  error:
    vect_free(inbuf1);
    vect_free(inbuf2);
    vect_free(outbuf);
    vect_free(powbuf);
    return -1;
}

long deredden(fcomplex * fft, long numbins, int startwidth, int endwidth,
              double endfreq, double T)
/* Remove red noise, in place, from an in-core array of numbins complex */
/* Fourier amplitudes.  T is the length of the original time series in  */
/* seconds (i.e. N*dt).  Returns the number of bins processed, or -1.   */
{
    dered_mem_ctx ctx;

    ctx.fft = fft;
    ctx.numbins = numbins;
    ctx.rpos = ctx.wpos = 0;
    return dered_engine(&ctx, dered_mem_read, dered_mem_write,
                        startwidth, endwidth, endfreq, T);
}


}  // namespace

std::vector<std::complex<float>> presto_reference(
    std::span<const std::complex<float>> input, double duration,
    int start_width, int end_width, double end_frequency) {
    std::vector<fcomplex> packed;
    for (auto value : input) packed.push_back({value.real(), value.imag()});
    if (deredden(packed.data(), packed.size(), start_width, end_width,
                  end_frequency, duration) != static_cast<long>(packed.size())) {
        throw std::runtime_error("PRESTO reference failed");
    }
    std::vector<std::complex<float>> result;
    for (auto value : packed) result.emplace_back(value.r, value.i);
    return result;
}
