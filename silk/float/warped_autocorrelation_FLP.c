/***********************************************************************
Copyright (c) 2006-2011, Skype Limited. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
- Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
***********************************************************************/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "main_FLP.h"

/* SSE2 is part of the x86-64 baseline, so this needs no run-time dispatch. */
#if defined(OPUS_X86_PRESUME_SSE2)
#include <emmintrin.h>

/* Let s_i[ n ] be the input of allpass section i at sample n. The C version below computes

       s_i+1[ n ] = s_i[ n-1 ] + warping * s_i+1[ n-1 ] - warping * s_i[ n ]
       C[ i ]    += input[ n ] * s_i[ n ]

   one sample at a time, so every section waits for the previous one. Indexing by t = n + i instead,
   with y_t[ i ] = s_i[ t-i ], gives

       y_t[ i+1 ] = y_t-2[ i ] + warping * y_t-1[ i+1 ] - warping * y_t-1[ i ]
       C[ i ]    += input[ t-i ] * y_t[ i ]

   where all sections of a step are independent. The operations and the order in which each C[ i ]
   is accumulated do not change, so neither does the result. */
static void warped_autocorrelation_FLP_sse2(
    silk_float                      *corr,                              /* O    Result [order + 1]                          */
    const silk_float                *input,                             /* I    Input data to correlate                     */
    const silk_float                warping,                            /* I    Warping coefficient                         */
    const opus_int                  length,                             /* I    Length of input                             */
    const opus_int                  order                               /* I    Correlation order (even)                    */
)
{
    opus_int       t, i;
    const double   *x;
    double         x_rev[ SHAPE_LPC_WIN_MAX + 2 * MAX_SHAPE_LPC_ORDER + 1 ];
    double         y1[ MAX_SHAPE_LPC_ORDER + 1 ] = { 0 };
    double         y2[ MAX_SHAPE_LPC_ORDER + 1 ] = { 0 };
    double         C[  MAX_SHAPE_LPC_ORDER + 1 ] = { 0 };
    const __m128d  w = _mm_set1_pd( warping );

    celt_assert( ( order & 1 ) == 0 );
    celt_assert( order <= MAX_SHAPE_LPC_ORDER );
    celt_assert( length <= SHAPE_LPC_WIN_MAX );

    /* Reversed input, with zeros on both sides so that every step can run all the sections */
    silk_memset( x_rev, 0, sizeof( x_rev ) );
    for( i = 0; i < length; i++ ) {
        x_rev[ order + length - i ] = input[ i ];
    }

    /* Two steps per iteration; x[ i ] is input[ t-i ] */
    x = &x_rev[ order + length ];
    for( t = 0; t < length + order; t += 2 ) {
        /* The _i vectors hold sections i-1 and i, the _i2 ones hold sections i+1 and i+2 */
        __m128d y2_i  = _mm_load1_pd( &y2[ 0 ] );
        __m128d y1_i  = _mm_load1_pd( &y1[ 0 ] );
        __m128d wy1_i = _mm_mul_pd( w, y1_i );
        __m128d wy0_i = _mm_mul_pd( w, _mm_load1_pd( &x[ 0 ] ) );

        y2[ 0 ] = x[  0 ];
        y1[ 0 ] = x[ -1 ];
        C[ 0 ] += x[  0 ] * x[  0 ];
        C[ 0 ] += x[ -1 ] * x[ -1 ];
        for( i = 0; i < order; i += 2 ) {
            __m128d y0, y_1, wy0, acc;
            const __m128d y2_i2  = _mm_loadu_pd( &y2[ i + 1 ] );
            const __m128d y1_i2  = _mm_loadu_pd( &y1[ i + 1 ] );
            const __m128d wy1_i2 = _mm_mul_pd( w, y1_i2 );

            /* Outputs of the allpass sections at step t, then at step t+1 */
            y0  = _mm_add_pd( _mm_shuffle_pd( y2_i, y2_i2, 1 ), wy1_i2 );
            y0  = _mm_sub_pd( y0, _mm_shuffle_pd( wy1_i, wy1_i2, 1 ) );
            wy0 = _mm_mul_pd( w, y0 );
            y_1 = _mm_add_pd( _mm_shuffle_pd( y1_i, y1_i2, 1 ), wy0 );
            y_1 = _mm_sub_pd( y_1, _mm_shuffle_pd( wy0_i, wy0, 1 ) );
            _mm_storeu_pd( &y2[ i + 1 ], y0 );
            _mm_storeu_pd( &y1[ i + 1 ], y_1 );

            acc = _mm_loadu_pd( &C[ i + 1 ] );
            acc = _mm_add_pd( acc, _mm_mul_pd( _mm_loadu_pd( &x[ i + 1 ] ), y0  ) );
            acc = _mm_add_pd( acc, _mm_mul_pd( _mm_loadu_pd( &x[ i     ] ), y_1 ) );
            _mm_storeu_pd( &C[ i + 1 ], acc );

            y2_i  = y2_i2;
            y1_i  = y1_i2;
            wy1_i = wy1_i2;
            wy0_i = wy0;
        }
        x -= 2;
    }

    /* Copy correlations in silk_float output format */
    for( i = 0; i < order + 1; i++ ) {
        corr[ i ] = ( silk_float )C[ i ];
    }
}
#endif

#if !defined(OPUS_X86_PRESUME_SSE2) || defined(OPUS_CHECK_ASM)
static void warped_autocorrelation_FLP_c(
    silk_float                      *corr,                              /* O    Result [order + 1]                          */
    const silk_float                *input,                             /* I    Input data to correlate                     */
    const silk_float                warping,                            /* I    Warping coefficient                         */
    const opus_int                  length,                             /* I    Length of input                             */
    const opus_int                  order                               /* I    Correlation order (even)                    */
)
{
    opus_int    n, i;
    double      tmp1, tmp2;
    double      state[ MAX_SHAPE_LPC_ORDER + 1 ] = { 0 };
    double      C[     MAX_SHAPE_LPC_ORDER + 1 ] = { 0 };

    /* Order must be even */
    celt_assert( ( order & 1 ) == 0 );

    /* Loop over samples */
    for( n = 0; n < length; n++ ) {
        tmp1 = input[ n ];
        /* Loop over allpass sections */
        for( i = 0; i < order; i += 2 ) {
            /* Output of allpass section */
            /* We voluntarily use two multiples instead of factoring the expression to
               reduce the length of the dependency chain (tmp1->tmp2->tmp1... ). */
            tmp2 = state[ i ] + warping * state[ i + 1 ] - warping * tmp1;
            state[ i ] = tmp1;
            C[ i ] += state[ 0 ] * tmp1;
            /* Output of allpass section */
            tmp1 = state[ i + 1 ] + warping * state[ i + 2 ] - warping * tmp2;
            state[ i + 1 ] = tmp2;
            C[ i + 1 ] += state[ 0 ] * tmp2;
        }
        state[ order ] = tmp1;
        C[ order ] += state[ 0 ] * tmp1;
    }

    /* Copy correlations in silk_float output format */
    for( i = 0; i < order + 1; i++ ) {
        corr[ i ] = ( silk_float )C[ i ];
    }
}
#endif

/* Autocorrelations for a warped frequency axis */
void silk_warped_autocorrelation_FLP(
    silk_float                      *corr,                              /* O    Result [order + 1]                          */
    const silk_float                *input,                             /* I    Input data to correlate                     */
    const silk_float                warping,                            /* I    Warping coefficient                         */
    const opus_int                  length,                             /* I    Length of input                             */
    const opus_int                  order                               /* I    Correlation order (even)                    */
)
{
#if defined(OPUS_X86_PRESUME_SSE2)
    warped_autocorrelation_FLP_sse2( corr, input, warping, length, order );
# if defined(OPUS_CHECK_ASM)
    {
        silk_float corr_c[ MAX_SHAPE_LPC_ORDER + 1 ];
        warped_autocorrelation_FLP_c( corr_c, input, warping, length, order );
        silk_assert( !memcmp( corr, corr_c, ( order + 1 ) * sizeof( corr[ 0 ] ) ) );
    }
# endif
#else
    warped_autocorrelation_FLP_c( corr, input, warping, length, order );
#endif
}
