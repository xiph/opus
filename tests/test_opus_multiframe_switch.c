/* Copyright (c) 2026 Xiph.Org Foundation and contributors */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/* On a CELT->SILK switch the SILK encoder is reset and prefilled with past audio.
   In a packet holding several Opus frames that must happen for the first frame
   only: doing it for all of them throws away the SILK state in mid-packet. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "opus.h"
#include "../src/opus_private.h"
#include "test_opus_common.h"

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "tests/data"
#endif

#define FS 48000
#define CHANNELS 1
#define MAX_FRAME_SIZE 5760
#define MAX_SAMPLES (2*FS)
#define MAX_PACKET 4000

static opus_int16 pcm[MAX_SAMPLES*CHANNELS];
static opus_int16 out[MAX_SAMPLES*CHANNELS];

int main(int argc, char **argv)
{
   double snr[2];
   int samples;
   int i, k;

   (void)Rz; (void)Rw;
   iseed = 0;
   /* Read the 16-bit PCM WAV input. */
   {
      unsigned char h[8];
      FILE *f = fopen(argc > 1 ? argv[1] : TEST_DATA_DIR "/multiframe_switch.wav", "rb");
      expect_true(f != NULL, "cannot open the input WAV file");
      expect_true(fseek(f, 12, SEEK_SET) == 0, "invalid WAV file");
      for (;;)
      {
         opus_int32 size;
         expect_true(fread(h, 1, 8, f) == 8, "no data chunk in the WAV file");
         size = h[4] | h[5]<<8 | h[6]<<16;
         if (memcmp(h, "data", 4) == 0)
         {
            samples = size/(2*CHANNELS);
            expect_true(samples <= MAX_SAMPLES, "WAV file too long");
            break;
         }
         expect_true(fseek(f, size, SEEK_CUR) == 0, "invalid WAV file");
      }
      for (i=0;i<samples*CHANNELS;i++)
      {
         expect_true(fread(h, 1, 2, f) == 2, "truncated WAV file");
         pcm[i] = (opus_int16)(h[0] | h[1]<<8);
      }
      fclose(f);
   }

   /* Wideband SILK codes 60 ms as a single frame, so 60 ms packets never need the
      multi-frame path. Use them as the reference for 120 ms packets (2x60 ms). */
   for (k=0;k<2;k++)
   {
      unsigned char packet[MAX_PACKET];
      const int frame_size = k ? MAX_FRAME_SIZE : MAX_FRAME_SIZE/2;
      double signal = 0, noise = 0;
      opus_int32 delay;
      int switches = 0;
      int err, pos;
      OpusEncoder *enc;
      OpusDecoder *dec;

      enc = opus_encoder_create(FS, CHANNELS, OPUS_APPLICATION_AUDIO, &err);
      opus_test_assert(err == OPUS_OK && enc != NULL);
      dec = opus_decoder_create(FS, CHANNELS, &err);
      opus_test_assert(err == OPUS_OK && dec != NULL);
      opus_test_assert(opus_encoder_ctl(enc, OPUS_SET_BITRATE(24000)) == OPUS_OK);
      opus_test_assert(opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY(5)) == OPUS_OK);
      opus_test_assert(opus_encoder_ctl(enc, OPUS_SET_BANDWIDTH(OPUS_BANDWIDTH_WIDEBAND)) == OPUS_OK);
      opus_test_assert(opus_encoder_ctl(enc, OPUS_GET_LOOKAHEAD(&delay)) == OPUS_OK);

      for (pos=0;pos+frame_size<=samples;pos+=frame_size)
      {
         /* Alternate 240 ms of CELT and 240 ms of SILK. */
         int silk = (pos/(2*MAX_FRAME_SIZE))&1;
         int first_silk = silk && pos%(2*MAX_FRAME_SIZE) == 0;
         int len;
         opus_uint32 enc_range, dec_range;

         /* Encoder: the switch to SILK is immediate, with the expected framing. */
         opus_test_assert(opus_encoder_ctl(enc, OPUS_SET_FORCE_MODE(
               silk ? MODE_SILK_ONLY : MODE_CELT_ONLY)) == OPUS_OK);
         len = opus_encode(enc, pcm+pos, frame_size, packet, MAX_PACKET);
         opus_test_assert(len > 0);
         if (first_silk)
         {
            expect_true(!(packet[0]&0x80), "encoder did not switch to SILK");
            expect_true(opus_packet_get_nb_frames(packet, len) == 1+k, "unexpected framing");
            switches++;
         }

         /* Decoder: stays in sync and returns the whole packet. */
         opus_test_assert(opus_decode(dec, packet, len, out+pos, frame_size, 0) == frame_size);
         opus_test_assert(opus_encoder_ctl(enc, OPUS_GET_FINAL_RANGE(&enc_range)) == OPUS_OK);
         opus_test_assert(opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&dec_range)) == OPUS_OK);
         expect_true(enc_range == dec_range, "encoder and decoder are out of sync");
      }
      expect_true(switches >= 2, "input too short to exercise the switch");

      /* Measure the second 60 ms after each switch to SILK. */
      for (pos=2*MAX_FRAME_SIZE;pos+MAX_FRAME_SIZE<=samples;pos+=4*MAX_FRAME_SIZE)
      {
         for (i=pos+MAX_FRAME_SIZE/2;i<pos+MAX_FRAME_SIZE;i++)
         {
            double x = pcm[i-delay];
            signal += x*x;
            noise += (x-out[i])*(x-out[i]);
         }
      }
      snr[k] = 10*log10(signal/noise);
      fprintf(stderr, "  %3d ms packets: SNR after the switch to SILK is %.2f dB\n",
            frame_size/48, snr[k]);
      opus_encoder_destroy(enc);
      opus_decoder_destroy(dec);
   }
   expect_true(snr[1] > snr[0] - 1.5, "quality drops in the middle of a multi-frame packet");
   fprintf(stderr, "All multi-frame switch tests passed.\n");
   return 0;
}
