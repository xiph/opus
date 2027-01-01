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

/* The surround encoder picks each stream's bandwidth from the total bitrate.
   OPUS_AUTO and OPUS_BITRATE_MAX are negative constants, not rates, and used to
   be compared as if they were rates, forcing every stream to narrowband. */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "opus.h"
#include "opus_multistream.h"
#include "test_opus_common.h"

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "tests/data"
#endif

#define FS 48000
#define CHANNELS 6
#define FRAME_SIZE 960
#define MAX_SAMPLES (FS/2)
#define MAX_PACKET 8000

static opus_int16 pcm[MAX_SAMPLES*CHANNELS];

int main(int argc, char **argv)
{
   /* The last one is low enough that narrowband is the right choice. */
   static const opus_int32 bitrates[] = {OPUS_AUTO, OPUS_BITRATE_MAX, 320000, 24000};
   static const char * const names[] = {"auto", "max", "320 kb/s", "24 kb/s"};
   /* WAVE order (FL FR FC LFE BL BR) for each Vorbis channel (FL FC FR BL BR LFE). */
   static const int wav_channel[CHANNELS] = {0, 2, 1, 4, 5, 3};
   int samples;
   int i, k, vbr;

   (void)Rz; (void)Rw;
   iseed = 0;
   /* Read the 16-bit PCM WAV input. */
   {
      unsigned char h[8];
      FILE *f = fopen(argc > 1 ? argv[1] : TEST_DATA_DIR "/surround_auto_bitrate.wav", "rb");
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

   for (k=0;k<4;k++) for (vbr=0;vbr<2;vbr++)
   {
      unsigned char mapping[CHANNELS];
      unsigned char packet[MAX_PACKET];
      opus_int16 in[FRAME_SIZE*CHANNELS];
      opus_int16 out[FRAME_SIZE*CHANNELS];
      double in_hf[CHANNELS] = {0}, out_hf[CHANNELS] = {0};
      int streams, coupled;
      int err, pos, c;
      int expected = k < 3 ? OPUS_BANDWIDTH_FULLBAND : OPUS_BANDWIDTH_NARROWBAND;
      OpusMSEncoder *enc;
      OpusMSDecoder *dec;

      fprintf(stderr, "  5.1 at %s, %s... ", names[k], vbr ? "VBR" : "CBR");
      enc = opus_multistream_surround_encoder_create(FS, CHANNELS, 1, &streams,
            &coupled, mapping, OPUS_APPLICATION_AUDIO, &err);
      opus_test_assert(err == OPUS_OK && enc != NULL);
      dec = opus_multistream_decoder_create(FS, CHANNELS, streams, coupled, mapping, &err);
      opus_test_assert(err == OPUS_OK && dec != NULL);
      /* Leave the default alone for OPUS_AUTO: that is what most callers get. */
      if (bitrates[k] != OPUS_AUTO)
         opus_test_assert(opus_multistream_encoder_ctl(enc, OPUS_SET_BITRATE(bitrates[k])) == OPUS_OK);
      opus_test_assert(opus_multistream_encoder_ctl(enc, OPUS_SET_VBR(vbr)) == OPUS_OK);

      for (pos=0;pos+FRAME_SIZE<=samples;pos+=FRAME_SIZE)
      {
         int len;
         opus_uint32 enc_range, dec_range;
         for (i=0;i<FRAME_SIZE;i++) for (c=0;c<CHANNELS;c++)
            in[i*CHANNELS+c] = pcm[(pos+i)*CHANNELS+wav_channel[c]];

         /* Encoder: the first (front left/right) stream has the right bandwidth. */
         len = opus_multistream_encode(enc, in, FRAME_SIZE, packet, MAX_PACKET);
         opus_test_assert(len > 0);
         expect_true(opus_packet_get_bandwidth(packet) == expected,
               "encoder picked the wrong bandwidth");

         /* Decoder: stays in sync and returns the whole frame. */
         opus_test_assert(opus_multistream_decode(dec, packet, len, out, FRAME_SIZE, 0) == FRAME_SIZE);
         opus_test_assert(opus_multistream_encoder_ctl(enc, OPUS_GET_FINAL_RANGE(&enc_range)) == OPUS_OK);
         opus_test_assert(opus_multistream_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&dec_range)) == OPUS_OK);
         expect_true(enc_range == dec_range, "encoder and decoder are out of sync");

         /* Second difference: a crude high-pass filter. */
         for (c=0;c<CHANNELS;c++) for (i=2;i<FRAME_SIZE;i++)
         {
            double d = (double)in[i*CHANNELS+c] - 2.*in[(i-1)*CHANNELS+c] + in[(i-2)*CHANNELS+c];
            in_hf[c] += d*d;
            d = (double)out[i*CHANNELS+c] - 2.*out[(i-1)*CHANNELS+c] + out[(i-2)*CHANNELS+c];
            out_hf[c] += d*d;
         }
      }
      /* Decoder: the high frequencies survive in every channel but the LFE. */
      for (c=0;c<CHANNELS-1;c++)
      {
         fprintf(stderr, "%.0f%% ", 100*out_hf[c]/in_hf[c]);
         if (k < 3)
            expect_true(out_hf[c] > .25*in_hf[c], "decoded audio lost its high frequencies");
      }
      fprintf(stderr, "of high-frequency energy kept, OK\n");
      opus_multistream_encoder_destroy(enc);
      opus_multistream_decoder_destroy(dec);
   }
   fprintf(stderr, "All surround bitrate tests passed.\n");
   return 0;
}
