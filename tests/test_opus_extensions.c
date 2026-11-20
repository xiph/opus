/* Copyright (c) 2023 Amazon
   Written by Michael Klingbeil */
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

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#else
#include <process.h>
#define getpid _getpid
#endif

#include "../src/opus_private.h"
#include "test_opus_common.h"

void test_extensions_generate_success(void)
{
   static const opus_extension_data ext[] = {
      {3, 0, 1, (const unsigned char *)"a"},
      {32, 10, 4, (const unsigned char *)"DRED"},
      {33, 1, 8, (const unsigned char *)"NOT DRED"},
      {4, 4, 0, (const unsigned char *)NULL}
   };

   int result;
   unsigned char packet[32];
   const unsigned char *p = packet;
   result = opus_packet_extensions_generate(packet, 23+4, ext, 4, 11, 1);
   expect_true(result == 23+4, "expected length 23+4");

   /* expect padding */
   expect_true(p[0] == 1 && p[1] == 1 && p[2] == 1 && p[3] == 1, "expected padding");
   p += 4;

   /* extension ID=3 */
   expect_true((p[0] >> 1) == 3, "expected extension id 3");
   /* For extension IDs 1 through 31, L=0 means that no data follows the
      extension, whereas L=1 means that exactly one byte of extension data follows. */
   expect_true((p[0] & 0x01) == 1, "expected L-bit set");
   /* content */
   expect_true(p[1] == 'a', "expected extension content");
   p += 2;

   /* next byte should increment the frame count, ID=1, L=0 */
   expect_true(p[0] == 0x02, "bad frame separator");
   p += 1;
   /* extension ID=33 */
   expect_true((p[0] >> 1) == 33, "expected extension id 33");
   /* For IDs 32 to 127, L=0 signals that the extension data takes up the
      rest of the padding, and L=1 signals that a length indicator follows. */
   expect_true((p[0] & 0x01) == 1, "expected L-bit set");
   /* content */
   expect_true(p[1] == ext[2].len, "expected length");
   p += 2;
   expect_true(0 == memcmp(p, ext[2].data, ext[2].len), "expected extension content");
   p += ext[2].len;

   /* advance to frame 4, increment by 3 */
   /* next byte should increment the frame count, ID=1, L=1 */
   expect_true(p[0] == 0x03, "bad frame separator");
   expect_true(p[1] == 0x03, "bad frame increment");
   p += 2;
   /* extension ID=4 */
   expect_true((p[0] >> 1) == 4, "expected extension id 4");
   /* For extension IDs 1 through 31, L=0 means that no data follows the
      extension, whereas L=1 means that exactly one byte of extension data follows. */
   expect_true((p[0] & 0x01) == 0, "expected L-bit unset");
   p += 1;

   /* advance to frame 10, increment by 6 */
   /* next byte should increment the frame count, ID=1, L=1 */
   expect_true(p[0] == 0x03, "bad frame separator");
   expect_true(p[1] == 0x06, "bad frame increment");
   p += 2;
   /* extension ID=32 */
   expect_true((p[0] >> 1) == 32, "expected extension id 32");
   /* For IDs 32 to 127, L=0 signals that the extension data takes up the
      rest of the padding */
   expect_true((p[0] & 0x01) == 0, "expected L-bit unset");
   p += 1;
   expect_true(0 == memcmp(p, ext[1].data, ext[1].len), "expected extension content");
}

void test_extensions_generate_zero(void)
{
   int result;
   unsigned char packet[32];

   /* zero length packet, zero extensions */
   result = opus_packet_extensions_generate(packet, 0, NULL, 0, 1, 1);
   expect_true(result == 0, "expected length 0");
}

void test_extensions_generate_no_padding(void)
{
   static const opus_extension_data ext[] = {
      {3, 0, 1, (const unsigned char *)"a"},
      {32, 10, 4, (const unsigned char *)"DRED"},
      {33, 1, 8, (const unsigned char *)"NOT DRED"},
      {4, 4, 0, (const unsigned char *)NULL}
   };

   int result;
   unsigned char packet[32];
   result =
    opus_packet_extensions_generate(packet, sizeof(packet), ext, 4, 11, 0);
   expect_true(result == 23, "expected length 23");
}

void test_extensions_generate_fail(void)
{
   static const opus_extension_data ext[] = {
      {3, 0, 1, (const unsigned char *)"a"},
      {32, 10, 4, (const unsigned char *)"DRED"},
      {33, 1, 8, (const unsigned char *)"NOT DRED"},
      {4, 4, 0, (const unsigned char *)NULL}
   };

   int result;
   unsigned char packet[100];

   /* buffer too small */
   {
      opus_int32 len;
      /* this failure can occur at lots of points, so iterate to check as many
          as possible */
      for (len=0;len<23;len++)
      {
         size_t i;
         for (i=len;i<sizeof(packet);i++) packet[i] = 0xFE;
         result = opus_packet_extensions_generate(packet, len, ext, 4, 11, 1);
         expect_true(result == OPUS_BUFFER_TOO_SMALL,
          "expected OPUS_BUFFER_TOO_SMALL");
         for (i=len;i<sizeof(packet);i++)
         {
            expect_true(packet[i] == 0xFE,
             "expected 0xFE padding to be undisturbed");
         }
      }
   }

   /* invalid id */
   {
      static const opus_extension_data id_too_big[] = {
         {256, 0, 1, (const unsigned char *)"a"},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       id_too_big, 1, 11, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* invalid id */
   {
      static const opus_extension_data id_too_small[] = {
         {2, 0, 1, (const unsigned char *)"a"},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       id_too_small, 1, 11, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* frame count too big */
   {
      static const opus_extension_data frame_too_big[] = {
         {33, 11, 1, (const unsigned char *)"a"},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       frame_too_big, 1, 49, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* frame index too small */
   {
      static const opus_extension_data frame_too_big[] = {
         {33, -1, 1, (const unsigned char *)"a"},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       frame_too_big, 1, 11, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* frame index too big */
   {
      static const opus_extension_data frame_too_big[] = {
         {33, 11, 1, (const unsigned char *)"a"},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       frame_too_big, 1, 11, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* size too big for extension IDs 1 through 31 */
   {
      static const opus_extension_data size_too_big[] = {
         {3, 0, 4, (const unsigned char *)"abcd"},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       size_too_big, 1, 1, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* negative size for extension IDs 1 through 31 */
   {
      static const opus_extension_data neg_size[] = {
         {3, 0, -4, NULL},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       neg_size, 1, 1, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* negative size for extension IDs 32 through 127 */
   {
      static const opus_extension_data neg_size_33[] = {
         {33, 0, -4, NULL},
      };
      result = opus_packet_extensions_generate(packet, sizeof(packet),
       neg_size_33, 1, 1, 1);
      expect_true(result == OPUS_BAD_ARG, "expected OPUS_BAD_ARG");
   }

   /* length + lacing overflow for non-final long extension */
   {
      static const opus_extension_data huge_len[] = {
         {33, 0, OPUS_INT32_MAX, (const unsigned char *)"a"},
         {3, 0, 0, NULL}
      };
      memset(packet + 16, 0xFE, sizeof(packet) - 16);
      result = opus_packet_extensions_generate(packet, 16, huge_len, 2, 1, 0);
      expect_true(result == OPUS_BUFFER_TOO_SMALL && packet[16] == 0xFE,
       "expected OPUS_BUFFER_TOO_SMALL without signed overflow");
      expect_true(opus_packet_extensions_generate(NULL, 0x7FFFFFFF, huge_len,
       2, 1, 0) == OPUS_BUFFER_TOO_SMALL,
       "expected OPUS_BUFFER_TOO_SMALL on size query overflow");
      expect_true(opus_packet_extensions_generate(packet, -1, NULL, 0, 1, 0)
       == OPUS_BAD_ARG
       && opus_packet_extensions_generate(packet, 16, NULL, 1, 1, 0)
       == OPUS_BAD_ARG, "expected OPUS_BAD_ARG for negative len or NULL exts");
   }
}

void test_extensions_parse_success(void)
{
   static const opus_extension_data ext[] = {
      {3, 0, 1, (const unsigned char *)"a"},
      {32, 10, 4, (const unsigned char *)"DRED"},
      {33, 1, 8, (const unsigned char *)"NOT DRED"},
      {4, 4, 0, (const unsigned char *)NULL}
   };
   opus_extension_data ext_out[10];
   opus_int32 nb_ext;
   int nb_frames;
   int len, result;
   unsigned char packet[32];

   nb_ext = 10;
   nb_frames = 11;
   len = opus_packet_extensions_generate(packet, 32, ext, 4, 11, 1);
   expect_true(len == 32, "expected length 32");
   result = opus_packet_extensions_count(packet, len, nb_frames);
   expect_true(result == 4, "expected opus_packet_extensions_count 4");
   result = opus_packet_extensions_parse(packet, len, ext_out, &nb_ext,
    nb_frames);
   expect_true(nb_ext == 4, "expected 4 extensions");

   expect_true(ext_out[0].id == 3, "expected id 3");
   expect_true(ext_out[0].frame == 0, "expected frame 0");
   expect_true(ext_out[0].len == 1, "expected len 1");
   expect_true(0 == memcmp(ext_out[0].data, ext[0].data, 1), "expected data");

   expect_true(ext_out[1].id == 33, "expected id 33");
   expect_true(ext_out[1].frame == 1, "expected frame 1");
   expect_true(ext_out[1].len == 8, "expected len 8");
   expect_true(0 == memcmp(ext_out[1].data, ext[2].data, 8), "expected data");

   expect_true(ext_out[2].id == 4, "expected id 4");
   expect_true(ext_out[2].frame == 4, "expected frame 4");
   expect_true(ext_out[2].len == 0, "expected len 0");

   expect_true(ext_out[3].id == 32, "expected id 32");
   expect_true(ext_out[3].frame == 10, "expected frame 10");
   expect_true(ext_out[3].len == 4, "expected len 4");
   expect_true(0 == memcmp(ext_out[3].data, ext[1].data, 4), "expected data");
}

void test_extensions_parse_zero(void)
{
   static const opus_extension_data ext[] = {
      {32, 1, 4, (const unsigned char *)"DRED"},
   };
   opus_int32 nb_ext;
   int nb_frames;
   int len, result;
   unsigned char packet[32];

   len = opus_packet_extensions_generate(packet, 32, ext, 1, 2, 1);
   expect_true(len == 32, "expected length 32");

   nb_ext = 0;
   nb_frames = 2;
   result = opus_packet_extensions_parse(packet, len, NULL, &nb_ext, nb_frames);
   expect_true(result == OPUS_BUFFER_TOO_SMALL, "expected OPUS_BUFFER_TOO_SMALL");
}

void test_extensions_parse_fail(void)
{
   static const opus_extension_data ext[] = {
      {3, 0, 1, (const unsigned char *)"a"},
      {33, 1, 8, (const unsigned char *)"NOT DRED"},
      {4, 4, 0, (const unsigned char *)NULL},
      {32, 10, 4, (const unsigned char *)"DRED"},
      {32, 9, 4, (const unsigned char *)"DRED"},
      {4, 9, 1, (const unsigned char *)"b"},
      {4, 10, 1, (const unsigned char *)"c"}
   };
   opus_extension_data ext_out[10];
   opus_int32 nb_ext;
   int nb_frames;
   int len, result;
   unsigned char packet[32];

   /* create invalid length */
   len = opus_packet_extensions_generate(packet, sizeof(packet), ext, 4, 11, 0);
   packet[4] = 255;
   nb_ext = 10;
   nb_frames = 11;
   result = opus_packet_extensions_parse(packet, len, ext_out, &nb_ext,
    nb_frames);
   expect_true(result == OPUS_INVALID_PACKET, "expected OPUS_INVALID_PACKET");
   /* note, opus_packet_extensions_count stops at the invalid frame increment
      and tells us that we have 1 extension */
   result = opus_packet_extensions_count(packet, len, nb_frames);
   expect_true(result == 1, "expected opus_packet_extensions_count to return 1");

   /* create invalid frame increment */
   nb_ext = 10;
   len = opus_packet_extensions_generate(packet, sizeof(packet), ext, 4, 11, 0);
   /* first by reducing the number of frames */
   result = opus_packet_extensions_parse(packet, len, ext_out, &nb_ext, 5);
   expect_true(result == OPUS_INVALID_PACKET, "expected OPUS_INVALID_PACKET");

   /* note, opus_packet_extensions_count stops at the invalid frame increment
      and tells us that we have 3 extensions */
   result = opus_packet_extensions_count(packet, len, 5);
   expect_true(result == 3, "expected opus_packet_extensions_count to return 3");

   /* then by increasing the increment */
   packet[14] = 255;
   result = opus_packet_extensions_parse(packet, len, ext_out, &nb_ext,
    nb_frames);
   expect_true(result == OPUS_INVALID_PACKET, "expected OPUS_INVALID_PACKET");

   /* note, opus_packet_extensions_count stops at the invalid frame increment
      and tells us that we have 2 extensions */
   result = opus_packet_extensions_count(packet, len, nb_frames);
   expect_true(result == 2, "expected opus_packet_extensions_count to return 2");

   /* not enough space */
   nb_ext = 1;
   len = opus_packet_extensions_generate(packet, sizeof(packet), ext, 4, 11, 0);
   result = opus_packet_extensions_parse(packet, len, ext_out, &nb_ext,
    nb_frames);
   expect_true(result == OPUS_BUFFER_TOO_SMALL, "expected OPUS_BUFFER_TOO_SMALL");

   /* create repeated L=0 long extension without enough room for all of the
       short extension payloads that need to follow it */
   len = opus_packet_extensions_generate(packet, sizeof(packet), ext, 7, 11, 0);
   len -= 5;
   nb_ext = 10;
   nb_frames = 11;
   result = opus_packet_extensions_parse(packet, len, ext_out, &nb_ext,
    nb_frames);
   expect_true(result == OPUS_INVALID_PACKET, "expected OPUS_INVALID_PACKET");
   /* note, opus_packet_extensions_count stops at the invalid long extension
       and tells us that we have 5 extensions */
   result = opus_packet_extensions_count(packet, len, nb_frames);
   expect_true(result == 5, "expected opus_packet_extensions_count to return 5");

   /* overflow for long extension length */
   {
      /* about 8 MB */
#define LENSIZE ((1U<<31)/255 + 1)
      unsigned char *buf = (unsigned char *)malloc(LENSIZE+1);
      len = LENSIZE+1;
      buf[0] = 33<<1 | 1;
      memset(buf + 1, 0xFF, LENSIZE - 1);
      buf[LENSIZE] = 0xFE;
      result = opus_packet_extensions_parse(buf, len, ext_out, &nb_ext, 1);
      expect_true(result == OPUS_INVALID_PACKET, "expected OPUS_INVALID_PACKET");
      free(buf);
   }
}

/* Check that the same extensions with the same data appear in both ext_in and
    ext_out, with extensions in ext_out appearing in frame order, and the order
    within a frame matching the order within a frame in ext_in. */
static void check_ext_data(const opus_extension_data *ext_in,
 const opus_extension_data *ext_out, opus_int32 nb_ext)
{
   opus_int32 i;
   opus_int32 j;
   int prev_frame;
   prev_frame = -1;
   j = 0;
   for (i=0;i<nb_ext;i++)
   {
      expect_true(ext_out[i].frame >= prev_frame,
       "expected parsed extensions to be returned in frame order");
      if (ext_out[i].frame > prev_frame) {
         j = 0;
      }
      while (j < nb_ext && ext_in[j].frame != ext_out[i].frame) j++;
      expect_true(j < nb_ext,
       "expected enough extensions matching this frame");
      expect_true(ext_in[j].id == ext_out[i].id,
       "expected extension IDs to match");
      expect_true(ext_in[j].len == ext_out[i].len,
       "expected extension lengths to match");
      /* The len check allows ext_in[j].data to be NULL without triggering
          undefined behavior. */
      expect_true(ext_in[j].len == 0 ||
       memcmp(ext_in[j].data, ext_out[i].data, ext_out[i].len) == 0,
       "expected extension data to match");
      prev_frame = ext_out[i].frame;
      j++;
   }
}

#define NB_EXT (13)

void test_extensions_repeating(void)
{
   static const opus_extension_data ext[] = {
      {3, 0, 1, (const unsigned char *)"a"},
      {3, 1, 1, (const unsigned char *)"b"},
      {3, 2, 1, (const unsigned char *)"c"},
      {4, 0, 1, (const unsigned char *)"d"},
      {4, 1, 0, (const unsigned char *)NULL},
      {4, 2, 0, (const unsigned char *)NULL},
      {32, 2, 5, (const unsigned char *)"DRED2"},
      {32, 1, 4, (const unsigned char *)"DRED"},
      {5, 1, 0, (const unsigned char *)NULL},
      {5, 2, 0, (const unsigned char *)NULL},
      {6, 2, 1, (const unsigned char *)"f"},
      {6, 1, 1, (const unsigned char *)"e"},
      {32, 2, 9, (const unsigned char *)"DREDthree"}
   };
   static const opus_int32 encoded_len[] = {
      0,
      2,
      /* nb_ext = 2: don't try to repeat if the same extension is not used in
          every frame */
      5,
      /* nb_ext = 3: do repeat if the same extension is used in every frame */
      5,
      7,
      9,
      /* nb_ext = 6: do not repeat short extensions if the lengths do not match
          ... but do repeat after the first frame when the lengths do match. */
      10,
      /* nb_ext = 7: code repeated extensions with L=0 to skip a frame
          separator because they are all short extensions. */
      16,
      /* nb_ext = 8: repeat multiple extensions in the same frame.
         code the last repeated extension with L=0 if it is a long
          extension. */
      21,
      23,
      /* nb_ext = 10: code the last repeated long extension with L=0 even if it
          is followed by repeated short extensions with L=0. */
      22,
      /* nb_ext = 11: don't use L=0 to skip a frame separator if repeats end
          on a short extension if there was a preceding L=0 long extension. */
      26,
      /* nb_ext = 12: code the last repeated long extension with L=0 even if
          it is followed by repeated short extensions with L=1. */
      25,
      /* nb_ext = 13: don't use L=0 to skip a frame separator if repeats end
          on a short extension if there was a preceding L=1 long extension. */
      37
   };
   opus_int32 nb_ext;
   for (nb_ext = 0; nb_ext <= NB_EXT; nb_ext++) {
      opus_extension_data ext_out[NB_EXT];
      opus_int32 nb_frame_exts[48];
      opus_int32 nb_ext_out;
      int len, result;
      unsigned char packet[64];
      len = opus_packet_extensions_generate(packet, sizeof(packet), ext,
       nb_ext, 3, 0);
      expect_true(len == encoded_len[nb_ext],
       "expected extension encoding length to match");
      result = opus_packet_extensions_count_ext(packet, len, nb_frame_exts, 3);
      expect_true(result == nb_ext, "expected extension count to match");
      nb_ext_out = NB_EXT;
      result = opus_packet_extensions_parse_ext(packet, len, ext_out,
       &nb_ext_out, nb_frame_exts, 3);
      expect_true(result == 0, "expected extension parsing to succeed");
      expect_true(nb_ext_out == nb_ext, "expected extension count to match");
      check_ext_data(ext, ext_out, nb_ext);
      /* Special case some modifications to test things our generator will
          never produce. */
      if (nb_ext == 6) {
         /* allow a repeat in the last frame, as well as trailing junk after an
             L=0 repeat that MUST be ignored. */
         packet[len++] = 2<<1|0;
         packet[len++] = 3<<1|0;
      }
      else if (nb_ext == 8) {
         /* insert padding before the repeat indicator */
         memmove(packet+16, packet+15, len-15);
         packet[15] = 0x1;
         len++;
         /* don't repeat the padding and continue decoding last extension with
             L=0 */
      }
      else if (nb_ext == 10) {
         /* use a frame separator with an increment of 0 as padding.
            This should _not_ change which extensions get repeated. */
         memmove(packet+17, packet+15, len-15);
         packet[15] = 0x3;
         packet[16] = 0;
         len += 2;
      }
      else if (nb_ext == 13) {
         /* use L=0 to skip a frame separator if a repeat has no extensions at
             all */
         packet[26] = 2<<1|0;
      }
      else continue;
      result = opus_packet_extensions_count_ext(packet, len, nb_frame_exts, 3);
      expect_true(result == nb_ext, "expected extension count to match");
      nb_ext_out = NB_EXT;
      result = opus_packet_extensions_parse_ext(packet, len, ext_out,
       &nb_ext_out, nb_frame_exts, 3);
      expect_true(result == 0, "expected extension parsing to succeed");
      expect_true(nb_ext_out == nb_ext, "expected extension count to match");
      check_ext_data(ext, ext_out, nb_ext);
      if (nb_ext == 8) {
         /* allow multiple repeat indicators in the same frame */
         memmove(packet+10, packet+9, len-9);
         packet[9] = 2<<1|1;
         len++;
         /* even when there are no new extensions to repeat */
         memmove(packet+6, packet+5, len-5);
         packet[5] = 2<<1|1;
         len++;
      }
      else continue;
      result = opus_packet_extensions_count_ext(packet, len, nb_frame_exts, 3);
      expect_true(result == nb_ext, "expected extension count to match");
      nb_ext_out = NB_EXT;
      result = opus_packet_extensions_parse_ext(packet, len, ext_out,
       &nb_ext_out, nb_frame_exts, 3);
      expect_true(result == 0, "expected extension parsing to succeed");
      expect_true(nb_ext_out == nb_ext, "expected extension count to match");
      check_ext_data(ext, ext_out, nb_ext);
   }
}

void test_extensions_generate_from_iterators(void)
{
   static const opus_extension_data ext[] = {
      {3, 0, 1, (const unsigned char *)"a"},
      {3, 1, 0, (const unsigned char *)NULL},
      {32, 2, 4, (const unsigned char *)"DRED"},
      {32, 3, 5, (const unsigned char *)"DRED2"}
   };
   opus_ext_iterator_range iters[2];
   int len, len2;
   int of0, of1;
   int if0, if1;
   unsigned char packet[64];
   unsigned char packet2[64];
   len = opus_packet_extensions_generate(packet, sizeof(packet),
    ext, 4, 4, 0);
   expect_true(len >= 0, "expected extension encoding to succeed");
   /* Check that encoding ranges whose output frames overlap fails. */
   opus_extension_iterator_init(&iters[0].iter, packet, len, 4);
   opus_extension_iterator_set_frame_max(&iters[0].iter, 3);
   iters[0].frame_min = 0;
   iters[0].frame_offs = 0;
   opus_extension_iterator_init(&iters[1].iter, packet, len, 4);
   iters[1].frame_min = 2;
   iters[1].frame_offs = 0;
   len2 = opus_packet_extensions_generate_from_iterators(packet2,
    sizeof(packet2), NULL, 0, iters, 2, 4, 0);
   expect_true(len2 == OPUS_BAD_ARG,
    "expected generation to fail for overlapping output frame ranges");
   iters[1].frame_min = 3;
   iters[1].frame_offs = -1;
   len2 = opus_packet_extensions_generate_from_iterators(packet2,
    sizeof(packet2), NULL, 0, iters, 2, 4, 0);
   expect_true(len2 == OPUS_BAD_ARG,
    "expected generation to fail for overlapping output frame ranges");
   /* Check that non-overlapping ranges succeed. */
   iters[1].frame_offs = 0;
   len2 = opus_packet_extensions_generate_from_iterators(packet2,
    sizeof(packet2), NULL, 0, iters, 2, 4, 0);
   expect_true(len == len2, "expected generated extensions length to match");
   expect_true(memcmp(packet, packet2, len2) == 0,
    "expected generated extensions content to match");
   /* Check that we can select any two frames of the input in any order into
       any two frames of the output (in order). */
   for (of0=0; of0<4; of0++) {
      for (of1=of0+1; of1<4; of1++) {
         for (if0=0; if0<4; if0++) {
            for (if1=0; if1<4; if1++) {
               opus_extension_data ext_out[2];
               opus_int32 nb_frame_exts[4];
               opus_int32 nb_ext_out;
               opus_int32 result;
               opus_extension_iterator_init(&iters[0].iter, packet, len, 4);
               opus_extension_iterator_set_frame_max(&iters[0].iter, if0 + 1);
               iters[0].frame_min = if0;
               iters[0].frame_offs = of0 - if0;
               opus_extension_iterator_init(&iters[1].iter,
                packet, len, 4);
               opus_extension_iterator_set_frame_max(&iters[1].iter, if1 + 1);
               iters[1].frame_min = if1;
               iters[1].frame_offs = of1 - if1;
               len2 = opus_packet_extensions_generate_from_iterators(
                packet2, sizeof(packet2), NULL, 0, iters, 2, 4, 0);
               expect_true(len2 >= 0,
                "expected extension encoding to succeed");
               result = opus_packet_extensions_count_ext(packet2, len2,
                nb_frame_exts, 4);
               expect_true(result == 2, "expected two extensions");
               nb_ext_out = 2;
               result = opus_packet_extensions_parse_ext(packet2, len2,
                ext_out, &nb_ext_out, nb_frame_exts, 4);
               expect_true(result == OPUS_OK,
                "expected extension parsing to succeed");
               expect_true(nb_ext_out == 2, "expected two extensions");
               expect_true(ext_out[0].frame == of0,
                "expected first output frame to match");
               ext_out[0].frame = if0;
               check_ext_data(ext + if0, ext_out + 0, 1);
               expect_true(ext_out[1].frame == of1,
                "expected second output frame to match");
               ext_out[1].frame = if1;
               check_ext_data(ext + if1, ext_out + 1, 1);
            }
         }
      }
   }
}

#define NB_RANDOM_EXTENSIONS 100000000
#define MAX_EXTENSION_SIZE 200
/* The worst case is a 48-frame packet filled entirely with 0-byte short
    extensions followed by an RTE. */
#define MAX_NB_EXTENSIONS ((MAX_EXTENSION_SIZE - 1)*48)

void test_random_extensions_parse(void)
{
   int i;
   for (i=0;i<NB_RANDOM_EXTENSIONS;i++)
   {
      opus_extension_data ext_out[MAX_NB_EXTENSIONS];
      int nb_frames;
      opus_int32 nb_ext;
      unsigned char payload[MAX_EXTENSION_SIZE];
      int len;
      int j;
      int result;
      len = fast_rand()%(MAX_EXTENSION_SIZE+1);
      for (j=0;j<len;j++)
         payload[j] = fast_rand()&0xFF;
      nb_ext = fast_rand()%(MAX_NB_EXTENSIONS+1);
      /* The success rate is near 60.4% almost independent of the number of
          frames we choose, so pick it randomly.
         nb_frames == 1 is slightly (~0.2%) less likely to succeed, while
          nb_frames == 2 is slightly (~0.1%) more likely to succeed, followed
          by nb_frames == 3 being very slightly (~0.02%) more likely. */
      nb_frames = (fast_rand()%48) + 1;
      result =
       opus_packet_extensions_parse(payload, len, ext_out, &nb_ext, nb_frames);
      expect_true(result == OPUS_OK || result == OPUS_BUFFER_TOO_SMALL || result == OPUS_INVALID_PACKET, "expected OPUS_OK, OPUS_BUFFER_TOO_SMALL or OPUS_INVALID_PACKET");
      /* Even if parsing fails, check that the extensions that got extracted make sense. */
      for (j=0;j<nb_ext;j++)
      {
         expect_true(ext_out[j].frame >= 0 && ext_out[j].frame < nb_frames,
          "expected frame between 0 and nb_frames-1");
         expect_true(ext_out[j].id >= 2 && ext_out[j].id <= 127, "expected id between 2 and 127");
         expect_true(ext_out[j].data >= payload && ext_out[j].data+ext_out[j].len <= payload+len, "expected data to be within packet");
      }
      /* If parsing succeeds, check to see if we can round-trip these
          extensions. */
      if (result == OPUS_OK) {
         opus_ext_iterator_range iter;
         opus_extension_data ext_out2[MAX_NB_EXTENSIONS];
         unsigned char payload2[MAX_EXTENSION_SIZE+1];
         unsigned char payload3[(MAX_EXTENSION_SIZE+1)*48];
         opus_int32 nb_frame_exts[48];
         opus_int32 nb_ext_out;
         int len2;
         int len3;
         len2 = opus_packet_extensions_generate(payload2, sizeof(payload2),
          ext_out, nb_ext, nb_frames, 0);
         expect_true(len2 >= 0, "expected extension generation to succeed");
         result = opus_packet_extensions_count_ext(payload2, len2,
          nb_frame_exts, nb_frames);
         expect_true(result == nb_ext, "expected extension count to match");
         nb_ext_out = MAX_NB_EXTENSIONS;
         result = opus_packet_extensions_parse_ext(payload2, len2, ext_out2,
          &nb_ext_out, nb_frame_exts, nb_frames);
         expect_true(result == OPUS_OK,
          "expected extension parsing to succeed");
         expect_true(nb_ext == nb_ext_out,
          "expected extension count to match");
         check_ext_data(ext_out, ext_out2, nb_ext);
         /* Now do it via iterator. */
         opus_extension_iterator_init(&iter.iter, payload, len, nb_frames);
         iter.frame_min = 0;
         iter.frame_offs = 0;
         len3 = opus_packet_extensions_generate_from_iterators(payload3,
          sizeof(payload3), NULL, 0, &iter, 1, nb_frames, 0);
         expect_true(len2 == len3,
          "expected generated extensions length to match");
         expect_true(memcmp(payload2, payload3, len3) == 0,
          "expected generated extensions content to match");
         /* Also verify [fmin, fmax) subrange filtering in the
             opus_ext_iterator_range. */
         {
            opus_extension_data ext_out3[MAX_NB_EXTENSIONS];
            opus_int32 nb_frame_exts3[48];
            opus_int32 nb_ext_out3;
            int nb_frames3;
            /* Currently opus_packet_extensions_generate_from_iterators()
                rejects iterators with an empty subrange, so don't generate
                one. */
            int fmin = fast_rand() % nb_frames;
            int fmax = fmin + 1 + (fast_rand() % (nb_frames - fmin));
            int e;
            int f;
            opus_int32 nb_ext_sum;
            opus_int32 nb_ext_pre_sum;
            opus_extension_iterator_init(&iter.iter, payload, len, nb_frames);
            opus_extension_iterator_set_frame_max(&iter.iter, fmax);
            iter.frame_min = fmin;
            iter.frame_offs = -fmin + (fast_rand() % (48 - fmax + fmin + 1));
            nb_frames3 = fmax + iter.frame_offs
             + (fast_rand() % (48 - fmax - iter.frame_offs + 1));
            len3 = opus_packet_extensions_generate_from_iterators(payload3,
             sizeof(payload3), NULL, 0, &iter, 1, nb_frames3, 0);
            expect_true(len3 >= 0,
             "expected extension generation to succeed");
            result = opus_packet_extensions_count_ext(payload3, len3,
             nb_frame_exts3, nb_frames3);
            nb_ext_sum = 0;
            for (f = fmin; f < fmax; f++) nb_ext_sum += nb_frame_exts[f];
            expect_true(result == nb_ext_sum,
             "expected extension count to match");
            for (f = 0; f < fmin + iter.frame_offs; f++) {
               expect_true(nb_frame_exts3[f] == 0,
                "expected no extensions before subrange");
            }
            for (; f < fmax + iter.frame_offs; f++) {
               expect_true(nb_frame_exts3[f]
                == nb_frame_exts[f - iter.frame_offs],
                "expected extension count to match inside subrange");
            }
            for (; f < nb_frames3; f++) {
               expect_true(nb_frame_exts3[f] == 0,
                "expected no extensions after subrange");
            }
            nb_ext_out3 = MAX_NB_EXTENSIONS;
            result = opus_packet_extensions_parse_ext(payload3, len3, ext_out3,
             &nb_ext_out3, nb_frame_exts3, nb_frames3);
            expect_true(result == OPUS_OK,
             "expected extension parsing to succeed");
            expect_true(nb_ext_sum == nb_ext_out3,
             "expected extension count to match");
            for (e = 0; e < nb_ext_out3; e++) {
               ext_out3[e].frame -= iter.frame_offs;
            }
            nb_ext_pre_sum = 0;
            for (f = 0; f < fmin; f++) nb_ext_pre_sum += nb_frame_exts[f];
            check_ext_data(ext_out2 + nb_ext_pre_sum, ext_out3, nb_ext_out3);
         }
      }
   }
}

void test_opus_repacketizer_out_range_impl(void)
{
   OpusRepacketizer rp;
   unsigned char packet[1024];
   unsigned char packet_out[1024];
   opus_int16 size[48];
   const unsigned char *padding;
   opus_int32 padding_len;
   opus_extension_data ext_out[10];
   int i;
   opus_int32 nb_ext;
   int res, len;
   int first_count = 0, second_count = 0;
   static const opus_extension_data ext[] = {
      {33, 0, 7, (const unsigned char *)"abcdefg"},
      {100, 0, 6, (const unsigned char *)"uvwxyz"},
   };

   opus_repacketizer_init(&rp);

   memset(packet, 0, sizeof(packet));
   /* Hybrid Packet with 20 msec frames, Code 3 */
   packet[0] = (15 << 3) | 3;
   /* Code 3, padding bit set, 1 frame */
   packet[1] = 1 << 6 | 1;
   packet[2] = 0;
   packet[3] = 0;

   /* generate 2 extensions, id 33 and 100 */
   len = opus_packet_extensions_generate(&packet[4], sizeof(packet)-4, ext, 2,
    1, 0);
   /* update the padding length */
   packet[2] = len;

   /* concatenate 3 frames */
   res = opus_repacketizer_cat(&rp, packet, 4+len);
   /* for the middle frame, no padding, no extensions */
   packet[1] = 1;
   res = opus_repacketizer_cat(&rp, packet, 4);
   /* switch back to extensions for the last frame extensions */
   packet[1] = 1 << 6 | 1;
   res = opus_repacketizer_cat(&rp, packet, 4+len);

   expect_true(rp.nb_frames == 3, "Expected 3 frames");
   res = opus_repacketizer_out_range_impl(&rp,
      0, 3, /* begin, end */
      packet_out, /* unsigned char *data */
      sizeof(packet_out), /* opus_int32 maxlen */
      0, /*int self_delimited */
      0, /* int pad */
      NULL, /* const opus_extension_data *extensions */
      0 /* int nb_extensions */);
   expect_true(res > 0, "expected valid packet length");

   /* now verify that we have the expected extensions */
   res = opus_packet_parse_impl(packet_out, res, 0, NULL, NULL, size,
      NULL, NULL, &padding, &padding_len);
   nb_ext = 10;
   res = opus_packet_extensions_parse(padding, padding_len, ext_out, &nb_ext,
    3);
   expect_true(nb_ext == 4, "Expected 4 extensions");
   for (i = 0 ; i < nb_ext; i++)
   {
      if (ext_out[i].id == 33)
      {
         opus_test_assert(ext_out[i].len == ext[0].len);
         opus_test_assert(0 == memcmp(ext_out[i].data, ext[0].data, ext[0].len));
         first_count++;
      }
      else if (ext_out[i].id == 100)
      {
         opus_test_assert(ext_out[i].len == ext[1].len);
         opus_test_assert(0 == memcmp(ext_out[i].data, ext[1].data, ext[1].len));
         second_count++;
      }
      if (i < 2)
      {
         opus_test_assert(ext_out[i].frame == 0);
      } else {
         opus_test_assert(ext_out[i].frame == 2);
      }
   }
   opus_test_assert(first_count == 2);
   opus_test_assert(second_count == 2);
}

static opus_int32 build_code3_ext_packet(unsigned char *pkt, int nb_frames,
 const unsigned char *ext_bytes, opus_int32 ext_len)
{
   opus_int32 pos = 0;
   opus_int32 rem;
   /* CELT-only, FB, 2.5 ms, Code 3 */
   pkt[pos++] = 0xE3;
   if (ext_len > 0)
   {
      pkt[pos++] = (unsigned char)(0x40 | (nb_frames & 0x3F));
      rem = ext_len;
      while (rem >= 254)
      {
         pkt[pos++] = 255;
         rem -= 254;
      }
      pkt[pos++] = (unsigned char)rem;
      memcpy(pkt + pos, ext_bytes, ext_len);
      pos += ext_len;
   } else {
      pkt[pos++] = (unsigned char)(nb_frames & 0x3F);
   }
   return pos;
}

void test_repacketizer_out_range_slice(void)
{
   /* 3-frame packet with two RTEs in frame 0:
      RTE #1 (0x05): id=3(0B), id=32("ab"/"cd"/"ef"), id=4(0B)
      RTE #2 (0x04): id=5("X"/"Y"/"Z"), id=33("1"/"22"/"333" with L=0), id=6(0B) */
   static const unsigned char two_rte[] = {
      0x06, (32<<1)|1, 2, 'a', 'b', 0x08, 0x05, 2, 'c', 'd', 2, 'e', 'f',
      0x0B, 'X', (33<<1)|1, 1, '1', 0x0C, 0x04, 'Y', 2, '2', '2', 'Z', '3', '3', '3'
   };
   static const unsigned char f0_only[] = { 0x06 };
   unsigned char pkt[128], sub_pkt[128];
   OpusRepacketizer rp;
   opus_int32 pkt_len, out_len, pad_len;
   const unsigned char *pad_ptr;
   opus_int16 sz[48];
   int begin, end;

   pkt_len = build_code3_ext_packet(pkt, 3, two_rte, sizeof(two_rte));
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt, pkt_len) == OPUS_OK, "cat a");
   expect_true(opus_repacketizer_cat(&rp, pkt, pkt_len) == OPUS_OK, "cat b");

   for (begin = 0; begin < 6; begin++)
   {
      for (end = begin + 1; end <= 6; end++)
      {
         opus_int32 nb_frame_exts[48], nb_parsed = 48;
         opus_extension_data parsed[48];
         int f, nf = end - begin;

         out_len = opus_repacketizer_out_range(&rp, begin, end, sub_pkt,
          sizeof(sub_pkt));
         expect_true(out_len > 0, "expected out_range to succeed");
         expect_true(opus_packet_parse_impl(sub_pkt, out_len, 0, NULL, NULL,
          sz, NULL, NULL, &pad_ptr, &pad_len) == nf, "expected nf frames");
         expect_true(opus_packet_extensions_count_ext(pad_ptr, pad_len,
          nb_frame_exts, nf) == 6 * nf, "expected 6*nf extensions");
         expect_true(opus_packet_extensions_parse_ext(pad_ptr, pad_len,
          parsed, &nb_parsed, nb_frame_exts, nf) == OPUS_OK, "parse_ext");
         for (f = 0; f < nf; f++)
         {
            int s = (begin + f) % 3;
            expect_true(parsed[6*f].id == 3 && parsed[6*f].len == 0
             && parsed[6*f + 1].id == 32 && parsed[6*f + 1].len == 2
             && parsed[6*f + 1].data[0] == 'a' + 2*s
             && parsed[6*f + 2].id == 4 && parsed[6*f + 2].len == 0
             && parsed[6*f + 3].id == 5 && parsed[6*f + 3].data[0] == 'X' + s
             && parsed[6*f + 4].id == 33 && parsed[6*f + 4].len == s + 1
             && parsed[6*f + 4].data[0] == '1' + s
             && parsed[6*f + 5].id == 6 && parsed[6*f + 5].len == 0,
             "expected exact within-frame order across sliced RTEs");
         }
      }
   }

   /* Slicing out an extension-free trailing frame from a multi-frame packet
      with frame-0 extensions should emit no padding. */
   pkt_len = build_code3_ext_packet(pkt, 2, f0_only, sizeof(f0_only));
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt, pkt_len) == OPUS_OK, "cat 2f");
   out_len = opus_repacketizer_out_range(&rp, 1, 2, sub_pkt, sizeof(sub_pkt));
   expect_true(out_len == 1
    && opus_packet_parse_impl(sub_pkt, out_len, 0, NULL, NULL, sz, NULL, NULL,
    &pad_ptr, &pad_len) == 1 && pad_len == 0,
    "expected unpadded Code 0 packet when sliced range has no extensions");

   /* Subrange [2, 4) of a 5-frame packet whose frame-0 RTE contains 0x01
      padding, a 0-increment separator, 0-byte shorts, an L=0 long extension,
      and a trailing 1-byte short extension. */
   {
      static const unsigned char f0_pad_sep_rte[] = {
         0x01, 0x03, 0x00, 0x06, (32<<1)|1, 2, 'a', 'b', 0x09, 'X', 0x08, 0x04,
         2, 'c', 'd', 'Y',
         2, 'e', 'f', 'Z',
         2, 'g', 'h', 'W',
         'q', 'r', 's', 'V'
      };
      static const opus_extension_data f0_pad_sep_rte_exts[] = {
         {3, 0, 0, NULL},
         {32, 0, 2, (const unsigned char *)"ef"},
         {4, 0, 1, (const unsigned char *)"Z"},
         {4, 0, 0, NULL},
         {3, 1, 0, NULL},
         {32, 1, 2, (const unsigned char *)"gh"},
         {4, 1, 1, (const unsigned char *)"W"},
         {4, 1, 0, NULL}
      };
      opus_int32 nb_frame_exts[48], nb_parsed = 16;
      opus_extension_data parsed[16];
      pkt_len = build_code3_ext_packet(pkt, 5, f0_pad_sep_rte,
       sizeof(f0_pad_sep_rte));
      opus_repacketizer_init(&rp);
      expect_true(opus_repacketizer_cat(&rp, pkt, pkt_len) == OPUS_OK,
       "cat 5f pad+sep RTE");
      out_len = opus_repacketizer_out_range(&rp, 2, 4, sub_pkt,
       sizeof(sub_pkt));
      expect_true(out_len > 0
       && opus_packet_parse_impl(sub_pkt, out_len, 0, NULL, NULL, sz, NULL,
       NULL, &pad_ptr, &pad_len) == 2
       && opus_packet_extensions_count_ext(pad_ptr, pad_len, nb_frame_exts, 2)
       == 8
       && opus_packet_extensions_parse_ext(pad_ptr, pad_len, parsed,
       &nb_parsed, nb_frame_exts, 2) == OPUS_OK,
       "expected exact [2, 4) slice of padded/0-sep L=0 RTE");
      check_ext_data(f0_pad_sep_rte_exts, parsed, nb_parsed);
   }
}

void test_extension_iterator_frame_max(void)
{
   static const unsigned char l0_rte_then_ext[] = { 0x06, 0x04, (124<<1)|0 };
   static const unsigned char last_f_l0_rte_junk[] = {
      0x02, 0x06, 0x04, (124<<1)|0
   };
   OpusExtensionIterator iter;
   opus_extension_data fext;

   /* frame_max must stop when an L=0 RTE advances curr_frame to frame_max */
   opus_extension_iterator_init(&iter, l0_rte_then_ext, sizeof(l0_rte_then_ext),
    3);
   opus_extension_iterator_set_frame_max(&iter, 1);
   expect_true(opus_extension_iterator_find(&iter, &fext, 124) == 0,
    "expected frame_max=1 to stop after L=0 RTE");

   /* Setting frame_max > nb_frames must still clamp to nb_frames and ignore
      trailing junk after an L=0 RTE in the last frame. */
   opus_extension_iterator_init(&iter, last_f_l0_rte_junk,
    sizeof(last_f_l0_rte_junk), 2);
   opus_extension_iterator_set_frame_max(&iter, 5);
   expect_true(opus_extension_iterator_find(&iter, &fext, 124) == 0,
    "expected frame_max > nb_frames to clamp to nb_frames");
}

void test_pathological(void)
{
   const opus_int32 EXT_SZ = 16000;
   opus_int32 ext_sz;
   opus_int32 f0_short_bytes;
   unsigned char *ext_buf = (unsigned char *)malloc(40256);
   unsigned char *pkt1 = (unsigned char *)malloc(40512);
   unsigned char pkt2[8];
   unsigned char *out_small = (unsigned char *)malloc(65536);
   unsigned char *out_large = (unsigned char *)malloc(1500000);
   OpusRepacketizer rp;
   opus_int32 len1, len2, res, pad_len, pos;
   const unsigned char *pad_ptr;
   opus_int16 sz[48];
   int k;
   OpusExtensionIterator iter;
   opus_extension_data fext;

   /* 48 concatenated 25 kB zero-padded packets (only 48 exts total). */
   ext_buf[0] = 0x06;
   memset(ext_buf + 1, 0, 24999);
   len1 = build_code3_ext_packet(pkt1, 1, ext_buf, 25000);
   opus_repacketizer_init(&rp);
   for (k = 0; k < 48; k++)
      expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat zp");
   res = opus_repacketizer_out(&rp, out_small, 65536);
   expect_true(res == 5, "expected 48x 0x06 + zero-padding to collapse to 5B");

   ext_sz = (EXT_SZ - 1)|1;
   memset(ext_buf, 0x07, ext_sz);
   f0_short_bytes = 2*((EXT_SZ - 1)/49);
   ext_buf[f0_short_bytes] = 0x04;

   /* 48-frame 1-byte RTE round-trip + iterator_find */
   len1 = build_code3_ext_packet(pkt1, 48, ext_buf, ext_sz);
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat 48");
   res = opus_repacketizer_out(&rp, out_small, 65536);
   expect_true(res == len1 && memcmp(pkt1, out_small, len1) == 0,
    "expected exact 16 kB RTE packet round-trip");
   opus_extension_iterator_init(&iter, ext_buf, ext_sz, 48);
   expect_true(opus_extension_iterator_find(&iter, &fext, 4) == 0,
    "expected iterator_find(4) == 0 on 0-byte RTE");
   ext_buf[f0_short_bytes] = 0x07;

   /* Two 24-frame RTE packets merged -> collapses to single 48-frame RTE */
   f0_short_bytes = 2*((EXT_SZ - 1)/49);
   ext_buf[f0_short_bytes] = 0x04;
   ext_sz = 25*(f0_short_bytes>>1) + 1;
   len1 = build_code3_ext_packet(pkt1, 24, ext_buf, ext_sz);
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat 24a");
   expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat 24b");
   ext_sz = 49*(f0_short_bytes>>1) + 1;
   res = opus_repacketizer_out(&rp, out_small, 65536);
   expect_true(res == build_code3_ext_packet(pkt1, 48, ext_buf, ext_sz),
    "expected merged 24f+24f RTE packet to collapse");
   ext_buf[f0_short_bytes] = 0x07;

   /* 47-frame 1-byte RTE + 1 empty frame */
   f0_short_bytes = 2*((EXT_SZ - 1)/48);
   ext_buf[f0_short_bytes] = 0x04;
   ext_sz = 48*(f0_short_bytes>>1) + 1;
   len1 = build_code3_ext_packet(pkt1, 47, ext_buf, ext_sz);
   len2 = build_code3_ext_packet(pkt2, 1, NULL, 0);
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat 47");
   expect_true(opus_repacketizer_cat(&rp, pkt2, len2) == OPUS_OK, "cat 1");
   expect_true(opus_repacketizer_out(&rp, out_small, 4000)
    == OPUS_BUFFER_TOO_SMALL, "expected BUFFER_TOO_SMALL on 4 kB buffer");
   expect_true(opus_repacketizer_out(&rp, out_small, 30720)
    == OPUS_BUFFER_TOO_SMALL, "expected BUFFER_TOO_SMALL on 30 kB buffer");
   res = opus_repacketizer_out(&rp, out_large, 1500000);
   expect_true(res > 47 * f0_short_bytes, "expected expanded output packet");
   expect_true(opus_packet_parse_impl(out_large, res, 0, NULL, NULL, sz,
    NULL, NULL, &pad_ptr, &pad_len) == 48
    && opus_packet_extensions_count(pad_ptr, pad_len, 48)
    == 47 * (f0_short_bytes>>1),
    "expected 47*(f0_short_bytes>>1) unrepeated extensions");

   /* 1 empty frame + 47-frame 1-byte RTE -> stays ~16 kB via frame-1 RTE */
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt2, len2) == OPUS_OK, "cat 1f");
   expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat 47f");
   res = opus_repacketizer_out(&rp, out_small, 65536);
   expect_true(res == len1 + 1,
    "expected 1f+47f RTE packet to stay compact");
   expect_true(opus_packet_parse_impl(out_small, res, 0, NULL, NULL, sz,
    NULL, NULL, &pad_ptr, &pad_len) == 48
    && opus_packet_extensions_count(pad_ptr, pad_len, 48)
    == 47 * (f0_short_bytes>>1),
    "expected 47*(f0_short_bytes>>1) instances in 1f+47f");

   /* Leading 1-byte RTE followed by alternating [0x06, 0x05] -> single RTE */
   pos = 0;
   ext_buf[pos++] = 0x07;
   ext_buf[pos++] = 'X';
   ext_buf[pos++] = 0x05;
   memset(ext_buf + pos, 'X', 47);
   pos += 47;
   for (k = 0; k < (EXT_SZ - pos) / 2; k++)
   {
      ext_buf[pos + 2*k] = 0x06;
      ext_buf[pos + 2*k + 1] = 0x05;
   }
   ext_sz = pos + 2 * ((EXT_SZ - pos) / 2);
   len1 = build_code3_ext_packet(pkt1, 48, ext_buf, ext_sz);
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat alt");
   res = opus_repacketizer_out(&rp, out_small, 65536);
   expect_true(res > 0 && res < ext_sz, "expected merged single RTE");

   /* Mixed 1B + 0B + long RTE + trailing frame-47 extension */
   pos = 0;
   ext_buf[pos++] = 0x07;
   ext_buf[pos++] = 'A';
   memset(ext_buf + pos, 0x06, EXT_SZ - 205);
   pos += EXT_SZ - 205;
   ext_buf[pos++] = (33 << 1) | 1;
   ext_buf[pos++] = 1;
   ext_buf[pos++] = 'Z';
   ext_buf[pos++] = 0x05;
   for (k = 1; k <= 47; k++)
   {
      ext_buf[pos++] = 'A';
      ext_buf[pos++] = 1;
      ext_buf[pos++] = 'Z';
   }
   ext_buf[pos++] = 0x03;
   ext_buf[pos++] = 47;
   ext_buf[pos++] = (124 << 1) | 0;
   len1 = build_code3_ext_packet(pkt1, 48, ext_buf, pos);
   opus_repacketizer_init(&rp);
   expect_true(opus_repacketizer_cat(&rp, pkt1, len1) == OPUS_OK, "cat mix");
   res = opus_repacketizer_out(&rp, out_small, 65536);
   expect_true(res > 0 && res <= len1, "expected compact mixed RTE output");

   free(ext_buf);
   free(pkt1);
   free(out_small);
   free(out_large);
}

int main(int argc, char **argv)
{
   int env_used;
   char *env_seed;
   env_used=0;
   env_seed=getenv("SEED");
   if(argc>1)iseed=atoi(argv[1]);
   else if(env_seed)
   {
      iseed=atoi(env_seed);
      env_used=1;
   }
   else iseed=(opus_uint32)time(NULL)^(((opus_uint32)getpid()&65535)<<16);
   Rw=Rz=iseed;

   fprintf(stderr,"Testing extensions. Random seed: %u (%.4X)\n", iseed, fast_rand() % 65535);
   if(env_used)fprintf(stderr,"  Random seed set from the environment (SEED=%s).\n", env_seed);

   test_extensions_generate_success();
   test_extensions_generate_zero();
   test_extensions_generate_no_padding();
   test_extensions_generate_fail();
   test_extensions_parse_success();
   test_extensions_parse_zero();
   test_extensions_parse_fail();
   test_extensions_repeating();
   test_extensions_generate_from_iterators();
   test_random_extensions_parse();
   test_opus_repacketizer_out_range_impl();
   test_repacketizer_out_range_slice();
   test_extension_iterator_frame_max();
   test_pathological();
   fprintf(stderr,"Tests completed successfully.\n");
   return 0;
}
