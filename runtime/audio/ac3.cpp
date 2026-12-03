// AC-3 encoder (ATSC A/52), 5.1 at 48 kHz and 640 kbit/s: see ac3.h
#include "audio/ac3.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace audio {
namespace {

constexpr int kBlocks = 6, kN = 512, kHalf = 256;
constexpr int kFbw = 5;              // full bandwidth channels in AC-3 order: L C R Ls Rs (acmod 7, 3/2)
constexpr int kChbwcod = 50;         // fbw channels end at bin 37 + 3 x (50 + 12) = 223, about 20.9 kHz
constexpr int kFbwEnd = 37 + 3 * (kChbwcod + 12);
constexpr int kLfeEnd = 7;
constexpr int kFrmsizecod = 36;      // 640 kbit/s at 48 kHz: 1280 words
// the Xbox mix bin of each AC-3 channel: L C R Ls Rs, then the LFE
constexpr int kFromBin[6] = {0, 2, 1, 4, 5, 3};

// bit allocation parameters, as sent (sdcycod 2, fdcycod 1, sgaincod 1, dbpbcod 3, floorcod 7, fgaincod 4)
constexpr int kSdcycod = 2, kFdcycod = 1, kSgaincod = 1, kDbpbcod = 3, kFloorcod = 7, kFgaincod = 4;
constexpr int kSlowDecay[4] = {0x0f, 0x11, 0x13, 0x15};
constexpr int kFastDecay[4] = {0x3f, 0x53, 0x67, 0x7b};
constexpr int kSlowGain[4] = {0x540, 0x4d8, 0x478, 0x410};
constexpr int kDbKnee[4] = {0x000, 0x700, 0x900, 0xb00};
constexpr int kFloor[8] = {0x2f0, 0x2b0, 0x270, 0x230, 0x1f0, 0x170, 0x0f0, -2048 /* 0xf800 */};
constexpr int kFastGain[8] = {0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400};

// the 50 bit allocation bands' first bins (and the end)
constexpr int kBandStart[51] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,  13,  14,  15,  16,
                                17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,  31,  34,  37,  40,  43,
                                46, 49, 55, 61, 67, 73, 79, 85, 97, 109, 121, 133, 157, 181, 205, 229, 253};
// the hearing threshold of each band at 48 kHz
constexpr int kHth[50] = {0x04d0, 0x04d0, 0x0440, 0x0400, 0x03e0, 0x03c0, 0x03b0, 0x03b0, 0x03a0, 0x03a0,
                          0x03a0, 0x03a0, 0x03a0, 0x0390, 0x0390, 0x0390, 0x0380, 0x0380, 0x0370, 0x0370,
                          0x0360, 0x0360, 0x0350, 0x0350, 0x0340, 0x0340, 0x0330, 0x0320, 0x0310, 0x0300,
                          0x02f0, 0x02f0, 0x02f0, 0x02f0, 0x0300, 0x0310, 0x0340, 0x0390, 0x03e0, 0x0420,
                          0x0460, 0x0490, 0x04a0, 0x0460, 0x0440, 0x0440, 0x0520, 0x0800, 0x0840, 0x0840};
// the log addition table (A/52 Table 7.14); entries past these are 0
constexpr uint8_t kLatab[] = {
    0x40, 0x3f, 0x3e, 0x3d, 0x3c, 0x3b, 0x3a, 0x39, 0x38, 0x37, 0x36, 0x35, 0x34, 0x34, 0x33, 0x32,
    0x31, 0x30, 0x2f, 0x2f, 0x2e, 0x2d, 0x2c, 0x2c, 0x2b, 0x2a, 0x29, 0x29, 0x28, 0x27, 0x26, 0x26,
    0x25, 0x24, 0x24, 0x23, 0x23, 0x22, 0x21, 0x21, 0x20, 0x20, 0x1f, 0x1e, 0x1e, 0x1d, 0x1d, 0x1c,
    0x1c, 0x1b, 0x1b, 0x1a, 0x1a, 0x19, 0x19, 0x18, 0x18, 0x17, 0x17, 0x16, 0x16, 0x15, 0x15, 0x15,
    0x14, 0x14, 0x13, 0x13, 0x13, 0x12, 0x12, 0x12, 0x11, 0x11, 0x11, 0x10, 0x10, 0x10, 0x0f, 0x0f,
    0x0f, 0x0e, 0x0e, 0x0e, 0x0d, 0x0d, 0x0d, 0x0d, 0x0c, 0x0c, 0x0c, 0x0c, 0x0b, 0x0b, 0x0b, 0x0b,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x09, 0x09, 0x09, 0x09, 0x09, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x05, 0x05,
    0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
    0x04, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x02, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01,
};
constexpr int kBapTab[64] = {0,  1,  1,  1,  1,  1,  2,  2,  3,  3,  3,  4,  4,  5,  5,  6,  6,  6,  6,  7,  7,  7,
                             7,  8,  8,  8,  8,  9,  9,  9,  9,  10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13,
                             13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15};
// mantissa bits by bap (1, 2 and 4 are grouped: counted apart)
constexpr int kMantBits[16] = {0, 0, 0, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16};
constexpr int kLevels[6] = {0, 3, 5, 7, 11, 15};

struct Tables {
    int latab[256];
    uint8_t band_of[256];
    float window[kHalf];
    float cosine[kHalf][kN];
    Tables() {
        for (int i = 0; i < 256; i++) latab[i] = i < int(sizeof kLatab) ? kLatab[i] : 0;
        for (int b = 0; b < 50; b++)
            for (int k = kBandStart[b]; k < kBandStart[b + 1]; k++) band_of[k] = uint8_t(b);
        for (int k = 253; k < 256; k++) band_of[k] = 49;
        // Kaiser-Bessel derived window, alpha 5, the standard's long window
        double kaiser[kHalf + 1], sum = 0;
        auto bessel0 = [](double x) {
            double s = 1, t = 1;
            for (int k = 1; k < 50; k++) {
                t *= (x / (2 * k)) * (x / (2 * k));
                s += t;
            }
            return s;
        };
        const double a = 5.0 * M_PI;
        for (int n = 0; n <= kHalf; n++) {
            const double r = 2.0 * n / kHalf - 1.0;
            kaiser[n] = bessel0(a * std::sqrt(std::max(0.0, 1.0 - r * r)));
            sum += kaiser[n];
        }
        double run = 0;
        for (int n = 0; n < kHalf; n++) {
            run += kaiser[n];
            window[n] = float(std::sqrt(run / sum));
        }
        // X[k] = -2/N sum x[n] cos(2 pi / 4N (2n + 1)(2k + 1) + pi / 4 (2k + 1))
        for (int k = 0; k < kHalf; k++)
            for (int n = 0; n < kN; n++)
                cosine[k][n] = float(-2.0 / kN *
                                     std::cos(2.0 * M_PI / (4.0 * kN) * (2 * n + 1) * (2 * k + 1) + M_PI / 4.0 * (2 * k + 1)));
    }
};
const Tables& T() {
    static const Tables* t = new Tables;
    return *t;
}

struct Bits {
    uint8_t* p;
    uint32_t pos = 0;  // bits written
    void Put(uint32_t v, int n) {
        for (int i = n - 1; i >= 0; i--) {
            if (v >> i & 1) p[pos >> 3] |= uint8_t(0x80 >> (pos & 7));
            pos++;
        }
    }
};

uint16_t Crc16(const uint8_t* d, uint32_t n) {  // x^16 + x^15 + x^2 + 1, MSB first, no init or final xor
    uint32_t crc = 0;
    for (uint32_t i = 0; i < n; i++) {
        crc ^= uint32_t(d[i]) << 8;
        for (int b = 0; b < 8; b++) crc = (crc & 0x8000) ? ((crc << 1) ^ 0x8005) : (crc << 1);
        crc &= 0xFFFF;
    }
    return uint16_t(crc);
}

// the decoder's bit allocation (A/52 7.2.2), for one channel's exponents: bap per bin
void BitAlloc(const uint8_t* exp, int end, bool lfe, int snroffset, uint8_t* bap) {
    const Tables& t = T();
    int psd[256], bndpsd[50], excite[50], mask[50];
    for (int k = 0; k < end; k++) psd[k] = 3072 - (int(exp[k]) << 7);
    const int bndend = t.band_of[end - 1] + 1;
    for (int b = 0, k = 0; b < bndend; b++) {
        int v = psd[k++];
        const int last = std::min(kBandStart[b + 1], end);
        for (; k < last; k++) {
            const int hi = std::max(v, psd[k]);
            const int adr = std::min(hi - ((v + psd[k] + 1) >> 1), 255);
            v = hi + t.latab[adr];
        }
        bndpsd[b] = v;
    }
    const int sdecay = kSlowDecay[kSdcycod], fdecay = kFastDecay[kFdcycod], sgain = kSlowGain[kSgaincod];
    const int fgain = kFastGain[kFgaincod], dbknee = kDbKnee[kDbpbcod], floor = kFloor[kFloorcod];
    auto lowcomp_of = [](int a, int b0, int b1, int band) {
        if (band < 7) {
            if (b0 + 256 == b1) a = 384;
            else if (b0 > b1) a = std::max(0, a - 64);
        } else if (band < 20) {
            if (b0 + 256 == b1) a = 320;
            else if (b0 > b1) a = std::max(0, a - 64);
        } else {
            a = std::max(0, a - 128);
        }
        return a;
    };
    int lowcomp = 0, fastleak = 0, slowleak = 0;
    lowcomp = lowcomp_of(lowcomp, bndpsd[0], bndpsd[1], 0);
    excite[0] = bndpsd[0] - fgain - lowcomp;
    lowcomp = lowcomp_of(lowcomp, bndpsd[1], bndpsd[2], 1);
    excite[1] = bndpsd[1] - fgain - lowcomp;
    int begin = 7;
    for (int b = 2; b < 7; b++) {
        if (!(lfe && b == 6)) lowcomp = lowcomp_of(lowcomp, bndpsd[b], bndpsd[b + 1], b);
        fastleak = bndpsd[b] - fgain;
        slowleak = bndpsd[b] - sgain;
        excite[b] = fastleak - lowcomp;
        if (!(lfe && b == 6) && bndpsd[b] <= bndpsd[b + 1]) {
            begin = b + 1;
            break;
        }
    }
    for (int b = begin; b < std::min(bndend, 22); b++) {
        if (!(lfe && b == 6)) lowcomp = lowcomp_of(lowcomp, bndpsd[b], bndpsd[b + 1], b);
        fastleak = std::max(fastleak - fdecay, bndpsd[b] - fgain);
        slowleak = std::max(slowleak - sdecay, bndpsd[b] - sgain);
        excite[b] = std::max(fastleak - lowcomp, slowleak);
    }
    for (int b = 22; b < bndend; b++) {
        fastleak = std::max(fastleak - fdecay, bndpsd[b] - fgain);
        slowleak = std::max(slowleak - sdecay, bndpsd[b] - sgain);
        excite[b] = std::max(fastleak, slowleak);
    }
    for (int b = 0; b < bndend; b++) {
        if (bndpsd[b] < dbknee) excite[b] += (dbknee - bndpsd[b]) >> 2;
        mask[b] = std::max(kHth[b], excite[b]);
    }
    for (int b = 0, k = 0; b < bndend; b++) {
        const int m = (std::max(mask[b] - snroffset - floor, 0) & 0x1FE0) + floor;
        const int last = std::min(kBandStart[b + 1], end);
        for (; k < last; k++) bap[k] = uint8_t(kBapTab[std::clamp((psd[k] - m) >> 5, 0, 63)]);
    }
}

// one block's mantissa bits for these baps (the groups of bap 1, 2 and 4 run on across the channels)
int MantissaBits(const uint8_t bap[6][256]) {
    int n1 = 0, n2 = 0, n4 = 0, bits = 0;
    for (int c = 0; c < 6; c++) {
        const int end = c < kFbw ? kFbwEnd : kLfeEnd;
        for (int k = 0; k < end; k++) {
            const int b = bap[c][k];
            if (b == 1) n1++;
            else if (b == 2) n2++;
            else if (b == 4) n4++;
            else bits += kMantBits[b];
        }
    }
    return bits + (n1 + 2) / 3 * 5 + (n2 + 2) / 3 * 7 + (n4 + 1) / 2 * 7;
}

int Quantize(float m, int bap) {  // m within -1..1 (exclusive)
    if (bap <= 5) {
        const int l = kLevels[bap];
        return std::clamp(int(std::floor((m * l + l) * 0.5f)), 0, l - 1);
    }
    const int q = bap == 14 ? 14 : bap == 15 ? 16 : bap - 1;
    const int top = 1 << (q - 1);
    return std::clamp(int(std::lround(m * top)), -top, top - 1) & ((1 << q) - 1);
}

}  // namespace

Ac3Encoder::Ac3Encoder() { T(); }

void Ac3Encoder::Encode(const float* in, uint8_t* out) {
    const Tables& t = T();
    // the transform: each channel's six blocks of 256 coefficients
    static thread_local float coef[6][kBlocks][kHalf];
    float block[kN];
    for (int c = 0; c < 6; c++) {
        const int bin = kFromBin[c];
        for (int b = 0; b < kBlocks; b++) {
            for (int n = 0; n < kHalf; n++) {
                block[n] = prev_[c][n] * t.window[n];
                const float x = in[(b * kHalf + n) * 6 + bin];
                prev_[c][n] = std::clamp(x, -1.0f, 1.0f);
                block[kHalf + n] = prev_[c][n] * t.window[kHalf - 1 - n];
            }
            for (int k = 0; k < kHalf; k++) {
                const float* cs = t.cosine[k];
                float s = 0;
                for (int n = 0; n < kN; n++) s += block[n] * cs[n];
                coef[c][b][k] = std::clamp(s, -0.999999f, 0.999999f);
            }
        }
    }
    // exponents: one set a channel for the frame, the smallest over its blocks (the largest coefficient), limited to
    // steps of 2 between neighbours (D15) and to 15 at bin 0
    uint8_t exp[6][256];
    for (int c = 0; c < 6; c++) {
        const int end = c < kFbw ? kFbwEnd : kLfeEnd;
        for (int k = 0; k < end; k++) {
            int e = 24;
            for (int b = 0; b < kBlocks; b++) {
                const float a = std::fabs(coef[c][b][k]);
                if (a <= 0) continue;
                int x;
                std::frexp(a, &x);  // a = f 2^x, f in [0.5, 1)
                e = std::min(e, std::clamp(-x, 0, 24));
            }
            exp[c][k] = uint8_t(e);
        }
        exp[c][0] = std::min<uint8_t>(exp[c][0], 15);
        for (int k = 1; k < end; k++) exp[c][k] = std::min<uint8_t>(exp[c][k], uint8_t(exp[c][k - 1] + 2));
        for (int k = end - 2; k >= 0; k--) exp[c][k] = std::min<uint8_t>(exp[c][k], uint8_t(exp[c][k + 1] + 2));
    }

    // the side information's bits, all but the mantissas (fixed for this layout)
    constexpr int kFbwGroups = (kFbwEnd - 1) / 3, kLfeGroups = 2;
    constexpr int kHead = 40 + 29;  // syncinfo, bsi
    constexpr int kBlock0 = 5 + 5 + 1 + 1 + 1 + 10 + 1 + 6 * kFbw + kFbw * (4 + 7 * kFbwGroups + 2) + (4 + 7 * kLfeGroups) +
                            (1 + 11) + (1 + 6 + 7 * kFbw + 7) + 1 + 1;
    constexpr int kBlockN = 5 + 5 + 1 + 1 + 10 + 1 + 1 + 1 + 1 + 1;
    constexpr int kTail = 1 + 1 + 16;  // auxdatae, crcrsv, crc2
    constexpr int kBudget = int(kFrameBytes) * 8 - kHead - kBlock0 - 5 * kBlockN - kTail;

    // the largest SNR offset whose mantissas fit (the same baps in all six blocks)
    uint8_t bap[6][256] = {};
    auto alloc = [&](int s) {
        const int snroffset = ((((s >> 4) - 15) << 4) + (s & 15)) << 2;
        for (int c = 0; c < 6; c++) BitAlloc(exp[c], c < kFbw ? kFbwEnd : kLfeEnd, c == kFbw, snroffset, bap[c]);
        return MantissaBits(bap) * kBlocks;
    };
    int lo = 0, hi = 1023;
    if (alloc(hi) <= kBudget) {
        lo = hi;
    } else {
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            (alloc(mid) <= kBudget ? lo : hi) = mid;
        }
    }
    alloc(lo);
    last_snr_ = lo;

    std::memset(out, 0, kFrameBytes);
    Bits w{out};
    w.Put(0x0B77, 16);
    w.Put(0, 16);  // crc1, below
    w.Put(0, 2);   // fscod 48 kHz
    w.Put(kFrmsizecod, 6);
    w.Put(8, 5);   // bsid
    w.Put(0, 3);   // bsmod: complete main
    w.Put(7, 3);   // acmod 3/2
    w.Put(0, 2);   // cmixlev -3 dB
    w.Put(0, 2);   // surmixlev -3 dB
    w.Put(1, 1);   // lfeon
    w.Put(31, 5);  // dialnorm -31 dB: no level change
    w.Put(0, 1);   // compre
    w.Put(0, 1);   // langcode
    w.Put(0, 1);   // audprodie
    w.Put(0, 1);   // copyrightb
    w.Put(1, 1);   // origbs
    w.Put(0, 1);   // timecod1e
    w.Put(0, 1);   // timecod2e
    w.Put(0, 1);   // addbsie
    for (int b = 0; b < kBlocks; b++) {
        for (int c = 0; c < kFbw; c++) w.Put(0, 1);  // blksw: long blocks
        for (int c = 0; c < kFbw; c++) w.Put(1, 1);  // dithflag
        w.Put(0, 1);                                 // dynrnge
        if (b == 0) {
            w.Put(1, 1);  // cplstre
            w.Put(0, 1);  // cplinu: no coupling
        } else {
            w.Put(0, 1);
        }
        for (int c = 0; c < kFbw; c++) w.Put(b == 0 ? 1 : 0, 2);  // chexpstr: D15 in block 0, then reused
        w.Put(b == 0 ? 1 : 0, 1);                                  // lfeexpstr
        if (b == 0) {
            for (int c = 0; c < kFbw; c++) w.Put(kChbwcod, 6);
            for (int c = 0; c < kFbw; c++) {
                w.Put(exp[c][0], 4);
                for (int g = 0; g < kFbwGroups; g++) {
                    int d[3];
                    for (int j = 0; j < 3; j++) d[j] = exp[c][g * 3 + j + 1] - exp[c][g * 3 + j] + 2;
                    w.Put(uint32_t(d[0] * 25 + d[1] * 5 + d[2]), 7);
                }
                w.Put(0, 2);  // gainrng
            }
            w.Put(exp[kFbw][0], 4);
            for (int g = 0; g < kLfeGroups; g++) {
                int d[3];
                for (int j = 0; j < 3; j++) d[j] = exp[kFbw][g * 3 + j + 1] - exp[kFbw][g * 3 + j] + 2;
                w.Put(uint32_t(d[0] * 25 + d[1] * 5 + d[2]), 7);
            }
            w.Put(1, 1);  // baie
            w.Put(kSdcycod, 2);
            w.Put(kFdcycod, 2);
            w.Put(kSgaincod, 2);
            w.Put(kDbpbcod, 2);
            w.Put(kFloorcod, 3);
            w.Put(1, 1);  // snroffste
            w.Put(uint32_t(lo >> 4), 6);
            for (int c = 0; c < kFbw + 1; c++) {
                w.Put(uint32_t(lo & 15), 4);
                w.Put(kFgaincod, 3);
            }
        } else {
            w.Put(0, 1);  // baie
            w.Put(0, 1);  // snroffste
        }
        w.Put(0, 1);  // deltbaie
        w.Put(0, 1);  // skiple
        // mantissas; the grouped ones go out where their group's first one falls, the group filled in as it comes
        struct Group {
            uint32_t at = 0;  // bit position of its code
            int n = 0, code = 0;
        } g1, g2, g4;
        auto grouped = [&](Group& g, int size, int levels, int bits, int q) {
            if (g.n == 0) {
                g.at = w.pos;
                w.pos += bits;
                g.code = 0;
            }
            g.code = g.code * levels + q;
            if (++g.n == size) {
                Bits at{out, g.at};
                at.Put(uint32_t(g.code), bits);
                g.n = 0;
            }
        };
        for (int c = 0; c < 6; c++) {
            const int end = c < kFbw ? kFbwEnd : kLfeEnd;
            for (int k = 0; k < end; k++) {
                const int ba = bap[c][k];
                if (!ba) continue;
                const float m = std::ldexp(coef[c][b][k], exp[c][k]);
                const int q = Quantize(m, ba);
                if (ba == 1) grouped(g1, 3, 3, 5, q);
                else if (ba == 2) grouped(g2, 3, 5, 7, q);
                else if (ba == 4) grouped(g4, 2, 11, 7, q);
                else w.Put(uint32_t(q), kMantBits[ba]);
            }
        }
        // a group not filled: the rest of it zero (level 0 is the most negative; any value decodes, unused)
        auto finish = [&](Group& g, int size, int levels, int bits) {
            if (!g.n) return;
            while (g.n < size) g.code *= levels, g.n++;
            Bits at{out, g.at};
            at.Put(uint32_t(g.code), bits);
        };
        finish(g1, 3, 3, 5);
        finish(g2, 3, 5, 7);
        finish(g4, 2, 11, 7);
        if (b == 1) block1_end_ = int(w.pos);
    }
    // auxdata (padding), auxdatae, crcrsv, crc2
    last_bits_ = int(w.pos);
    w.pos = kFrameBytes * 8 - 18;
    w.Put(0, 1);
    w.Put(0, 1);
    // crc2 over the last 3/8 of the frame, then crc1 so that the first 5/8 after the sync word checks to zero
    constexpr uint32_t k58 = ((kFrameBytes / 2 >> 1) + (kFrameBytes / 2 >> 3)) * 2;
    const uint16_t crc2 = Crc16(out + k58, kFrameBytes - k58 - 2);
    out[kFrameBytes - 2] = uint8_t(crc2 >> 8), out[kFrameBytes - 1] = uint8_t(crc2);
    uint32_t x = Crc16(out + 2, k58 - 2);  // with crc1 0
    // crc1 c must satisfy c(z) z^(8 (k58 - 4) + 16) = x (mod P): divide x by z that many times
    for (uint32_t i = 0; i < 8 * (k58 - 4) + 16; i++) {
        if (x & 1) x ^= 0x18005;
        x >>= 1;
    }
    out[2] = uint8_t(x >> 8), out[3] = uint8_t(x);
}

void Iec61937Ac3(const uint8_t* frame, uint32_t bytes, int16_t* out) {
    std::memset(out, 0, Ac3Encoder::kFrameSamples * 2 * sizeof(int16_t));
    out[0] = int16_t(0xF872);  // Pa
    out[1] = int16_t(0x4E1F);  // Pb
    out[2] = 0x0001;           // Pc: AC-3, bsmod 0
    out[3] = int16_t(bytes * 8);  // Pd: the burst's length in bits
    for (uint32_t i = 0; i + 1 < bytes && 4 + i / 2 < Ac3Encoder::kFrameSamples * 2; i += 2)
        out[4 + i / 2] = int16_t(uint16_t(frame[i]) << 8 | frame[i + 1]);
}

}  // namespace audio
