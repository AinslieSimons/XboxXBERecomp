#pragma once
#include <cstdint>
#include <vector>

namespace audio {

// A small AC-3 (Dolby Digital, ATSC A/52) encoder for 5.1 at 48 kHz, 640 kbit/s, for an output that carries only a
// bitstream onward (a TV's HDMI ARC to a receiver). Long blocks only, no coupling, each channel's exponents sent once a
// frame (D15) and reused by its other five blocks, the frame's bits shared out by one SNR offset. Written from the
// standard; no code of another encoder.
class Ac3Encoder {
public:
    static constexpr uint32_t kFrameSamples = 1536;  // per channel
    static constexpr uint32_t kFrameBytes = 2560;    // 640 kbit/s at 48 kHz
    Ac3Encoder();
    // in: kFrameSamples frames of 6 interleaved channels in the Xbox's mix bin order (front left, front right, centre,
    // LFE, back left, back right), each within -1..1; out: one frame of kFrameBytes
    void Encode(const float* in, uint8_t* out);
    // the frame's SNR offset as chosen (csnroffst x 16 + fsnroffst), for tests
    int last_snr() const { return last_snr_; }
    int last_bits() const { return last_bits_; }      // bits used before the padding (at most kFrameBytes x 8 - 18)
    int block1_end() const { return block1_end_; }    // where block 1 ended (at most 5/8 of the frame)

private:
    float prev_[6][256] = {};  // each AC-3 channel's last 256 input samples (the next block's first half)
    int last_snr_ = 0, last_bits_ = 0, block1_end_ = 0;
};

// IEC 61937 (S/PDIF, HDMI) burst for one AC-3 frame: 1536 frames of 16 bit stereo (Pa Pb Pc Pd, the frame's words, then
// zeros), as the sample values to send
void Iec61937Ac3(const uint8_t* frame, uint32_t bytes, int16_t* out);

}  // namespace audio
