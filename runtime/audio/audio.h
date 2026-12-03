#pragma once
#include <cstdint>
#include <functional>

namespace audio {

constexpr uint32_t kRate = 48000;

// the platform output pulls interleaved float frames from render, channels 2 (left, right) or 6 (5.1 in the Xbox's mix
// bin order: front left, front right, centre, LFE, back left, back right), and may change between pulls
void StartOutput(std::function<void(float* out, uint32_t frames, uint32_t channels)> render);

}  // namespace audio
