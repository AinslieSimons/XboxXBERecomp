#pragma once
#include <cstdint>
#include <vector>

namespace audio {

// DSI3DL2LISTENER: an I3DL2 environment, as a title gives IDirectSound_SetI3DL2Listener (levels in mB, times in s)
struct I3dl2 {
    int32_t room = -10000, room_hf = 0;
    float rolloff = 0, decay = 1.49f, decay_hf = 0.83f;
    int32_t reflections = -2602;
    float reflections_delay = 0.007f;
    int32_t reverb = 200;
    float reverb_delay = 0.011f, diffusion = 100, density = 100, hf_reference = 5000;
};

// a street around the listener, as a title measures it: early reflections placed by its walls and a late tail set by its
// shape, in place of the preset's fixed early taps and its decay, level and delay (the preset's room level, high cut and
// diffusion stay). Taps glide to new delays and gains, so walls passing by slide rather than click
struct Street {
    static constexpr int kMaxTaps = 24;
    bool on = false;
    int taps = 0;
    float delay[kMaxTaps] = {};  // seconds after the sound
    float gain[kMaxTaps] = {};   // linear, on the reverb's input after the room level
    float pan[kMaxTaps] = {};    // -1 left, 0 both, 1 right
    float dark[kMaxTaps] = {};   // its high cut, 0 none to 0.9 (a one pole's coefficient: each bounce loses the highs)
    float decay = 1, decay_hf = 0.8f, reverb_delay = 0.03f;
    int32_t reverb = -1000;      // the late tail's level, mB
};

// The APU's I3DL2 reverb (an effect in the title's DSP image, fed by mix bin 10) done on the host: the room level and
// its high cut, early reflections after reflections_delay, and late reverb after reverb_delay more from a feedback delay
// network whose lines decay in decay seconds (decay x decay_hf at hf_reference). Mono in, stereo out, at kRate.
class Reverb {
public:
    Reverb();
    void Set(const I3dl2& p);
    void SetStreet(const Street& s);  // s.on false: the preset's own taps and tail again
    // adds the reverb of in (frames samples) to out (interleaved stereo)
    void Process(const float* in, float* out, uint32_t frames);

private:
    void Apply();
    I3dl2 base_;
    Street street_;
    float tap_d_[Street::kMaxTaps] = {}, tap_g_[Street::kMaxTaps] = {};  // the street taps now (delay in frames, gain)
    float tap_dt_[Street::kMaxTaps] = {}, tap_gt_[Street::kMaxTaps] = {}, tap_l_[Street::kMaxTaps] = {}, tap_r_[Street::kMaxTaps] = {};
    float tap_el_[Street::kMaxTaps] = {}, tap_er_[Street::kMaxTaps] = {};  // each ear's extra delay (frames): the far ear later
    float tap_lt_[Street::kMaxTaps] = {}, tap_rt_[Street::kMaxTaps] = {}, tap_elt_[Street::kMaxTaps] = {}, tap_ert_[Street::kMaxTaps] = {};
    // (the pan and the ears' delays glide to these with the gain, so a wall changing sides neither clicks nor jumps)
    float tap_k_[Street::kMaxTaps] = {}, tap_lp_[Street::kMaxTaps][2] = {};  // the high cut and its state per ear
    float late_at_ = 0;  // late_delay_ glided (the street moves it with each new probe: a step would click)
    float street_now_ = 0;  // 0 the preset's taps, 1 the street's: a crossfade when the street mode turns on or off
    static constexpr int kLines = 8, kTaps = 6, kDiffusers = 4;
    std::vector<float> pre_;  // the input, for the reflections' and the late reverb's delays
    uint32_t pre_at_ = 0;
    std::vector<float> line_[kLines];
    uint32_t line_at_[kLines] = {}, line_len_[kLines] = {};
    float line_damp_[kLines] = {}, line_lp_[kLines] = {}, line_gain_[kLines] = {};
    std::vector<float> diff_[kDiffusers];
    uint32_t diff_at_[kDiffusers] = {};
    float diff_coef_ = 0.6f;
    float room_ = 0, room_lp_ = 0, room_damp_ = 0;
    float refl_gain_ = 0, late_gain_ = 0;
    uint32_t refl_delay_ = 0, late_delay_ = 0;
    // the levels glide to new settings, as the title blends between presets
    float room_now_ = 0, refl_now_ = 0, late_now_ = 0;
};

}  // namespace audio
