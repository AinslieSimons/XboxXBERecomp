// DirectSound (XDK 5849) on a host software mixer. Buffers and streams are read from guest memory as they play.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <string>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "app/app.h"
#include "audio/audio.h"
#include "audio/reverb.h"
#include "xbe/xbe.h"
#include "xdk/hle.h"
#include "xdk/layout.h"

using namespace kernel;

namespace kernel {
extern const xbe::Image* g_image;
}
namespace dispatch {
X86Func* Find(uint32_t guest);
}

// configs written before the SDK knew the name
#ifndef SYM_CDirectSoundStream_SetMode
#define SYM_CDirectSoundStream_SetMode FFFFFF70
#define HAS_CDirectSoundStream_SetMode 0
#endif
#ifndef SYM_CDirectSoundStream_SetRolloffCurve
#define SYM_CDirectSoundStream_SetRolloffCurve FFFFFF71
#define HAS_CDirectSoundStream_SetRolloffCurve 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetMode
#define SYM_IDirectSoundBuffer_SetMode FFFFFF40
#define HAS_IDirectSoundBuffer_SetMode 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetConeOrientation
#define SYM_IDirectSoundBuffer_SetConeOrientation FFFFFF41
#define HAS_IDirectSoundBuffer_SetConeOrientation 0
#endif
#ifndef SYM_IDirectSoundBuffer_Use3DVoiceData
#define SYM_IDirectSoundBuffer_Use3DVoiceData FFFFFF53
#define HAS_IDirectSoundBuffer_Use3DVoiceData 0
#endif
#ifndef SYM_IDirectSoundStream_Use3DVoiceData
#define SYM_IDirectSoundStream_Use3DVoiceData FFFFFF54
#define HAS_IDirectSoundStream_Use3DVoiceData 0
#endif
#ifndef SYM_IDirectSoundBuffer_Set3DVoiceData
#define SYM_IDirectSoundBuffer_Set3DVoiceData FFFFFF55
#define HAS_IDirectSoundBuffer_Set3DVoiceData 0
#endif
#ifndef SYM_IDirectSoundStream_Set3DVoiceData
#define SYM_IDirectSoundStream_Set3DVoiceData FFFFFF56
#define HAS_IDirectSoundStream_Set3DVoiceData 0
#endif
#ifndef SYM_IDirectSound_CreateSoundStream
#define SYM_IDirectSound_CreateSoundStream FFFFFF42
#define HAS_IDirectSound_CreateSoundStream 0
#endif
#ifndef SYM_IDirectSoundBuffer_GetVoiceProperties
#define SYM_IDirectSoundBuffer_GetVoiceProperties FFFFFF43
#define HAS_IDirectSoundBuffer_GetVoiceProperties 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetConeAngles
#define SYM_IDirectSoundBuffer_SetConeAngles FFFFFF44
#define HAS_IDirectSoundBuffer_SetConeAngles 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetConeOutsideVolume
#define SYM_IDirectSoundBuffer_SetConeOutsideVolume FFFFFF45
#define HAS_IDirectSoundBuffer_SetConeOutsideVolume 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetDopplerFactor
#define SYM_IDirectSoundBuffer_SetDopplerFactor FFFFFF46
#define HAS_IDirectSoundBuffer_SetDopplerFactor 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetEG
#define SYM_IDirectSoundBuffer_SetEG FFFFFF47
#define HAS_IDirectSoundBuffer_SetEG 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetLFO
#define SYM_IDirectSoundBuffer_SetLFO FFFFFF48
#define HAS_IDirectSoundBuffer_SetLFO 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetPitch
#define SYM_IDirectSoundBuffer_SetPitch FFFFFF49
#define HAS_IDirectSoundBuffer_SetPitch 0
#endif
#ifndef SYM_IDirectSoundStream_FlushEx
#define SYM_IDirectSoundStream_FlushEx FFFFFF4A
#define HAS_IDirectSoundStream_FlushEx 0
#endif
#ifndef SYM_IDirectSoundStream_GetVoiceProperties
#define SYM_IDirectSoundStream_GetVoiceProperties FFFFFF4B
#define HAS_IDirectSoundStream_GetVoiceProperties 0
#endif
#ifndef SYM_IDirectSoundStream_SetLFO
#define SYM_IDirectSoundStream_SetLFO FFFFFF4C
#define HAS_IDirectSoundStream_SetLFO 0
#endif
#ifndef SYM_IDirectSoundStream_SetOutputBuffer
#define SYM_IDirectSoundStream_SetOutputBuffer FFFFFF4D
#define HAS_IDirectSoundStream_SetOutputBuffer 0
#endif
#ifndef SYM_IDirectSoundStream_SetPitch
#define SYM_IDirectSoundStream_SetPitch FFFFFF4E
#define HAS_IDirectSoundStream_SetPitch 0
#endif
#ifndef SYM_XAudioSetEffectData
#define SYM_XAudioSetEffectData FFFFFF4F
#define HAS_XAudioSetEffectData 0
#endif
#ifndef SYM_XAudioCalculatePitch
#define SYM_XAudioCalculatePitch FFFFFF50
#define HAS_XAudioCalculatePitch 0
#endif
#ifndef SYM_XAudioCreatePcmFormat
#define SYM_XAudioCreatePcmFormat FFFFFF51
#define HAS_XAudioCreatePcmFormat 0
#endif
#ifndef SYM_XAudioCreateAdpcmFormat
#define SYM_XAudioCreateAdpcmFormat FFFFFF52
#define HAS_XAudioCreateAdpcmFormat 0
#endif
#ifndef SYM_IDirectSound_SynchPlayback
#define SYM_IDirectSound_SynchPlayback FFFFFF00
#define HAS_IDirectSound_SynchPlayback 0
#endif
#ifndef SYM_IDirectSound_DownloadEffectsImage
#define SYM_IDirectSound_DownloadEffectsImage FFFFFF01
#define HAS_IDirectSound_DownloadEffectsImage 0
#endif
#ifndef SYM_IDirectSound_GetEffectData
#define SYM_IDirectSound_GetEffectData FFFFFF02
#define HAS_IDirectSound_GetEffectData 0
#endif
#ifndef SYM_IDirectSound_CommitEffectData
#define SYM_IDirectSound_CommitEffectData FFFFFF03
#define HAS_IDirectSound_CommitEffectData 0
#endif
#ifndef SYM_IDirectSound_GetOutputLevels
#define SYM_IDirectSound_GetOutputLevels FFFFFF04
#define HAS_IDirectSound_GetOutputLevels 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetPlayRegion
#define SYM_IDirectSoundBuffer_SetPlayRegion FFFFFF05
#define HAS_IDirectSoundBuffer_SetPlayRegion 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetAllParameters
#define SYM_IDirectSoundBuffer_SetAllParameters FFFFFF06
#define HAS_IDirectSoundBuffer_SetAllParameters 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetFormat
#define SYM_IDirectSoundBuffer_SetFormat FFFFFF07
#define HAS_IDirectSoundBuffer_SetFormat 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetOutputBuffer
#define SYM_IDirectSoundBuffer_SetOutputBuffer FFFFFF08
#define HAS_IDirectSoundBuffer_SetOutputBuffer 0
#endif
#ifndef SYM_IDirectSoundBuffer_SetRolloffCurve
#define SYM_IDirectSoundBuffer_SetRolloffCurve FFFFFF09
#define HAS_IDirectSoundBuffer_SetRolloffCurve 0
#endif
#ifndef SYM_IDirectSoundBuffer_StopEx
#define SYM_IDirectSoundBuffer_StopEx FFFFFF0A
#define HAS_IDirectSoundBuffer_StopEx 0
#endif
#ifndef SYM_IDirectSoundBuffer_PlayEx
#define SYM_IDirectSoundBuffer_PlayEx FFFFFF0D
#define HAS_IDirectSoundBuffer_PlayEx 0
#endif
#ifndef SYM_IDirectSoundBuffer_Pause
#define SYM_IDirectSoundBuffer_Pause FFFFFF0E
#define HAS_IDirectSoundBuffer_Pause 0
#endif
#ifndef SYM_DirectSoundGetSampleTime
#define SYM_DirectSoundGetSampleTime FFFFFF0F
#define HAS_DirectSoundGetSampleTime 0
#endif
#ifndef SYM_DirectSoundUseLightHRTF
#define SYM_DirectSoundUseLightHRTF FFFFFF0B
#define HAS_DirectSoundUseLightHRTF 0
#endif
#ifndef SYM_CDirectSoundStream_SetDopplerFactor
#define SYM_CDirectSoundStream_SetDopplerFactor FFFFFF10
#define HAS_CDirectSoundStream_SetDopplerFactor 0
#endif
#ifndef SYM_IDirectSoundStream_SetEG
#define SYM_IDirectSoundStream_SetEG FFFFFF0C
#define HAS_IDirectSoundStream_SetEG 0
#endif

namespace {

constexpr uint32_t kStreamVtable = SYM(DSound_StreamVtable);  // CDirectSoundStream XMediaObject vtable
constexpr uint32_t kStreamVtable2 = SYM(DSound_StreamVtable2);
constexpr uint32_t kPacketPending = 0x8000000A, kFlushed = 0x80004004;  // E_PENDING, E_ABORT

struct Packet {
    uint32_t data, size, completed_ptr, status_ptr, context;
    uint32_t used = 0;
};

struct Voice {
    uint32_t obj = 0;
    bool stream = false;
    int refs = 1;
    // format
    uint16_t tag = 1, channels = 1, bits = 16, align = 2;
    uint32_t rate = 48000;
    // buffer
    // play region in bytes from data, loop region in bytes from the play region
    uint32_t data = 0, bytes = 0, loop_start = 0, loop_len = 0, play_start = 0, play_len = 0;
    uint32_t owned = 0;  // memory the library made for the buffer
    bool playing = false, looping = false, paused = false;
    bool sync = false;  // held until IDirectSound_SynchPlayback
    uint32_t hold = 0;  // stream: output frames still to wait before it is first heard (kStartHold)
    bool active = false, ending = false;  // stream: took a packet since it went quiet, quiet again once they run out
    double pos = 0;  // frames
    uint32_t freq = 0;
    // the frames it advanced per output frame at the end of the last block it was mixed in; 0 none. The title sets
    // pitches at 50 Hz and the mixer reads them once a block, so a voice glides from this to the new step across a
    // block rather than stepping its pitch at the block's first sample (engine sweeps, Doppler)
    double step_was = 0;
    // a stream's last sample of the packet it finished last, by channel: the sample before its next packet's first,
    // for the 4 point interpolation (Render); held until the stream runs dry or is flushed
    float tail_s[6] = {};
    bool tail_ok = false;
    // an FX-in buffer (DSBCAPS_FXIN): it plays mix bin fxin as the DSP image left it, from its creation until stopped
    int fxin = -1;
    bool stopped = false;
    float fx_was[8] = {};  // its sends to bins an FX-in voice plays, by slot, at the end of the last block
    // stream
    uint32_t max_packets = 1, callback = 0, context = 0;
    std::deque<Packet> packets;
    // levels
    float volume = 1, headroom = 1;
    uint8_t nbins = 0, bin[8] = {};
    int32_t bin_mb[32] = {};  // by mix bin
    std::vector<float> curve;  // rolloff
    bool is3d = false;
    uint32_t mode = 0;  // DS3DMODE: 1 head relative, 2 disabled
    uint32_t out = 0;   // the submix buffer it plays into (SetOutputBuffer), 0 its own mix bins
    float p[3] = {}, min_dist = 1, max_dist = 1e9f;
    // SetFilter's low pass (DSFILTER_MODE_DLS2, or MULTI's first section), a state variable filter. Once set it keeps
    // running: its tuning (g, k) glides to the title's and its output fades in and out (mix), as steps in either click
    bool filtered = false;                // SetFilter has turned it on at some time
    float lp_g = 0, lp_k = 1, lp_g_to = 0, lp_k_to = 1;
    float lp_mix = 0, lp_mix_to = 0;      // 0 the voice as it is, 1 filtered
    float lp_s[6][2] = {};
    // the parametric EQ (modes 2 and 3): a peak or dip, y = x + G band(x), band the unit peak band pass
    bool eq = false;                      // SetFilter has turned it on at some time
    float eq_g = 0, eq_k = 1, eq_g_to = 0, eq_k_to = 1, eq_gain = 0, eq_gain_to = 0;
    float eq_s[6][2] = {};
    // Levels change between the mixer's blocks, so a voice starting, stopping or moving its level at once steps the
    // waveform at a block's first sample, which crackles when many loud effects come and go (live, 1024 frame blocks).
    // The APU ramps such changes; here a voice glides from the levels it was mixed at last (g_was, mixed_in), a new one
    // fades in over kFadeIn frames and a stopped buffer plays on, fading, for tail frames.
    float g_was[6][6] = {}, reverb_was = 0;  // by voice channel and output channel
    uint64_t mixed_in = 0;  // the block it was last mixed in (0: none)
    uint32_t tail = 0;
    // ADPCM block cache
    int64_t block = -1;
    int16_t decoded[65 * 8];
};

struct Done {
    uint32_t voice, callback, context, packet_context, status;
};

std::recursive_mutex g_lock;
// T9's measure: how long the title's calls wait for g_lock (the mixer holds it for each whole block), and how long a
// block holds it. Logged every 5 s with XBE_DSOUND_LOG (Render).
struct LockStats {
    std::atomic<uint64_t> calls{0}, waited{0}, wait_ns{0}, wait_max_ns{0}, hold_ns{0}, hold_max_ns{0}, long_holds{0};
    uint64_t blocks = 0, held_ns = 0, held_max_ns = 0, render_wait_max_ns = 0;  // the mixer's thread only
};
LockStats g_lock_stats;
std::atomic<int> g_lock_waiters{0};  // the title's calls waiting for g_lock now: the mixer lets them in between pieces
uint64_t SteadyNs() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
// g_lock for a call from the title: taken at once if free (or held by this thread), else timed
class GuestLock {
public:
    GuestLock() : l_(g_lock, std::try_to_lock) {
        g_lock_stats.calls.fetch_add(1, std::memory_order_relaxed);
        if (l_.owns_lock()) return;
        const uint64_t t0 = SteadyNs();
        g_lock_waiters.fetch_add(1, std::memory_order_relaxed);
        l_.lock();
        g_lock_waiters.fetch_sub(1, std::memory_order_relaxed);
        const uint64_t ns = SteadyNs() - t0;
        g_lock_stats.waited.fetch_add(1, std::memory_order_relaxed);
        g_lock_stats.wait_ns.fetch_add(ns, std::memory_order_relaxed);
        uint64_t m = g_lock_stats.wait_max_ns.load(std::memory_order_relaxed);
        while (ns > m && !g_lock_stats.wait_max_ns.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {}
        got_ = SteadyNs();
    }
    // how long the call held it (a nested one counts inside its outer one too)
    ~GuestLock() {
        const uint64_t ns = SteadyNs() - got_;
        g_lock_stats.hold_ns.fetch_add(ns, std::memory_order_relaxed);
        if (ns > 200000) g_lock_stats.long_holds.fetch_add(1, std::memory_order_relaxed);
        uint64_t m = g_lock_stats.hold_max_ns.load(std::memory_order_relaxed);
        while (ns > m && !g_lock_stats.hold_max_ns.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {}
    }

private:
    std::unique_lock<std::recursive_mutex> l_;
    uint64_t got_ = SteadyNs();
};
std::map<uint32_t, Voice> g_voices;
float g_listener[3] = {}, g_front[3] = {0, 0, 1}, g_top[3] = {0, 1, 0};
// mix bin 10 (DSMIXBIN_I3DL2): the APU's I3DL2 reverb, on the host (audio/reverb.cpp), set by IDirectSound_SetI3DL2Listener.
// XBE_DSOUND_NO_REVERB=1 leaves it out (the bin then unheard, as before).
constexpr uint32_t kReverbBin = 10;
audio::Reverb g_reverb;
std::vector<float> g_reverb_in;
bool ReverbOn() {
    static const bool on = [] {
        const char* e = std::getenv("XBE_DSOUND_NO_REVERB");
        return !(e && *e && *e != '0');
    }();
    return on;
}
// FX-in voices: the bins they play (this block), those bins' sums, the bins' headroom (IDirectSound_SetMixBinHeadroom,
// the APU's shift of a bin's sum; none set: the library's default) and the image's effects (their input and output
// bins and state words, SetEffectData written into them), the ones that work a bin in place run by app dsp_effect.
// XBE_DSOUND_NO_FX=1: FX-in voices left silent and their bins heard as effect sends, as before.
uint32_t g_fx_taken = 0;
std::vector<float> g_fx_in[32];
int8_t g_bin_headroom[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                             -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
struct FxEffect {
    int in = -1, out = -1;
    std::vector<int32_t> state;
};
std::vector<FxEffect> g_effects;
bool FxOn() {
    static const bool on = [] {
        const char* e = std::getenv("XBE_DSOUND_NO_FX");
        return !(e && *e && *e != '0');
    }();
    return on;
}
float BinGain(uint32_t b) {
    const int h = b < 32 && g_bin_headroom[b] >= 0 ? g_bin_headroom[b] : int(XDK_DSound_MixBinHeadroom);
    return 1.0f / float(1u << std::clamp(h, 0, 7));
}
bool FxTaken(uint32_t b) { return b < 32 && (g_fx_taken >> b) & 1; }

// The engine cut-out watch (always on, a line only when it trips): an FX-in voice's bin fed by voices that sound, but
// nothing of it reaching the speakers for 0.3 s (the voice paused or held, its levels at nothing, or the effect's
// output silent), or its senders sending yet feeding silence. The line gives the FX-in voice's state and its senders',
// and another when it is heard again, so a run that hits the cut-out says why without anyone timing it.
struct FxWatch {
    uint32_t senders = 0;
    float send_sum = 0, pre_rms = 0, post_rms = 0;
    uint64_t bad_since = 0;  // output frames, 0 heard
    bool told = false;
    const char* why = "";
};
FxWatch g_fx_watch[32];

// XBE_DSOUND_FX_WAV=name (testing): for each bin an FX-in voice plays, beside the executable unless a path,
//   name_b<bin>.wav  32 bit float stereo at kRate: left the bin as the voices mixed it, right after the image's effect
//   name_b<bin>.csv  a line a mixer block: its first sample's time, frames, the voices sending to the bin and their summed
//                    send gain, the most any of them also plays dry (its own speaker bins: a clean copy beside the
//                    effect's), the bin's peak and RMS before and after, the jump into the block's first sample and
//                    the largest step inside it (before and after), the FX-in voice's left and right gain and reverb send
//   name_voices.txt  once a second, every voice sending to such a bin: its rate, frequency, step, send and dry gains
struct FxCapture {
    FILE* wav = nullptr;
    FILE* csv = nullptr;
    uint32_t bytes = 0;
    float last_in = 0, last_out = 0;
    uint32_t senders = 0;
    float send_sum = 0, dry_max = 0, fxin_l = 0, fxin_r = 0, fxin_rv = 0;
};
const char* FxCaptureName() {
    static const char* name = [] {
        const char* e = std::getenv("XBE_DSOUND_FX_WAV");
        return e && *e ? e : nullptr;
    }();
    return name;
}
std::filesystem::path CapturePath(const std::string& file) {
    std::filesystem::path p = file;
    return p.is_relative() ? app::ExeDir() / p : p;
}
FxCapture g_fx_cap[32];
uint64_t g_fx_cap_time = 0;  // output frames mixed so far
FILE* g_fx_cap_voices = nullptr;
void FxCaptureWrite(uint32_t b, const float* pre, const float* post, uint32_t frames) {
    FxCapture& c = g_fx_cap[b];
    if (!c.wav) {
        const std::string base = std::string(FxCaptureName()) + "_b" + std::to_string(b);
        c.wav = std::fopen(CapturePath(base + ".wav").string().c_str(), "wb");
        c.csv = std::fopen(CapturePath(base + ".csv").string().c_str(), "w");
        if (!c.wav || !c.csv) return;
        std::fprintf(c.csv, "time,frames,senders,send_sum,dry_max,pre_peak,pre_rms,post_peak,post_rms,pre_jump,pre_step,"
                            "post_jump,post_step,fxin_l,fxin_r,fxin_reverb\n");
        LOGR("dsound: capturing mix bin %u before and after its effect to %s.wav and .csv", b, CapturePath(base).string().c_str());
    }
    std::vector<float> st(size_t(frames) * 2);
    double e0 = 0, e1 = 0;
    float p0 = 0, p1 = 0, s0 = 0, s1 = 0;
    for (uint32_t i = 0; i < frames; i++) {
        st[i * 2] = pre[i], st[i * 2 + 1] = post[i];
        e0 += double(pre[i]) * pre[i], e1 += double(post[i]) * post[i];
        p0 = std::max(p0, std::fabs(pre[i])), p1 = std::max(p1, std::fabs(post[i]));
        if (i) s0 = std::max(s0, std::fabs(pre[i] - pre[i - 1])), s1 = std::max(s1, std::fabs(post[i] - post[i - 1]));
    }
    const float j0 = frames ? std::fabs(pre[0] - c.last_in) : 0, j1 = frames ? std::fabs(post[0] - c.last_out) : 0;
    if (frames) c.last_in = pre[frames - 1], c.last_out = post[frames - 1];
    std::fseek(c.wav, 44 + long(c.bytes), SEEK_SET);
    std::fwrite(st.data(), 4, st.size(), c.wav);
    c.bytes += uint32_t(st.size() * 4);
    auto u32 = [](uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = uint8_t(v >> (8 * i)); };
    uint8_t h[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 16, 0, 0, 0, 3, 0, 2, 0};
    u32(h + 4, 36 + c.bytes);
    u32(h + 24, audio::kRate);
    u32(h + 28, audio::kRate * 8);
    h[32] = 8, h[34] = 32;
    std::memcpy(h + 36, "data", 4);
    u32(h + 40, c.bytes);
    std::fseek(c.wav, 0, SEEK_SET);
    std::fwrite(h, 1, 44, c.wav);
    const double n = std::max<uint32_t>(frames, 1);
    std::fprintf(c.csv, "%llu,%u,%u,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                 (unsigned long long)g_fx_cap_time, frames, c.senders, c.send_sum, c.dry_max, p0, std::sqrt(e0 / n), p1,
                 std::sqrt(e1 / n), j0, s0, j1, s1, c.fxin_l, c.fxin_r, c.fxin_rv);
    static uint64_t flushed = 0;
    if (g_fx_cap_time - flushed >= audio::kRate) {
        flushed = g_fx_cap_time;
        std::fflush(c.wav);
        std::fflush(c.csv);
    }
}
// a voice's sample between two of its frames: 4 point, 3rd order Hermite (Catmull-Rom) through the frames before and
// after, which pass much less of the images and aliases a pitched voice makes than a straight line between the two.
// XBE_DSOUND_LINEAR=1: the straight line, as before.
bool LinearResample() {
    static const bool on = [] {
        const char* e = std::getenv("XBE_DSOUND_LINEAR");
        return e && *e && *e != '0';
    }();
    return on;
}
inline float Hermite(float p0, float p1, float p2, float p3, float t) {
    const float c1 = 0.5f * (p2 - p0), c2 = p0 - 2.5f * p1 + 2.0f * p2 - 0.5f * p3, c3 = 0.5f * (p3 - p0) + 1.5f * (p1 - p2);
    return ((c3 * t + c2) * t + c1) * t + p1;
}
float g_rolloff = 1;  // the listener's rolloff factor (IDirectSound_SetRolloffFactor): 1 halves the level each doubling
// Completed packets' callbacks, run as the XDK runs them: in DirectSoundDoWork on the title's thread, so they never
// overlap the title's own stream code. A stream flushed or released runs its own at once, before it is gone.
std::deque<Done> g_done;
std::condition_variable_any g_done_cv;
thread_local std::vector<Done> t_flushed;  // run by the STREAM call that flushed them, once g_lock is let go
std::atomic<int64_t> g_pumped{0};          // the last DirectSoundDoWork, steady ms
bool g_started = false;
uint32_t g_ds = 0;

float Db(int32_t hundredths) { return hundredths <= -10000 ? 0.0f : std::pow(10.0f, hundredths / 2000.0f); }

uint32_t FramesOf(const Voice& v, uint32_t bytes) {
    if (v.tag == 0x69) return bytes / (36u * v.channels) * 64;  // WAVE_FORMAT_XBOX_ADPCM
    return bytes / std::max<uint32_t>(v.align, 1);
}
uint32_t BytesOf(const Voice& v, uint32_t frames) {
    if (v.tag == 0x69) return frames / 64 * 36 * v.channels;
    return frames * v.align;
}

const int kIndex[16] = {-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8};
const int kStep[89] = {7,     8,     9,     10,    11,    12,    13,    14,    16,    17,    19,    21,    23,    25,    28,
                       31,    34,    37,    41,    45,    50,    55,    60,    66,    73,    80,    88,    97,    107,   118,
                       130,   143,   157,   173,   190,   209,   230,   253,   279,   307,   337,   371,   408,   449,   494,
                       544,   598,   658,   724,   796,   876,   963,   1060,  1166,  1282,  1411,  1552,  1707,  1878,  2066,
                       2272,  2499,  2749,  3024,  3327,  3660,  4026,  4428,  4871,  5358,  5894,  6484,  7132,  7845,  8630,
                       9493,  10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};

// one 36 byte per channel IMA block, the voice plays 64 of its 65 frames
void DecodeBlock(const uint8_t* b, int ch, int16_t* out) {
    for (int c = 0; c < ch; c++) {
        int pred = int16_t(b[c * 4] | b[c * 4 + 1] << 8), idx = std::min<int>(b[c * 4 + 2], 88);
        out[c] = int16_t(pred);
        const uint8_t* d = b + ch * 4;
        for (int k = 0; k < 8; k++)
            for (int j = 0; j < 8; j++) {
                int n = (d[(k * ch + c) * 4 + j / 2] >> ((j & 1) * 4)) & 15;
                int step = kStep[idx], diff = step >> 3;
                if (n & 1) diff += step >> 2;
                if (n & 2) diff += step >> 1;
                if (n & 4) diff += step;
                pred = std::clamp(n & 8 ? pred - diff : pred + diff, -32768, 32767);
                idx = std::clamp(idx + kIndex[n], 0, 88);
                out[(1 + k * 8 + j) * ch + c] = int16_t(pred);
            }
    }
}

// sample of channel c at frame f of memory starting at data
float Sample(Voice& v, uint32_t data, uint32_t f, int c) {
    c = std::min<int>(c, v.channels - 1);
    const uint8_t* p = static_cast<const uint8_t*>(HostPtr(data));
    if (v.tag == 0x69) {
        int64_t at = int64_t(data) + int64_t(f / 64) * 36 * v.channels;
        if (at != v.block) {
            DecodeBlock(static_cast<const uint8_t*>(HostPtr(uint32_t(at))), std::min<int>(v.channels, 8), v.decoded);
            v.block = at;
        }
        return v.decoded[(f % 64) * v.channels + c] / 32768.0f;
    }
    if (v.bits == 8) return (p[f * v.align + c] - 128) / 128.0f;
    int16_t s;
    std::memcpy(&s, p + f * v.align + c * 2, 2);
    return s / 32768.0f;
}

void Complete(Voice& v, Packet& pk, uint32_t status) {
    if (pk.completed_ptr) W32(pk.completed_ptr, status == 0 ? pk.size : pk.used);
    if (pk.status_ptr) W32(pk.status_ptr, status);
    if (v.callback) {
        g_done.push_back({v.obj, v.callback, v.context, pk.context, status});
        g_done_cv.notify_one();
    } else if (pk.context) {
        if (ObjectRef e = FromHandle(pk.context)) SetEvent(*e);
    }
}

// the bins' headroom as the library's DirectSoundCreate leaves it (the APU shifts each bin's sum down by it)
constexpr float kMixBinGain = 1.0f / float(1u << XDK_DSound_MixBinHeadroom);

// gain of voice channel c on host left and right, for up to kMixChannels channels. A hardware voice holds two channels
// and owns a run of slots, which alternate left and right; a buffer of more channels is several voices, each its
// share of the slots. With no bins listed a mono or stereo voice plays front left and right, one of more channels its
// channels to front left, front right, centre, LFE, back left and back right in turn (EoN's driving missions mix
// their music and speech into one 6 channel buffer, the speech in the centre).
constexpr uint32_t kMixChannels = 6;
// The output: 2 channels (left, right: the speaker bins folded down, as below) or 6, the console's 5.1 in its mix bin
// order (front left, front right, centre, LFE, back left, back right: DSMIXBIN 0-5), each bin on its own channel.
// The platform output says which on every pull (audio::StartOutput); gains are kept for all 6, the stereo mix using 2.
constexpr uint32_t kOut = 6;
uint32_t g_out_ch = 2;  // this block's (RenderPiece)
Voice* Find(uint32_t obj);

// what a bin's senders play beside it, for app fx_source: their sends and direct levels, as squares summed over a
// block, and the loudest sender's filters; and the ratios of the block before, to glide from
struct FxBeside {
    double send = 0, speaker[kOut] = {}, reverb = 0;  // speaker: each output channel's direct level
    float loudest = 0, lp_g = 0, lp_k = 1, lp_mix = 0, eq_g = 0, eq_k = 1, eq_gain = 0;
    float was[kOut + 1] = {};  // the speakers' ratios, then the reverb's
    float reverb_scale = 1;
};
FxBeside g_beside[32];
// the title's level for what a voice plays beside its effect bin (app sender_dry_level), 1 for none
float SenderDryLevel(const Voice& v) {
    if (!app::kGame.sender_dry_level || !g_fx_taken) return 1.0f;
    for (uint32_t s = 0; s < v.nbins; s++) {
        const uint32_t b = v.bin[s];
        if (b >= 32 || v.bin_mb[b] <= -10000 || !((g_fx_taken >> b) & 1)) continue;
        const float l = app::kGame.sender_dry_level(b);
        if (l != 1.0f) return std::clamp(l, 0.0f, 1.0f);
    }
    return 1.0f;
}
// a voice's sends to the bins FX-in voices play, by mix bin slot: the gain into that bin's sum (its level, the voice's
// volume and headroom, the bin's headroom) and the voice channel the slot carries, as Levels lays the slots out
// the title's level for a voice by the mix bins it sends to (app sender_level), 1 for none
float SenderLevel(const Voice& v) {
    if (!app::kGame.sender_level) return 1.0f;
    for (uint32_t s = 0; s < v.nbins; s++) {
        const uint32_t b = v.bin[s];
        if (b >= 32 || v.bin_mb[b] <= -10000) continue;
        const float l = app::kGame.sender_level(b);
        if (l != 1.0f) return std::max(l, 0.0f);
    }
    return 1.0f;
}

uint32_t FxSends(const Voice& v, float gain[8], uint8_t chan[8]) {
    if (!g_fx_taken || !v.nbins || v.fxin >= 0) return 0;
    const uint32_t channels = std::min<uint32_t>(std::max<uint32_t>(v.channels, 1), kMixChannels);
    const uint32_t n = std::min<uint32_t>(v.nbins, 8), voices = (channels - 1) / 2 + 1;
    const uint32_t per = std::max<uint32_t>(n / voices, 2);
    uint32_t any = 0;
    const float level = SenderLevel(v);
    for (uint32_t s = 0; s < n; s++) {
        gain[s] = 0;
        chan[s] = 0;
        const uint32_t b = v.bin[s];
        if (!FxTaken(b) || v.bin_mb[b] <= -10000) continue;
        const uint32_t c = channels == 1 ? 0 : (s / per) * 2 + (s % per) % 2;
        if (c >= channels) continue;
        chan[s] = uint8_t(c);
        gain[s] = Db(v.bin_mb[b]) * v.volume * v.headroom * BinGain(b) * level;
        any++;
    }
    return any;
}

// reverb (when asked): the voice's send to the reverb (mix bin 10), its channels summed
void Levels(Voice& v, float g[kMixChannels][kOut], float* reverb = nullptr) {
    if (reverb) *reverb = 0;
    // into a submix buffer: the voice's own level, then the buffer's (its volume, mix bins and 3D place) for every channel,
    // a mix of all the voice's channels in the buffer's one
    if (v.out && v.out != v.obj) {
        Voice* to = Find(v.out);
        if (to && to->out != v.obj) {
            float into[kMixChannels][kOut];
            const uint32_t self = v.out;
            v.out = 0;  // a chain of submixes is followed one step
            Levels(*to, into, reverb);  // the buffer's send to the reverb, the voice's share of it below
            v.out = self;
            const uint32_t channels = std::min<uint32_t>(std::max<uint32_t>(v.channels, 1), kMixChannels);
            const float own = v.volume * v.headroom / float(channels);
            for (uint32_t c = 0; c < kMixChannels; c++)
                for (uint32_t o = 0; o < kOut; o++) g[c][o] = c < channels ? own * into[0][o] : 0;
            if (reverb) *reverb *= v.volume * v.headroom;
            return;
        }
    }
    static const uint8_t kDefault[kMixChannels] = {0, 1, 2, 3, 4, 5};
    const uint8_t* bin = v.nbins ? v.bin : kDefault;
    const uint32_t channels = std::min<uint32_t>(std::max<uint32_t>(v.channels, 1), kMixChannels);
    uint32_t n = v.nbins ? v.nbins : std::max<uint32_t>(channels, 2), voices = (channels - 1) / 2 + 1;
    uint32_t per = std::max<uint32_t>(n / voices, 2), step = channels == 1 ? 1 : 2;
    // an audible speaker bin: the effect sends are left out (their effects are not modelled). With none, the sends stand
    // in for what the effects would put out: PGR2's radio goes to FXSEND 14 alone, its speaker bins at -10000, and the
    // DSP image plays it into the speakers. Heard dry, left and right kept, at the title's send_level (app.h).
    // XBE_DSOUND_MUTE_BIN=b (testing): a voice sending to mix bin b is not heard (24: PGR2's race radio)
    static const int mute_bin = [] {
        const char* e = std::getenv("XBE_DSOUND_MUTE_BIN");
        return e && *e ? std::atoi(e) : -1;
    }();
    if (mute_bin >= 0 && v.nbins)
        for (uint32_t s = 0; s < n; s++)
            if (bin[s] == mute_bin && v.bin_mb[bin[s]] > -10000) {
                std::memset(g, 0, sizeof(float) * kMixChannels * kOut);
                return;  // the reverb send stays 0
            }
    bool speakers = false;
    for (uint32_t s = 0; s < n; s++) speakers |= bin[s] < 10 && bin[s] != 3 && (!v.nbins || v.bin_mb[bin[s]] > -10000);
    const bool sends_stereo = !speakers && channels == 2;
    const float send_level = !speakers && app::kGame.send_level ? std::clamp(app::kGame.send_level(), 0.0f, 1.0f) : 1.0f;
    float (*const level_of)() = v.stream && v.tag == 1 ? app::kGame.pcm_stream_level : app::kGame.other_voice_level;
    const float stream_level = (level_of ? level_of() : 1.0f) * SenderLevel(v);
    const bool surround = g_out_ch == 6;
    if (surround) {
        // 5.1: every speaker bin on its own channel, the LFE too, nothing folded; the crosstalk bins (6-9) on the front
        // and back pairs. With no audible speaker bin (the LFE counts here) the effect sends stand in on the front pair,
        // as in stereo
        bool heard = false;
        for (uint32_t s = 0; s < n; s++) heard |= bin[s] < 10 && (!v.nbins || v.bin_mb[bin[s]] > -10000);
        const bool sends_front = !heard && channels == 2;
        const float sl = !heard && app::kGame.send_level ? std::clamp(app::kGame.send_level(), 0.0f, 1.0f) : 1.0f;
        static constexpr uint8_t kSpeakerOf[10] = {0, 1, 2, 3, 4, 5, 0, 1, 4, 5};
        for (uint32_t c = 0; c < kMixChannels; c++) {
            for (uint32_t o = 0; o < kOut; o++) g[c][o] = 0;
            if (c >= channels) continue;
            uint32_t first = (c / 2) * per, last = first + per;
            for (uint32_t s = first + (channels == 1 ? 0 : c % 2); s < last && s < n; s += step) {
                uint32_t b = bin[s];
                if (heard && b > 9) continue;  // effect sends
                if (FxTaken(b)) continue;
                if (b == kReverbBin && ReverbOn()) continue;
                float x = Db(v.bin_mb[b]) * v.volume * v.headroom * kMixBinGain * sl * stream_level;
                if (!heard) {
                    if (sends_front) g[c][c] = std::max(g[c][c], x);
                    else g[c][0] = std::max(g[c][0], x), g[c][1] = std::max(g[c][1], x);
                    continue;
                }
                const uint32_t o = kSpeakerOf[b];
                g[c][o] = std::max(g[c][o], x);
            }
        }
    }
    for (uint32_t c = 0; c < kMixChannels && !surround; c++) {
        for (uint32_t o = 0; o < kOut; o++) g[c][o] = 0;
        if (c >= channels) continue;
        // its voice's slots, its own lane of them
        uint32_t first = (c / 2) * per, last = first + per;
        for (uint32_t s = first + (channels == 1 ? 0 : c % 2); s < last && s < n; s += step) {
            uint32_t b = bin[s];
            if (speakers && (b == 3 || b > 9)) continue;  // sub and effect sends
            if (FxTaken(b)) continue;                       // played by its FX-in voice (Render)
            if (b == kReverbBin && ReverbOn()) continue;  // the reverb's own (below)
            // the centre and the back pair folded into left and right 3 dB down, as a stereo downmix of 5.1 does
            const float fold = b == 2 || (speakers && (b == 4 || b == 5)) ? 0.707f : 1.0f;
            float x = Db(v.bin_mb[b]) * v.volume * v.headroom * fold * kMixBinGain * send_level * stream_level;
            // even bins are left, odd right, 2 is the centre; effect sends standing in: each channel on its own side
            if (sends_stereo) {
                g[c][c] = std::max(g[c][c], x);
                continue;
            }
            if (!speakers || b == 2 || !(b & 1)) g[c][0] = std::max(g[c][0], x);
            if (!speakers || b == 2 || (b & 1)) g[c][1] = std::max(g[c][1], x);
        }
    }
    if (reverb && ReverbOn())
        for (uint32_t s = 0; s < n; s++)
            if (bin[s] == kReverbBin && v.bin_mb[kReverbBin] > -10000) {
                *reverb = Db(v.bin_mb[kReverbBin]) * v.volume * v.headroom * kMixBinGain * stream_level;
                break;
            }
    if (!v.is3d || v.mode == 2) return;
    bool rel = v.mode == 1;  // the position is already in listener space
    float d[3] = {v.p[0], v.p[1], v.p[2]};
    for (int i = 0; i < 3 && !rel; i++) d[i] -= g_listener[i];
    float dist = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    float att = 1;
    if (dist > v.min_dist && v.curve.empty()) {
        // DirectSound's rolloff: min / (min + rolloff x (distance - min)), as far as the maximum distance
        att = v.min_dist / (v.min_dist + g_rolloff * (std::min(dist, v.max_dist) - v.min_dist));
    } else if (dist > v.min_dist && v.max_dist > v.min_dist) {
        // points spread evenly from min to max distance, 1.0 at min
        float at = (std::min(dist, v.max_dist) - v.min_dist) / (v.max_dist - v.min_dist) * v.curve.size();
        size_t i = std::min(size_t(at), v.curve.size() - 1);
        float from = i ? v.curve[i - 1] : 1.0f;
        att = from + (v.curve[i] - from) * (at - i);
    }
    float right[3] = {g_top[1] * g_front[2] - g_top[2] * g_front[1], g_top[2] * g_front[0] - g_top[0] * g_front[2],
                      g_top[0] * g_front[1] - g_top[1] * g_front[0]};
    float side = rel ? d[0] : d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
    float pan = dist > 1e-3f ? side / dist : 0.0f;
    if (app::kGame.sound_x_left) pan = -pan;
    const float to_left = att * std::min(1.0f, 1.0f - pan), to_right = att * std::min(1.0f, 1.0f + pan);
    for (uint32_t c = 0; c < kMixChannels; c++) {
        g[c][0] *= to_left;
        g[c][1] *= to_right;
        g[c][2] *= att, g[c][3] *= att;  // centre and LFE (0 in stereo)
        g[c][4] *= to_left;
        g[c][5] *= to_right;
    }
    if (reverb) *reverb *= att;
}

// DSFILTERDESC: mode, Q coefficient, 4 coefficients. The APU's DLS2 low pass (modes 1 and 3) takes its cutoff as
// FC = 4096 log2(2 sin(pi f / 48000)), 16 bits signed (0 is 8 kHz), and its resonance as K = 32768 10^(-Q / 20), Q the
// peak in dB at the cutoff; PGR2 works both out itself (0x126E40, 0x126EA0). The parametric EQ (mode 2, MULTI's second
// section): coefficient 2 its centre in the same FC form, coefficient 3 its gain, the Q coefficient its Q. PGR2 builds
// them at 0x126F80 from a sound's own settings (frequency, gain g, Q): the gain word 16383 g for g >= 0, else
// 0xC000 - 8192 g, read here as a signed 2.14 fraction G, the peak 1 + G (0x3FFF about +6 dB, 0xC000 a full dip); Q 0
// as 0.7. The APU's own curve is not documented, so the shape is a stand-in (an SVF peak); PGR2's one use (two sounds,
// G 0.6 at about 300 Hz, Q 1) is a +4 dB low mid lift.
void SetFilter(Voice& v, uint32_t desc) {
    const uint32_t mode = desc ? R32(desc) : 0, q = desc ? R32(desc + 4) : 0;
    uint32_t c[4] = {};
    for (int i = 0; i < 4 && desc; i++) c[i] = R32(desc + 8 + i * 4);
    static const bool off = [] {  // XBE_DSOUND_NO_FILTER=1: voices unfiltered, as before (to compare)
        const char* e = std::getenv("XBE_DSOUND_NO_FILTER");
        return e && *e && *e != '0';
    }();
    auto tan_of = [](uint32_t word) {  // the FC form to tan(pi fc / fs)
        const float f = std::min(1.0f, std::exp2(float(int16_t(word & 0xFFFF)) / 4096.0f));  // 2 sin(pi fc / fs)
        return std::tan(3.14159265f * std::min(0.49f, std::asin(f / 2) / 3.14159265f));
    };
    const bool eq = !off && (mode == 2 || mode == 3) && (c[3] & 0xFFFF);
    if (eq) {
        LOG_FIRST(4, "dsound: filter %08X mode %u: EQ at FC %04X gain %04X Q %u", v.obj, mode, c[2] & 0xFFFF, c[3] & 0xFFFF, q);
        v.eq_gain_to = std::clamp(float(int16_t(c[3] & 0xFFFF)) / 16384.0f, -1.0f, 1.0f);
        v.eq_g_to = tan_of(c[2]);
        v.eq_k_to = 1 / (q ? std::min(float(q), 20.0f) : 0.7f);
        if (!v.eq) v.eq_g = v.eq_g_to, v.eq_k = v.eq_k_to, v.eq_gain = 0;  // the first tuning at once, its gain fading in
        v.eq = true;
    } else {
        v.eq_gain_to = 0;  // fades out; the section keeps its last tuning
    }
    const bool on = !off && (mode == 1 || mode == 3);
    v.lp_mix_to = on ? 1.0f : 0.0f;
    if (!on) return;  // fades out; the filter keeps its last tuning
    const float f = std::min(1.0f, std::exp2(float(int16_t(c[0] & 0xFFFF)) / 4096.0f));  // 2 sin(pi fc / fs)
    const float fc = std::asin(f / 2) / 3.14159265f;                                       // the cutoff over fs
    const float k = std::clamp(float(c[1] & 0xFFFF) / 32768.0f, 0.05f, 2.0f);              // 1 / Q: the damping
    const float g = std::tan(3.14159265f * fc);
    v.lp_g_to = g;
    v.lp_k_to = k;
    if (!v.filtered) v.lp_g = g, v.lp_k = k;  // the first tuning at once (its output fades in)
    v.filtered = true;
}

// A stream is heard from its first packet, at the volume and mix bins it has then; PGR2 sends a race's ambience its
// first packets and only on its next frame the volume it starts at (-10000, faded in later), so the first piece of
// it played at full level and stopped: a click as every race starts (a recorded run, 2026-12-05: 20 ms at -53 dB,
// silence either side). A starting stream waits two frames' time before it is heard, for the title's settings.
constexpr uint32_t kStartHold = 1536;  // output frames: 32 ms

// a stream goes quiet: the synch hold ends, a started one loses its pause as well
void Deactivate(Voice& v) {
    v.sync = false;
    if (v.active) v.active = v.paused = v.ending = false;
}

// XBE_DSOUND_LOG=1 (read once: the calls that log run often on the game's threads)
bool DsoundLog() {
    static const bool on = [] {
        const char* e = std::getenv("XBE_DSOUND_LOG");
        return e && *e && *e != '0';
    }();
    return on;
}

void FxWatchCheck(const Voice& v, const float g[kMixChannels][kOut], float rv) {
    FxWatch& w = g_fx_watch[v.fxin];
    constexpr float kSounds = 0.003f;  // about -50 dBFS: a bin carrying an engine
    const char* why = nullptr;
    if (w.senders && w.pre_rms > kSounds) {
        if (v.paused) why = "the FX-in voice is paused";
        else if (v.sync) why = "the FX-in voice is held for SynchPlayback";
        else if (g[0][0] + g[0][1] + g[0][2] + g[0][4] + g[0][5] < 0.01f) why = "the FX-in voice's levels are at nothing";
        else if (w.post_rms < w.pre_rms * 0.001f) why = "the effect's output is silent";
    } else if (w.senders && w.send_sum > 0.05f && w.pre_rms < 1e-5f) {
        why = "its senders send but feed silence";
    }
    const uint64_t now = g_fx_cap_time + 1;
    static int lines = 0;
    if (!why) {
        if (w.told && lines < 200) {
            lines++;
            LOGR("dsound: watch: bin %d heard again at %.2f s, after %.2f s (%s)", v.fxin, double(now) / audio::kRate,
                 double(now - w.bad_since) / audio::kRate, w.why);
        }
        w.bad_since = 0, w.told = false;
        return;
    }
    if (!w.bad_since || std::strcmp(why, w.why) != 0) w.bad_since = now, w.told = false, w.why = why;
    if (w.told || now - w.bad_since < audio::kRate * 3 / 10 || lines >= 200) return;
    w.told = true;
    lines++;
    char b[2048];
    int k = std::snprintf(b, sizeof b,
                          "dsound: watch: bin %d unheard since %.2f s: %s. FX-in %08X %s%s%s%s vol %.3f head %.3f bin gain %.3f "
                          "levels %.3f/%.3f reverb %.3f 3d %d mode %u at %.1f %.1f %.1f (listener %.1f %.1f %.1f) dist %.1f-%.1f, "
                          "bins",
                          v.fxin, double(w.bad_since) / audio::kRate, why, v.obj, v.playing ? "playing" : "not playing",
                          v.stopped ? " stopped" : "", v.paused ? " paused" : "", v.sync ? " sync" : "", v.volume, v.headroom,
                          BinGain(uint32_t(v.fxin)), g[0][0], g[0][1], rv, int(v.is3d), v.mode, v.p[0], v.p[1], v.p[2],
                          g_listener[0], g_listener[1], g_listener[2], v.min_dist, v.max_dist);
    for (uint32_t i = 0; i < v.nbins && k < int(sizeof b) - 32; i++)
        k += std::snprintf(b + k, sizeof b - k, " %u:%d", v.bin[i], v.bin_mb[v.bin[i]]);
    k += std::snprintf(b + k, sizeof b - std::min<size_t>(k, sizeof b), "; bin: %u senders, send %.3f, rms %.4f in, %.4f out; senders:",
                       w.senders, w.send_sum, w.pre_rms, w.post_rms);
    for (auto& [obj, s] : g_voices) {
        if (s.fxin >= 0 || k >= int(sizeof b) - 120) continue;
        bool to = false;
        for (uint32_t i = 0; i < std::min<uint32_t>(s.nbins, 8); i++) to |= s.bin[i] == uint32_t(v.fxin) && s.bin_mb[s.bin[i]] > -10000;
        if (!to || s.paused || s.sync || (!s.stream && !s.playing)) continue;
        k += std::snprintf(b + k, sizeof b - k, " [%08X tag %X freq %u vol %.3f %s%s]", obj, s.tag, s.freq, s.volume,
                           s.stream ? "stream" : "buffer", s.filtered ? " filtered" : "");
    }
    LOGR("%s", b);
}

void RenderPiece(float* out, uint32_t frames, uint32_t oc) {
    std::memset(out, 0, size_t(frames) * oc * sizeof(float));
    const uint64_t asked = SteadyNs();
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    const uint64_t got = SteadyNs();
    struct Held {  // the block's time holding the lock, counted as it ends
        uint64_t got;
        ~Held() {
            const uint64_t ns = SteadyNs() - got;
            g_lock_stats.blocks++, g_lock_stats.held_ns += ns, g_lock_stats.held_max_ns = std::max(g_lock_stats.held_max_ns, ns);
        }
    } held{got};
    g_lock_stats.render_wait_max_ns = std::max(g_lock_stats.render_wait_max_ns, got - asked);
    const bool log_voices = DsoundLog();
    static uint64_t rendered = 0;
    if (log_voices && (rendered += frames) >= uint64_t(audio::kRate) * 5) {
        rendered = 0;
        uint32_t n = 0;
        std::string top;
        for (auto& [obj, v] : g_voices) {
            if (v.paused || v.sync || (!v.stream && !v.playing)) continue;
            n++;
            float g[kMixChannels][kOut];
            Levels(v, g);
            // a channel's left/right gains; a stereo voice's second channel too (its first is mostly left only)
            float sum = 0;
            for (uint32_t c = 0; c < std::min<uint32_t>(v.channels, 2); c++) sum = std::max(sum, g[c][0] + g[c][1]);
            if (sum > 0.25f && top.size() < 900) {
                char b[200];
                int k = std::snprintf(b, sizeof b, " [%08X tag %X %uch %uHz freq %u vol %.2f head %.2f gain %.2f/%.2f", obj, v.tag,
                                      v.channels, v.rate, v.freq, v.volume, v.headroom, g[0][0], g[0][1]);
                if (v.channels > 1) k += std::snprintf(b + k, sizeof b - k, " %.2f/%.2f", g[1][0], g[1][1]);
                if (v.is3d) k += std::snprintf(b + k, sizeof b - k, " 3d mode %u at %.1f %.1f %.1f", v.mode, v.p[0], v.p[1], v.p[2]);
                // into a 3D submix buffer: where it is, as the title gave it (mode 1 head relative: +x right, +z ahead)
                if (const Voice* to = v.out ? Find(v.out) : nullptr)
                    k += std::snprintf(b + k, sizeof b - k, " into %08X mode %u at %.1f %.1f %.1f", v.out, to->mode, to->p[0],
                                       to->p[1], to->p[2]);
                std::snprintf(b + std::min<int>(k, int(sizeof b) - 2), 2, "]");
                top += b;
            }
        }
        LOGR("dsound: %u voices playing, loud:%s", n, top.c_str());  // asked for: in release logs too
        {
            LockStats& ls = g_lock_stats;
            const uint64_t calls = ls.calls.exchange(0), waited = ls.waited.exchange(0), wait_ns = ls.wait_ns.exchange(0),
                           wait_max = ls.wait_max_ns.exchange(0), hold_ns = ls.hold_ns.exchange(0),
                           hold_max = ls.hold_max_ns.exchange(0), long_holds = ls.long_holds.exchange(0);
            LOGR("dsound: lock: %llu title calls, %llu waited (%.2f%%), %.2f ms waiting in all, longest %.3f ms; mixer: %llu "
                 "pieces of %u frames, held %.3f ms on average, longest %.3f ms, its own longest wait %.3f ms; the title's calls held "
                 "it %.2f ms in all, longest %.3f ms, %llu over 0.2 ms",
                 (unsigned long long)calls, (unsigned long long)waited, calls ? 100.0 * double(waited) / double(calls) : 0.0,
                 double(wait_ns) / 1e6, double(wait_max) / 1e6, (unsigned long long)ls.blocks, frames,
                 ls.blocks ? double(ls.held_ns) / double(ls.blocks) / 1e6 : 0.0, double(ls.held_max_ns) / 1e6,
                 double(ls.render_wait_max_ns) / 1e6, double(hold_ns) / 1e6, double(hold_max) / 1e6,
                 (unsigned long long)long_holds);
            ls.blocks = ls.held_ns = ls.held_max_ns = ls.render_wait_max_ns = 0;
        }
        // XBE_DSOUND_LOG=2: every stream holding packets, whatever its level (a stream that plays nothing audible)
        static const bool all = [] {
            const char* e = std::getenv("XBE_DSOUND_LOG");
            return e && *e == '2';
        }();
        for (auto& [obj, v] : g_voices) {
            if (!all || !v.stream || v.packets.empty()) continue;
            float g[kMixChannels][kOut];
            Levels(v, g);
            std::string bins;
            for (uint32_t b = 0; b < v.nbins; b++) bins += " " + std::to_string(v.bin[b]) + ":" + std::to_string(v.bin_mb[v.bin[b]]);
            LOGR("dsound:   stream %08X tag %X %u ch %uHz freq %u vol %.3f head %.2f gain %.3f/%.3f %s%s%s packets %zu bins%s", obj,
                 v.tag, v.channels, v.rate, v.freq, v.volume, v.headroom, g[0][0], g[0][1], v.paused ? "paused " : "",
                 v.sync ? "sync " : "", v.active ? "active" : "idle", v.packets.size(), bins.c_str());
        }
    }
    // XBE_DSOUND_SOLO_TAG=format tag, XBE_DSOUND_SOLO=voice object (hex): only those voices mixed, to hear (or record with
    // the harness's WAV) one sound alone
    static const long solo_tag = [] {
        const char* e = std::getenv("XBE_DSOUND_SOLO_TAG");
        return e ? std::strtol(e, nullptr, 0) : -1L;
    }();
    static const uint32_t solo_obj = [] {
        const char* e = std::getenv("XBE_DSOUND_SOLO");
        return e ? uint32_t(std::strtoul(e, nullptr, 16)) : 0u;
    }();
    static uint64_t block = 0;
    block++;
    // the output's channels changed (a device with 5.1 came or went): every voice starts afresh, fading in
    if (oc != g_out_ch) block++;
    g_out_ch = oc;
    const bool reverb = ReverbOn();
    if (reverb) g_reverb_in.assign(frames, 0.0f);
    constexpr uint32_t kFadeIn = 64, kFadeOut = 96;  // frames: 1.3 and 2 ms
    g_fx_taken = 0;
    if (FxOn())
        for (auto& [obj, v] : g_voices)
            if (v.fxin >= 0 && v.fxin < 32 && !v.stopped) g_fx_taken |= 1u << v.fxin;
    for (uint32_t b = 0; b < 32; b++)
        if (FxTaken(b)) g_fx_in[b].assign(frames, 0.0f);
    // the effect working each such bin in place, for app fx_send
    int bin_fx[32];
    std::fill(std::begin(bin_fx), std::end(bin_fx), -1);
    if (g_fx_taken && app::kGame.fx_send)
        for (uint32_t e = 0; e < g_effects.size(); e++)
            if (g_effects[e].in >= 0 && g_effects[e].in == g_effects[e].out && FxTaken(uint32_t(g_effects[e].in)))
                bin_fx[g_effects[e].in] = int(e);
    const bool capture = g_fx_taken && FxCaptureName();
    static uint64_t voices_listed = 0;
    const bool list_voices = capture && g_fx_cap_time - voices_listed >= audio::kRate;
    if (list_voices) {
        voices_listed = g_fx_cap_time;
        if (!g_fx_cap_voices)
            g_fx_cap_voices = std::fopen(CapturePath(std::string(FxCaptureName()) + "_voices.txt").string().c_str(), "w");
        if (g_fx_cap_voices) std::fprintf(g_fx_cap_voices, "t %.2f s\n", double(g_fx_cap_time) / audio::kRate);
    }
    for (FxWatch& w : g_fx_watch) w.senders = 0, w.send_sum = 0;
    for (FxBeside& b : g_beside) {
        b.send = b.reverb = 0, b.loudest = 0;
        for (double& o : b.speaker) o = 0;
    }
    if (capture)
        for (uint32_t b = 0; b < 32; b++) {
            FxCapture& c = g_fx_cap[b];
            c.senders = 0, c.send_sum = c.dry_max = c.fxin_l = c.fxin_r = c.fxin_rv = 0;
        }
    for (auto& [obj, v] : g_voices) {
        if (v.fxin >= 0) continue;  // mixed from its bin below
        if (v.paused || v.sync || (!v.stream && !v.playing && !v.tail)) continue;
        if (v.hold) {  // a stream just started: not heard yet (kStartHold), nor moved on
            v.hold = v.hold > frames ? v.hold - frames : 0;
            continue;
        }
        if (solo_tag >= 0 && long(v.tag) != solo_tag) continue;
        if (solo_obj && obj != solo_obj) continue;
        float g[kMixChannels][kOut], rv = 0;
        Levels(v, g, reverb ? &rv : nullptr);
        if (g_fx_taken && app::kGame.fx_source) {
            float into[8];
            uint8_t channel[8];
            if (FxSends(v, into, channel))
                for (uint32_t k = 0; k < std::min<uint32_t>(v.nbins, 8); k++) {
                    const uint32_t b = v.bin[k];
                    if (!(into[k] > 0) || !FxTaken(b)) continue;
                    FxBeside& to = g_beside[b];
                    to.send += double(into[k]) * into[k];
                    for (uint32_t o = 0; o < kOut; o++) to.speaker[o] += double(g[channel[k]][o]) * g[channel[k]][o];
                    to.reverb += double(rv) * rv;
                    if (into[k] > to.loudest) {
                        to.loudest = into[k];
                        to.lp_g = v.lp_g_to, to.lp_k = v.lp_k_to, to.lp_mix = v.filtered ? v.lp_mix_to : 0;
                        to.eq_g = v.eq_g_to, to.eq_k = v.eq_k_to, to.eq_gain = v.eq ? v.eq_gain_to : 0;
                    }
                }
        }
        if (const float beside = SenderDryLevel(v); beside != 1.0f) {
            for (auto& channel : g)
                for (float& o : channel) o *= beside;
            rv *= beside;
        }
        // the levels at the block's start: the last block's end, or silence for a voice not mixed then
        float g0[kMixChannels][kOut] = {};
        const bool fresh = v.mixed_in + 1 != block;
        const float rv0 = fresh ? 0.0f : v.reverb_was;
        if (!fresh) std::memcpy(g0, v.g_was, sizeof g0);
        std::memcpy(v.g_was, g, sizeof g);
        v.reverb_was = rv;
        const bool sends = rv > 0 || rv0 > 0;
        // into the FX-in voices' bins: from the last block's gains, or silence for a voice not mixed then
        float fx1[8] = {}, fx0[8] = {};
        uint8_t fxc[8] = {};
        const uint32_t nfx = FxSends(v, fx1, fxc), slots = std::min<uint32_t>(v.nbins, 8);
        // its sends to a bin app fx_send works go to its own block first
        static std::vector<float> own[8];
        float* send_to[8] = {};
        for (uint32_t k = 0; k < slots; k++) {
            if (!FxTaken(v.bin[k])) continue;
            if (bin_fx[v.bin[k]] >= 0) {
                own[k].assign(frames, 0.0f);
                send_to[k] = own[k].data();
            } else {
                send_to[k] = g_fx_in[v.bin[k]].data();
            }
        }
        bool fxs = nfx > 0;
        for (uint32_t k = 0; k < slots; k++) {
            fx0[k] = fresh ? 0.0f : v.fx_was[k];
            fxs |= fx0[k] > 0;
            if (!FxTaken(v.bin[k])) fx0[k] = fx1[k] = 0;
            v.fx_was[k] = fx1[k];
        }
        for (uint32_t k = 0; k < slots && nfx; k++)
            if (fx1[k] > 0) g_fx_watch[v.bin[k]].senders++, g_fx_watch[v.bin[k]].send_sum += fx1[k];
        if (capture && nfx) {
            float dry = 0;
            for (uint32_t c = 0; c < kMixChannels; c++)
                for (uint32_t o = 0; o < oc; o++) dry = std::max(dry, g[c][o]);
            for (uint32_t k = 0; k < slots; k++)
                if (fx1[k] > 0) {
                    FxCapture& c = g_fx_cap[v.bin[k]];
                    c.senders++, c.send_sum += fx1[k], c.dry_max = std::max(c.dry_max, dry);
                }
            if (list_voices && g_fx_cap_voices) {
                std::string sends;
                for (uint32_t k = 0; k < slots; k++)
                    if (fx1[k] > 0) sends += " b" + std::to_string(v.bin[k]) + ":" + std::to_string(fx1[k]);
                std::fprintf(g_fx_cap_voices, "  %08X tag %X %u ch %u Hz freq %u step %.3f%s%s dry %.4f/%.4f%s\n", obj, v.tag,
                             v.channels, v.rate, v.freq, double(v.freq ? v.freq : v.rate) / audio::kRate,
                             v.stream ? " stream" : "", sends.c_str(), g[0][0], g[0][1],
                             v.filtered ? (" lowpass mix " + std::to_string(v.lp_mix_to)).c_str() : "");
            }
        }
        v.mixed_in = block;
        const bool ending = !v.stream && !v.playing;  // stopped: its tail

        const uint32_t nch = std::min<uint32_t>(std::max<uint32_t>(v.channels, 1), kMixChannels);
        uint32_t base = v.data + v.play_start;
        const bool linear = LinearResample();
        static const bool no_glide = [] {
            const char* e = std::getenv("XBE_DSOUND_NO_GLIDE");
            return e && *e && *e != '0';
        }();
        // the step glides from step0 to step1 across the block; a voice not mixed last block, a new format or sound, or
        // a jump of more than an octave (a buffer reused for another sound) starts at its new step
        const double step1 = double(v.freq ? v.freq : v.rate) / audio::kRate;
        double step0 = v.step_was;
        if (no_glide || fresh || step0 <= 0 || step1 > step0 * 2 || step1 < step0 * 0.5) step0 = step1;
        v.step_was = step1;
        const double dstep = (step1 - step0) / double(frames);
        for (uint32_t i = 0; i < frames; i++) {
            uint32_t f = uint32_t(v.pos);
            uint32_t from = 0, at = f, next_from = 0, next = 0;  // the memory and frames of this sample and the next
            uint32_t prev_from = 0, prev = f, after_from = 0, after = f;  // and of the one before and the one after next
            bool use_tail = false;
            if (v.stream) {
                while (!v.packets.empty() && f >= FramesOf(v, v.packets.front().size)) {
                    Packet pk = v.packets.front();
                    if (const uint32_t n = FramesOf(v, pk.size); n && !linear) {
                        for (uint32_t c = 0; c < nch; c++) v.tail_s[c] = Sample(v, pk.data, n - 1, int(c));
                        v.tail_ok = true;
                    }
                    v.packets.pop_front();
                    pk.used = pk.size;
                    Complete(v, pk, 0);
                    v.pos -= FramesOf(v, pk.size);
                    f = uint32_t(v.pos);
                }
                if (v.packets.empty()) {
                    v.pos = 0;
                    v.tail_ok = false;
                    if (v.ending) Deactivate(v);
                    break;
                }
                Packet& pk = v.packets.front();
                from = pk.data;
                at = f;
                if (f + 1 < FramesOf(v, pk.size)) {
                    next_from = pk.data, next = f + 1;
                } else if (v.packets.size() > 1) {
                    next_from = v.packets[1].data, next = 0;
                } else {
                    next_from = pk.data, next = f;
                }
                if (!linear) {
                    // the frame before (the last packet's tail at a packet's first) and the one after next: across the
                    // queued packets, the last one held where they run out, as next is
                    if (f) prev_from = pk.data, prev = f - 1;
                    else if (v.tail_ok) use_tail = true;
                    else prev_from = pk.data, prev = f;
                    uint32_t off = f + 2;
                    size_t k = 0;
                    while (k + 1 < v.packets.size() && off >= FramesOf(v, v.packets[k].size)) off -= FramesOf(v, v.packets[k++].size);
                    const uint32_t nk = FramesOf(v, v.packets[k].size);
                    after_from = v.packets[k].data, after = off < nk ? off : (nk ? nk - 1 : 0);
                }
            } else {
                uint32_t start = v.looping ? FramesOf(v, v.loop_start) : 0;
                uint32_t end = FramesOf(v, v.looping ? v.loop_start + v.loop_len : v.play_len);
                if (f >= end) {
                    if (!v.looping || end <= start) {
                        v.playing = false;
                        v.tail = 0;
                        v.pos = 0;
                        break;
                    }
                    v.pos = start + std::fmod(v.pos - start, double(end - start));
                    f = uint32_t(v.pos);
                }
                if (!v.data) break;
                from = next_from = base;
                at = f;
                next = f + 1 < end ? f + 1 : v.looping ? start : f;
                if (!linear) {
                    const bool wraps = v.looping && end > start;
                    prev_from = after_from = base;
                    prev = f > start ? f - 1 : wraps ? end - 1 : f;
                    const uint32_t g2 = f + 2;
                    after = g2 < end ? g2 : wraps ? start + (g2 - end) % (end - start) : (end ? end - 1 : 0);
                }
            }
            if (ending && !v.tail) break;
            // how far along from g0 to g: across the block, or over the fade in; a stopped one fades to silence
            const float w = fresh ? std::min(1.0f, float(i + 1) / kFadeIn) : float(i + 1) / float(frames);
            const float fade = ending ? float(v.tail--) / kFadeOut : 1.0f;
            float t = float(v.pos - f), acc[kOut] = {}, mono = 0;
            for (uint32_t c = 0; c < nch; c++) {
                bool quiet = !v.filtered && !v.eq && !sends && !fxs;  // a filter keeps running, so it never resumes stale
                for (uint32_t o = 0; o < oc && quiet; o++) quiet = g[c][o] == 0 && g0[c][o] == 0;
                if (quiet) continue;
                float a = Sample(v, from, at, int(c)), a1 = Sample(v, next_from, next, int(c));
                if (linear) {
                    a += (a1 - a) * t;
                } else {
                    const float a0 = use_tail ? v.tail_s[c] : Sample(v, prev_from, prev, int(c));
                    a = Hermite(a0, a, a1, Sample(v, after_from, after, int(c)), t);
                }
                if (v.filtered) {
                    // a state variable low pass, its trapezoidal form (stable at any cutoff and resonance)
                    const float a1 = 1 / (1 + v.lp_g * (v.lp_g + v.lp_k)), a2 = v.lp_g * a1, a3 = v.lp_g * a2;
                    float* s = v.lp_s[c];
                    float v3 = a - s[1], v1 = a1 * s[0] + a2 * v3, v2 = s[1] + a2 * s[0] + a3 * v3;
                    s[0] = 2 * v1 - s[0];
                    s[1] = 2 * v2 - s[1];
                    a += (v2 - a) * v.lp_mix;
                }
                if (v.eq) {  // the same form's band pass, k v1 its unit peak
                    const float a1 = 1 / (1 + v.eq_g * (v.eq_g + v.eq_k)), a2 = v.eq_g * a1, a3 = v.eq_g * a2;
                    float* s = v.eq_s[c];
                    float v3 = a - s[1], v1 = a1 * s[0] + a2 * v3, v2 = s[1] + a2 * s[0] + a3 * v3;
                    s[0] = 2 * v1 - s[0];
                    s[1] = 2 * v2 - s[1];
                    a += v.eq_gain * v.eq_k * v1;
                }
                if (fxs)
                    for (uint32_t k = 0; k < slots; k++)
                        if (fxc[k] == c && (fx0[k] > 0 || fx1[k] > 0))
                            send_to[k][i] += a * (fx0[k] + (fx1[k] - fx0[k]) * w) * fade;
                for (uint32_t o = 0; o < oc; o++) acc[o] += a * (g0[c][o] + (g[c][o] - g0[c][o]) * w) * fade;
                mono += a;
            }
            if (v.filtered) {  // about 2 ms to a new tuning, 5 ms to fade
                v.lp_g += (v.lp_g_to - v.lp_g) * 0.01f;
                v.lp_k += (v.lp_k_to - v.lp_k) * 0.01f;
                v.lp_mix = v.lp_mix_to > v.lp_mix ? std::min(v.lp_mix_to, v.lp_mix + 1.0f / 240)
                                                  : std::max(v.lp_mix_to, v.lp_mix - 1.0f / 240);
            }
            if (v.eq) {
                v.eq_g += (v.eq_g_to - v.eq_g) * 0.01f;
                v.eq_k += (v.eq_k_to - v.eq_k) * 0.01f;
                v.eq_gain = v.eq_gain_to > v.eq_gain ? std::min(v.eq_gain_to, v.eq_gain + 1.0f / 240)
                                                     : std::max(v.eq_gain_to, v.eq_gain - 1.0f / 240);
            }
            for (uint32_t o = 0; o < oc; o++) out[i * oc + o] += acc[o];
            if (sends) g_reverb_in[i] += mono * (rv0 + (rv - rv0) * w) * fade;
            v.pos += step0 + dstep * double(i + 1);
        }
        for (uint32_t k = 0; k < slots; k++) {
            const uint32_t b = v.bin[k];
            if (!send_to[k] || b >= 32 || bin_fx[b] < 0 || send_to[k] == g_fx_in[b].data()) continue;
            FxEffect& fx = g_effects[bin_fx[b]];
            app::kGame.fx_send(uint32_t(bin_fx[b]), fx.state.data(), uint32_t(fx.state.size()), obj, send_to[k], frames);
            float* to = g_fx_in[b].data();
            for (uint32_t i = 0; i < frames; i++) to[i] += send_to[k][i];
        }
    }
    if (g_fx_taken) {
        // the image's effects that work an FX-in voice's bin in place, in their order, then each FX-in voice plays its
        // bin through its own levels and reverb send, gliding from the last block's as the other voices do
        std::vector<float> pre[32];
        if (capture)
            for (uint32_t b = 0; b < 32; b++)
                if (FxTaken(b)) pre[b] = g_fx_in[b];
        auto rms = [&](const std::vector<float>& x) {
            double e = 0;
            for (uint32_t i = 0; i < frames; i++) e += double(x[i]) * x[i];
            return float(std::sqrt(e / std::max<uint32_t>(frames, 1)));
        };
        for (uint32_t b = 0; b < 32; b++)
            if (FxTaken(b)) g_fx_watch[b].pre_rms = rms(g_fx_in[b]);
        for (uint32_t e = 0; e < g_effects.size() && app::kGame.fx_source; e++) {
            FxEffect& fx = g_effects[e];
            if (fx.in < 0 || fx.in != fx.out || !FxTaken(uint32_t(fx.in))) continue;
            FxBeside& b = g_beside[fx.in];
            app::FxSource source{e, fx.state.data(), uint32_t(fx.state.size()), uint32_t(fx.in), frames, g_fx_in[fx.in].data(),
                                 b.lp_g, b.lp_k, b.lp_mix, b.eq_g, b.eq_k, b.eq_gain, nullptr, nullptr, 1.0f};
            app::kGame.fx_source(source);
            b.reverb_scale = std::isfinite(source.reverb_scale) ? std::clamp(source.reverb_scale, 0.0f, 1.0f) : 1.0f;
            constexpr uint32_t kRv = kOut;  // the reverb's slot in was/now
            float now[kOut + 1];
            std::copy(b.was, b.was + kOut + 1, now);
            if (b.send > 0) {
                for (uint32_t o = 0; o < kOut; o++) now[o] = float(std::sqrt(b.speaker[o] / b.send));
                now[kRv] = float(std::sqrt(b.reverb / b.send));
            }
            if (source.beside)
                for (uint32_t i = 0; i < frames; i++) {
                    const float w = float(i + 1) / float(frames), x = source.beside[i];
                    if (!std::isfinite(x)) continue;
                    for (uint32_t o = 0; o < oc; o++) out[i * oc + o] += x * (b.was[o] + (now[o] - b.was[o]) * w);
                    if (reverb) g_reverb_in[i] += x * (b.was[kRv] + (now[kRv] - b.was[kRv]) * w);
                }
            if (source.beside_reverb && reverb)
                for (uint32_t i = 0; i < frames; i++) {
                    const float x = source.beside_reverb[i];
                    if (std::isfinite(x)) g_reverb_in[i] += x * (b.was[kRv] + (now[kRv] - b.was[kRv]) * float(i + 1) / float(frames));
                }
            std::copy(now, now + kOut + 1, b.was);
        }
        for (uint32_t e = 0; e < g_effects.size(); e++) {
            FxEffect& fx = g_effects[e];
            if (fx.in < 0 || fx.in != fx.out || !FxTaken(uint32_t(fx.in)) || !app::kGame.dsp_effect) continue;
            app::kGame.dsp_effect(e, fx.state.data(), uint32_t(fx.state.size()), g_fx_in[fx.in].data(), frames);
        }
        for (uint32_t b = 0; b < 32; b++)
            if (FxTaken(b)) {
                const float r = rms(g_fx_in[b]);
                g_fx_watch[b].post_rms = std::isfinite(r) ? r : 0;
            }
        for (auto& [obj, v] : g_voices) {
            if (v.fxin < 0 || !FxTaken(uint32_t(v.fxin))) continue;
            float g[kMixChannels][kOut], rv = 0, g0[kMixChannels][kOut] = {};
            Levels(v, g, reverb ? &rv : nullptr);
            rv *= g_beside[v.fxin].reverb_scale;
            FxWatchCheck(v, g, rv);
            if (v.paused) continue;
            const bool fresh = v.mixed_in + 1 != block;
            const float rv0 = fresh ? 0.0f : v.reverb_was;
            if (!fresh) std::memcpy(g0, v.g_was, sizeof g0);
            std::memcpy(v.g_was, g, sizeof g);
            v.reverb_was = rv;
            v.mixed_in = block;
            float* x = g_fx_in[v.fxin].data();
            // a block that is not all numbers (an effect run away) is left out, so it cannot silence the whole mix
            bool finite = true;
            for (uint32_t i = 0; i < frames && finite; i++) finite = std::isfinite(x[i]);
            if (!finite) {
                LOGR_FIRST(8, "dsound: FX-in bin %d held a value that is not a number after its effect: block left out", v.fxin);
                std::fill(x, x + frames, 0.0f);
            }
            if (capture) {
                FxCapture& c = g_fx_cap[v.fxin];
                c.fxin_l = g[0][0], c.fxin_r = g[0][1], c.fxin_rv = rv;
            }
            for (uint32_t i = 0; i < frames; i++) {
                const float w = fresh ? std::min(1.0f, float(i + 1) / kFadeIn) : float(i + 1) / float(frames);
                for (uint32_t o = 0; o < oc; o++) out[i * oc + o] += x[i] * (g0[0][o] + (g[0][o] - g0[0][o]) * w);
                if (reverb && (rv > 0 || rv0 > 0)) g_reverb_in[i] += x[i] * (rv0 + (rv - rv0) * w);
            }
        }
        if (capture)
            for (uint32_t b = 0; b < 32; b++)
                if (FxTaken(b) && pre[b].size() == frames) FxCaptureWrite(b, pre[b].data(), g_fx_in[b].data(), frames);
    }
    g_fx_cap_time += frames;
    if (reverb) {
        // XBE_DSOUND_LOG: the reverb's input and what it adds, against the dry mix, every 5 s
        static double in2 = 0, dry2 = 0, wet2 = 0;
        static uint64_t seen = 0;
        std::vector<float> dry;
        if (log_voices) {
            dry.assign(out, out + size_t(frames) * oc);
            for (uint32_t i = 0; i < frames; i++) in2 += double(g_reverb_in[i]) * g_reverb_in[i];
        }
        if (app::kGame.reverb_street) {
            static audio::Street street;
            if (app::kGame.reverb_street(street)) g_reverb.SetStreet(street);
        }
        if (oc == 2) {
            g_reverb.Process(g_reverb_in.data(), out, frames);
        } else {
            // 5.1: the reverb's left and right on the front pair, and on the back pair 3 dB down (the room around the
            // listener, as the console's I3DL2 reverb plays into all four corners)
            static std::vector<float> wet;
            wet.assign(size_t(frames) * 2, 0.0f);
            g_reverb.Process(g_reverb_in.data(), wet.data(), frames);
            for (uint32_t i = 0; i < frames; i++) {
                out[i * oc] += wet[i * 2], out[i * oc + 1] += wet[i * 2 + 1];
                out[i * oc + 4] += wet[i * 2] * 0.707f, out[i * oc + 5] += wet[i * 2 + 1] * 0.707f;
            }
        }
        if (log_voices) {
            for (uint32_t i = 0; i < frames * oc; i++) {
                dry2 += double(dry[i]) * dry[i];
                wet2 += double(out[i] - dry[i]) * (out[i] - dry[i]);
            }
            if ((seen += frames) >= uint64_t(audio::kRate) * 5) {
                auto db = [](double e, double n) { return e > 0 ? 10 * std::log10(e / n) : -999.0; };
                LOGR("dsound: reverb in %.1f dBFS, adds %.1f dBFS to a dry mix of %.1f dBFS", db(in2, double(seen)), db(wet2, double(oc) * seen),
                     db(dry2, double(oc) * seen));
                in2 = dry2 = wet2 = 0;
                seen = 0;
            }
        }
    }
    for (uint32_t i = 0; i < frames * oc; i++) out[i] = std::clamp(out[i], -1.0f, 1.0f);
}

// The output's block in pieces of XBE_DSOUND_PIECE frames (default 256; 0 the whole block at once), g_lock taken for
// each piece alone: the title's calls wait at most a piece's mix rather than the block's (T9: in a full race a 1024
// frame block held it 2.2 ms on average, and the title's calls waited about 1 ms a block in all, up to 2.5 ms at once).
// Levels and pitch are read once a piece, so they glide in smaller steps too.
void Render(float* out, uint32_t frames, uint32_t channels) {
    const uint32_t oc = channels == 6 ? 6u : 2u;
    static const uint32_t piece = [] {
        const char* e = std::getenv("XBE_DSOUND_PIECE");
        return e && *e ? uint32_t(std::strtoul(e, nullptr, 0)) : 256u;
    }();
    if (!piece) return RenderPiece(out, frames, oc);
    for (uint32_t done = 0; done < frames;) {
        const uint32_t n = std::min(piece, frames - done);
        RenderPiece(out + size_t(done) * oc, n, oc);
        done += n;
        // a call that came while the piece mixed goes first (a woken thread is slower to take the lock than this one,
        // which would take it straight back for the next piece): up to 0.1 ms
        if (done < frames && g_lock_waiters.load(std::memory_order_relaxed) > 0) {
            const uint64_t t0 = SteadyNs();
            while (g_lock_waiters.load(std::memory_order_relaxed) > 0 && SteadyNs() - t0 < 100000) std::this_thread::yield();
        }
    }
}

int64_t NowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void Run(X86Context& ctx, const std::vector<Done>& done) {
    for (const Done& d : done) CallGuest(ctx, d.callback, {d.context, d.packet_context, d.status});
}

void Start() {
    if (g_started) return;
    g_started = true;
    audio::StartOutput(Render);
    // for a title that never calls DirectSoundDoWork: its callbacks come from here instead
    StartHostThread("dsound", [](X86Context& ctx) {
        constexpr int64_t kPumpMs = 250;
        for (;;) {
            std::vector<Done> done;
            {
                std::unique_lock<std::recursive_mutex> lock(g_lock);
                g_done_cv.wait_for(lock, std::chrono::milliseconds(50));
                if (NowMs() - g_pumped < kPumpMs) continue;
                done.assign(g_done.begin(), g_done.end());
                g_done.clear();
            }
            Run(ctx, done);
        }
    });
}

// WAVEFORMATEX
void ReadFormat(Voice& v, uint32_t wfx) {
    if (!wfx) return;
    v.tag = R16(wfx);
    v.channels = std::max<uint16_t>(R16(wfx + 2), 1);
    v.rate = R32(wfx + 4);
    v.align = std::max<uint16_t>(R16(wfx + 12), 1);
    v.bits = R16(wfx + 14);
    if (v.tag != 1 && v.tag != 0x69) LOG_FIRST(8, "dsound: format tag %X not supported", v.tag);
}

// DSMIXBINS: the voice's bins and their volumes
void SetBins(Voice& v, uint32_t mixbins) {
    v.nbins = 0;  // none listed: front left and right
    if (!mixbins) return;
    if (XDK_DSound_MixBinMask) {  // a mask: each bin set plays at full volume
        for (uint32_t b = 0; b < 32 && v.nbins < 8; b++)
            if (mixbins >> b & 1) {
                v.bin[v.nbins++] = uint8_t(b);
                v.bin_mb[b] = 0;
            }
        return;
    }
    uint32_t n = std::min<uint32_t>(R32(mixbins), 8), pairs = R32(mixbins + 4);
    for (uint32_t i = 0; i < n; i++) {
        v.bin[i] = R32(pairs + i * 8) & 31;
        v.bin_mb[v.bin[i]] = int32_t(R32(pairs + i * 8 + 4));
    }
    v.nbins = uint8_t(n);
}
// volumes only, the bins stay
void SetBinVolumes(Voice& v, uint32_t mixbins) {
    if (!mixbins) return;
    uint32_t n = std::min<uint32_t>(R32(mixbins), 32), pairs = R32(mixbins + 4);
    for (uint32_t i = 0; i < n; i++) v.bin_mb[R32(pairs + i * 8) & 31] = int32_t(R32(pairs + i * 8 + 4));
}
// 600 mB unless 3D or a mix in or effect in buffer
float DefaultHeadroom(uint32_t flags) { return flags & 0x382010 ? 1.0f : Db(-600); }

Voice* Find(uint32_t obj) {
    auto it = g_voices.find(obj);
    return it == g_voices.end() ? nullptr : &it->second;
}

// XBE_DSOUND_LOG=1: each buffer and stream as it is made (format, size, flags, mix bins as the title gave them)
void LogVoice(const char* what, const Voice& v, uint32_t flags, uint32_t bytes, uint32_t bins, uint32_t caller) {
    if (!DsoundLog()) return;
    LOGI("dsound: %s %08X from %08X: tag %X, %u ch, %u Hz, %u bit, %u bytes, flags %X, bins %08X (%u)", what, v.obj, caller,
         v.tag, v.channels, v.rate, v.bits, bytes, flags, bins, v.nbins);
}

uint32_t NewBuffer(uint32_t desc, uint32_t out, uint32_t caller = 0) {
    GuestLock lock;
    Start();
    uint32_t obj = mem::AllocSystem(0x40);
    std::memset(HostPtr(obj), 0, 0x40);
    Voice& v = g_voices[obj];
    v.obj = obj;
    uint32_t flags = R32(desc + 4), bytes = R32(desc + 8);  // DSBUFFERDESC: size, flags, bytes, format, mix bins
    ReadFormat(v, R32(desc + 12));
    SetBins(v, R32(desc + 16));
    v.is3d = flags & 0x10;  // DSBCAPS_CTRL3D
    v.headroom = DefaultHeadroom(flags);
    if (flags & 0x100000) {  // DSBCAPS_FXIN: its input is a mix bin (DSBUFFERDESC dwInputMixBin)
        v.fxin = int(R32(desc + 20) & 31);
        LOGR_FIRST(16, "dsound: FX-in buffer %08X plays mix bin %d", obj, v.fxin);
    }
    if (bytes) {
        v.data = v.owned = mem::AllocContiguous(bytes, 0, 0xFFFFFFFF, 4);
        v.bytes = v.play_len = v.loop_len = bytes;
    }
    LogVoice("buffer", v, flags, bytes, R32(desc + 16), caller);
    W32(out, obj);
    return 0;
}

float F32(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

// the audio processor's counter of 48 kHz samples, counted from the first use
uint32_t SampleTime() {
    constexpr uint64_t kSampleRate = 48000;
    static const auto start = std::chrono::steady_clock::now();
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    return uint32_t(uint64_t(us) * kSampleRate / 1000000);
}

// XACT reads the counter's register itself (Forza: 0x42FDD3): its page is mapped, and a host thread keeps the
// register at the sample time, a millisecond (48 samples) at most behind
void MapSampleCounter() {
    constexpr uint32_t kPage = 0xFE802000, kCounter = 0xFE80200C;
    static std::once_flag once;
    std::call_once(once, [] {
        if (!mem::Commit(kPage, 0x1000)) {
            LOGW("dsound: cannot map the sample counter page %08X", kPage);
            return;
        }
        W32(kCounter, SampleTime());
        std::thread([] {
            for (;;) {
                W32(kCounter, SampleTime());
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }).detach();
    });
}

// pitch: 4096 per octave from 48 kHz, as DSOUND counts it; frequency in Hz
uint32_t PitchToFreq(int32_t pitch) { return uint32_t(std::lround(48000.0 * std::exp2(pitch / 4096.0))); }
int32_t FreqToPitch(uint32_t hz) { return hz ? int32_t(std::lround(4096.0 * std::log2(hz / 48000.0))) : 0; }

// DSVOICEPROPS: mix bin count, 8 (bin, volume) pairs, pitch, I3DL2 direct and room volumes
void VoiceProps(const Voice& v, uint32_t out) {
    uint32_t n = v.nbins ? v.nbins : 2;
    W32(out, n);
    for (uint32_t i = 0; i < 8; i++) {
        uint32_t b = i < n ? (v.nbins ? v.bin[i] : i) : 0;
        W32(out + 4 + i * 8, i < n ? b : 0);
        W32(out + 8 + i * 8, i < n ? uint32_t(v.bin_mb[b]) : 0);
    }
    W32(out + 0x44, uint32_t(FreqToPitch(v.freq ? v.freq : v.rate)));
    W32(out + 0x48, 0);
    W32(out + 0x4C, 0);
}

}  // namespace

// device

// DSOUND objects are the host's; .XTLID names linked exports that would still run console code on them
static void AuditExports() {
    static const uint32_t handled[] = {
        SYM(DirectSoundCreate), SYM(IDirectSound_Release), SYM(DirectSoundUseFullHRTF), SYM(DirectSoundUseLightHRTF),
        SYM(IDirectSound_GetSpeakerConfig),
        SYM(IDirectSound_SetEffectData), SYM(IDirectSound_EnableHeadphones), SYM(IDirectSound_SetMixBinHeadroom),
        SYM(IDirectSound_CommitDeferredSettings), SYM(IDirectSound_SetDopplerFactor), SYM(IDirectSound_SetRolloffFactor),
        SYM(IDirectSound_SetDistanceFactor), SYM(IDirectSound_SetVelocity), SYM(IDirectSound_SetI3DL2Listener),
        SYM(IDirectSound_SetPosition), SYM(IDirectSound_SetOrientation), SYM(IDirectSound_SynchPlayback), SYM(DirectSoundDoWork),
        SYM(IDirectSound_DownloadEffectsImage), SYM(IDirectSound_GetEffectData), SYM(IDirectSound_CommitEffectData),
        SYM(IDirectSound_GetOutputLevels), SYM(IDirectSoundBuffer_SetPlayRegion), SYM(IDirectSoundBuffer_SetAllParameters),
        SYM(IDirectSoundBuffer_SetFormat), SYM(IDirectSoundBuffer_SetOutputBuffer), SYM(IDirectSoundBuffer_SetRolloffCurve),
        SYM(IDirectSoundBuffer_StopEx), SYM(IDirectSoundBuffer_SetMode), SYM(IDirectSoundBuffer_SetConeOrientation),
        SYM(XAudioDownloadEffectsImage), SYM(DirectSoundCreateBuffer), SYM(IDirectSound_CreateSoundBuffer),
        SYM(IDirectSoundBuffer_Release), SYM(IDirectSoundBuffer_Unlock), SYM(IDirectSoundBuffer_SetBufferData),
        SYM(IDirectSoundBuffer_Play), SYM(IDirectSoundBuffer_Stop), SYM(IDirectSoundBuffer_SetLoopRegion),
        SYM(IDirectSoundBuffer_GetStatus), SYM(IDirectSoundBuffer_PlayEx), SYM(IDirectSoundBuffer_Pause), SYM(IDirectSoundBuffer_GetCurrentPosition), SYM(IDirectSoundBuffer_SetCurrentPosition),
        SYM(IDirectSoundBuffer_Lock), SYM(IDirectSoundBuffer_SetVolume), SYM(IDirectSoundBuffer_SetFrequency),
        SYM(IDirectSoundBuffer_SetFilter), SYM(IDirectSoundBuffer_SetHeadroom), SYM(IDirectSoundBuffer_SetMixBinVolumes),
        SYM(IDirectSoundBuffer_SetMixBins), SYM(IDirectSoundBuffer_SetMaxDistance), SYM(IDirectSoundBuffer_SetMinDistance),
        SYM(IDirectSoundBuffer_SetPosition), SYM(IDirectSoundBuffer_SetVelocity), SYM(IDirectSoundBuffer_SetI3DL2Source),
        SYM(DirectSoundCreateStream), SYM(CDirectSoundStream_AddRef), SYM(CDirectSoundStream_SetFormat),
        SYM(CDirectSoundStream_Release), SYM(CDirectSoundStream_GetInfo), SYM(CDirectSoundStream_GetStatus),
        SYM(CDirectSoundStream_Process), SYM(CDirectSoundStream_Discontinuity), SYM(CDirectSoundStream_Flush),
        SYM(CDirectSoundStream_FlushEx), SYM(CDirectSoundStream_Pause), SYM(CDirectSoundStream_SetVolume),
        SYM(CDirectSoundStream_SetFrequency), SYM(CDirectSoundStream_SetFilter), SYM(CDirectSoundStream_SetHeadroom),
        SYM(CDirectSoundStream_SetMixBinVolumes), SYM(CDirectSoundStream_SetMixBins), SYM(CDirectSoundStream_SetMaxDistance),
        SYM(CDirectSoundStream_SetMode), SYM(CDirectSoundStream_SetRolloffCurve),
        SYM(CDirectSoundStream_SetMinDistance), SYM(CDirectSoundStream_SetPosition), SYM(CDirectSoundStream_SetVelocity),
        SYM(CDirectSoundStream_SetI3DL2Source), SYM(CDirectSoundStream_SetDopplerFactor), SYM(IDirectSoundStream_SetEG),
        SYM(DirectSoundGetSampleTime), SYM(IDirectSound_CreateSoundStream), SYM(IDirectSoundBuffer_GetVoiceProperties),
        SYM(IDirectSoundBuffer_SetConeAngles), SYM(IDirectSoundBuffer_SetConeOutsideVolume),
        SYM(IDirectSoundBuffer_SetDopplerFactor), SYM(IDirectSoundBuffer_SetEG), SYM(IDirectSoundBuffer_SetLFO),
        SYM(IDirectSoundBuffer_SetPitch), SYM(IDirectSoundStream_GetVoiceProperties),
        SYM(IDirectSoundStream_SetLFO), SYM(IDirectSoundStream_SetOutputBuffer), SYM(IDirectSoundStream_SetPitch),
        SYM(XAudioSetEffectData),
        // their console code is right as it is: FlushEx only calls CDirectSoundStream_FlushEx, the rest are format
        // and pitch arithmetic on no DSOUND object
        SYM(IDirectSoundStream_FlushEx), SYM(XAudioCalculatePitch), SYM(XAudioCreatePcmFormat), SYM(XAudioCreateAdpcmFormat)};
    std::string left;
    // the library's own section: the WMA decoder shares the export ids and touches no DSOUND object
    uint32_t lo = 0, hi = 0;
    for (auto& s : g_image->sections)
        if (SYM(DirectSoundCreate) - s.va < s.vsize) lo = s.va, hi = s.va + s.vsize;
    for (auto& s : g_image->sections)
        for (uint32_t o = 0; s.name == ".XTLID" && o + 8 <= std::min(s.vsize, s.rsize); o += 8) {
            uint32_t id = g_image->U32(s.raw + o), va = g_image->U32(s.raw + o + 4);
            auto done = [&](uint32_t f) { return std::find(std::begin(handled), std::end(handled), f) != std::end(handled); };
            // a jmp to a host version is covered by it
            if (id >> 16 != 0xB || va < lo || va >= hi || !dispatch::Find(va) || done(va) ||  // 0xB: DSOUND's library id
                (G<uint8_t>(va) == 0xE9 && done(va + 5 + R32(va + 1))))
                continue;
            char b[24];
            std::snprintf(b, sizeof b, " %05X at %08X", id, va);
            left += b;
        }
    if (!left.empty()) LOGW("dsound: exports running their original code:%s", left.c_str());
}

HLE_STDCALL(DirectSoundCreate, 3) {
    GuestLock lock;
    Start();
    MapSampleCounter();
    if (!g_ds) {
        AuditExports();
        g_ds = mem::AllocSystem(0x40);
        std::memset(HostPtr(g_ds), 0, 0x40);
    }
    W32(a[1], g_ds);
    return 0;
}
HLE_STDCALL(IDirectSound_Release, 1) { return 0; }
// DirectSoundUseFullHRTF and DirectSoundUseLightHRTF run their console code: they fill the table of 3D routines
// (Forza 0x410640) under DSOUND's statically initialised lock, and XACT calls the 3D calculation (0x3F44C5) that
// uses the table itself, on its own listener and source records
HLE_STDCALL(IDirectSound_GetSpeakerConfig, 2) {
    W32(a[1], 0);  // DSSPEAKER_STEREO
    return 0;
}
// (this, effect, offset, data, bytes, flags): kept in the effect's state words for app dsp_effect
HLE_STDCALL(IDirectSound_SetEffectData, 6) {
    GuestLock lock;
    if (a[1] >= g_effects.size() || (a[2] & 3) || !a[3]) return 0;
    std::vector<int32_t>& st = g_effects[a[1]].state;
    const uint32_t first = a[2] / 4, words = a[4] / 4;
    if (first + words > 4096) return 0;
    if (st.size() < first + words) st.resize(first + words);
    for (uint32_t k = 0; k < words; k++) st[first + k] = int32_t(R32(a[3] + 4 * k));
    return 0;
}
// (effect index, description, raw data out): the effects image is not run, as IDirectSound_SetEffectData
HLE_STDCALL(XAudioSetEffectData, 3) { return 0; }
HLE_STDCALL(IDirectSound_EnableHeadphones, 2) { return 0; }
// (this, bin, headroom): the APU shifts the bin's sum down by it, kept for the FX-in voices' bins
HLE_STDCALL(IDirectSound_SetMixBinHeadroom, 3) {
    GuestLock lock;
    if (a[1] < 32) g_bin_headroom[a[1]] = int8_t(std::min<uint32_t>(a[2], 7));
    return 0;
}
HLE_STDCALL(IDirectSound_CommitDeferredSettings, 1) { return 0; }
HLE_STDCALL(IDirectSound_SetDopplerFactor, 3) { return 0; }
HLE_STDCALL(IDirectSound_SetRolloffFactor, 3) {
    GuestLock lock;
    g_rolloff = std::max(F32(a[1]), 0.0f);
    return 0;
}
HLE_STDCALL(IDirectSound_SetDistanceFactor, 3) { return 0; }
HLE_STDCALL(IDirectSound_SetVelocity, 5) { return 0; }
// (this, DSI3DL2LISTENER, apply): the environment the reverb (mix bin 10) takes on
HLE_STDCALL(IDirectSound_SetI3DL2Listener, 3) {
    if (!a[1]) return 0;
    audio::I3dl2 p;
    p.room = int32_t(R32(a[1]));
    p.room_hf = int32_t(R32(a[1] + 4));
    p.rolloff = F32(R32(a[1] + 8));
    p.decay = F32(R32(a[1] + 12));
    p.decay_hf = F32(R32(a[1] + 16));
    p.reflections = int32_t(R32(a[1] + 20));
    p.reflections_delay = F32(R32(a[1] + 24));
    p.reverb = int32_t(R32(a[1] + 28));
    p.reverb_delay = F32(R32(a[1] + 32));
    p.diffusion = F32(R32(a[1] + 36));
    p.density = F32(R32(a[1] + 40));
    p.hf_reference = F32(R32(a[1] + 44));
    GuestLock lock;
    static audio::I3dl2 last;
    if (!std::memcmp(&last, &p, sizeof p)) return 0;  // the title sends it every frame
    last = p;
    g_reverb.Set(p);
    if (DsoundLog())
        LOGI("dsound: I3DL2 listener room %d hf %d decay %.2f s (hf x%.2f) reflections %d at %.3f s, reverb %d at %.3f s", p.room,
             p.room_hf, p.decay, p.decay_hf, p.reflections, p.reflections_delay, p.reverb, p.reverb_delay);
    return 0;
}
HLE_STDCALL(IDirectSound_SetPosition, 5) {
    GuestLock lock;
    for (int i = 0; i < 3; i++) g_listener[i] = F32(a[1 + i]);
    return 0;
}
HLE_STDCALL(IDirectSound_SetOrientation, 8) {
    GuestLock lock;
    for (int i = 0; i < 3; i++) {
        g_front[i] = F32(a[1 + i]);
        g_top[i] = F32(a[4 + i]);
    }
    return 0;
}
HLE_STDCALL(DirectSoundDoWork, 0) {
    g_pumped = NowMs();
    std::vector<Done> done;
    {
        GuestLock lock;
        done.assign(g_done.begin(), g_done.end());
        g_done.clear();
    }
    Run(ctx, done);
    return 0;
}
// starts together every voice played or unpaused with the synch playback flag
HLE_STDCALL(IDirectSound_SynchPlayback, 1) {
    GuestLock lock;
    for (auto& [obj, v] : g_voices) v.sync = false;
    return 0;
}

// Effects run on the console's DSP and are not reproduced.
// the descriptor keeps the image's effect list so the title finds its indices, every segment points at zeroed memory
static uint32_t EffectsDesc(const std::vector<uint8_t>& img, const char* name) {
    XDK_REQUIRE("dsound", XDK_KEY(EffectsImage_Skip0), XDK_KEY(EffectsImage_Skip1), XDK_KEY(EffectsImage_Desc));
    auto u32 = [&](size_t o) { uint32_t v = 0; if (o + 4 <= img.size()) std::memcpy(&v, &img[o], 4); return v; };
    size_t t = XDK_EffectsImage_Desc + size_t(u32(XDK_EffectsImage_Skip0) + u32(XDK_EffectsImage_Skip1)) * 4;
    uint32_t count = std::min<uint32_t>(u32(t), 64);
    LOGI("dsound: effects image %s, %u effects", name, count);
    uint32_t desc = mem::AllocSystem(8 + std::max(count, 1u) * 32);
    W32(desc, count);
    W32(desc + 4, u32(t + 4));
    GuestLock lock;
    g_effects.assign(count, {});
    for (uint32_t i = 0; i < count; i++) {
        size_t m = t + 8 + i * 32;
        uint32_t d = desc + 8 + i * 32;
        // its state as the image holds it: words 5 and 6 its input (X:0x1400 + bin x 32) and output (X:0xC00 + bin x
        // 32, the same bins as the GP writes them) for an effect of one of each
        FxEffect& fx = g_effects[i];
        const uint32_t st = u32(m + 8), words = std::min<uint32_t>(u32(m + 12) / 4, 4096);
        if (st + size_t(words) * 4 <= img.size())
            for (uint32_t k = 0; k < words; k++) fx.state.push_back(int32_t(u32(st + 4 * k)));
        auto bin_of = [](int32_t x, int32_t base) { return x >= base && x < base + 0x400 ? (x - base) / 0x20 : -1; };
        if (fx.state.size() > 6) {
            fx.in = bin_of(fx.state[5], 0x1400);
            fx.out = bin_of(fx.state[6], 0xC00) >= 0 ? bin_of(fx.state[6], 0xC00) : bin_of(fx.state[6], 0x1400);
        }
        if (DsoundLog()) LOGI("dsound: effect %u: %zu state words, bin %d in, %d out", i, fx.state.size(), fx.in, fx.out);
        if (fx.in >= 0 && fx.in == fx.out) LOGR("dsound: effect %u works mix bin %d in place (%zu state words)", i, fx.in, fx.state.size());
        for (int k = 0; k < 4; k++) {
            uint32_t size = u32(m + k * 8 + 4);
            uint32_t seg = mem::AllocSystem(std::max(size, 0x40u));
            std::memset(HostPtr(seg), 0, std::max(size, 0x40u));
            W32(d + k * 8, seg);
            W32(d + k * 8 + 4, size);
        }
    }
    return desc;
}

HLE_STDCALL(XAudioDownloadEffectsImage, 4) {
    std::string name = ReadCString(a[0]);
    std::vector<uint8_t> img;
    if (a[2] & 1) {
        for (auto& sec : g_image->sections)
            if (sec.name == name) img.assign(static_cast<uint8_t*>(HostPtr(sec.va)), static_cast<uint8_t*>(HostPtr(sec.va)) + sec.vsize);
    } else {
        ReadGameFile(name, img);
    }
    uint32_t desc = EffectsDesc(img, name.c_str());
    if (a[3]) W32(a[3], desc);
    return 0;
}

// (this, image, size, location, descriptor out): the title loaded the image itself
HLE_STDCALL(IDirectSound_DownloadEffectsImage, 5) {
    std::vector<uint8_t> img(static_cast<uint8_t*>(HostPtr(a[1])), static_cast<uint8_t*>(HostPtr(a[1])) + a[2]);
    uint32_t desc = EffectsDesc(img, "from memory");
    if (a[4]) W32(a[4], desc);
    return 0;
}
// (this, effect, offset, data, size): SetEffectData keeps nothing, so effect memory reads as zero
HLE_STDCALL(IDirectSound_GetEffectData, 5) {
    if (a[3]) std::memset(HostPtr(a[3]), 0, a[4]);
    return 0;
}
HLE_STDCALL(IDirectSound_CommitEffectData, 1) { return 0; }
// (this, DSOUTPUTLEVELS out, reset peaks): 16 dwords of meters, silent
HLE_STDCALL(IDirectSound_GetOutputLevels, 3) {
    if (a[1]) std::memset(HostPtr(a[1]), 0, 64);
    return 0;
}

// buffers

HLE_STDCALL(DirectSoundCreateBuffer, 2) { return NewBuffer(a[0], a[1], R32(ctx.esp)); }
HLE_STDCALL(IDirectSound_CreateSoundBuffer, 4) { return NewBuffer(a[1], a[2], R32(ctx.esp)); }

// DirectSoundGetSampleTime(): the audio processor's global counter of 48 kHz samples (register 0xFE80200C), which
// titles time things by (menu animations, for one). Counted from the first call.
HLE_STDCALL(DirectSoundGetSampleTime, 0) { return SampleTime(); }

#define BUFFER(name, nargs)                                 \
    static uint32_t buf_##name(Voice& v, const Args& a);    \
    HLE_STDCALL(IDirectSoundBuffer_##name, nargs) {         \
        GuestLock lock; \
        Voice* v = Find(a[0]);                              \
        return v ? buf_##name(*v, a) : 0x80004005u;         \
    }                                                       \
    static uint32_t buf_##name([[maybe_unused]] Voice& v, [[maybe_unused]] const Args& a)

BUFFER(Release, 1) {
    if (--v.refs > 0) return uint32_t(v.refs);
    if (v.owned) mem::FreeContiguous(v.owned);
    uint32_t obj = v.obj;
    g_voices.erase(obj);
    mem::FreeSystem(obj);
    return 0;
}
BUFFER(Unlock, 5) { return 0; }
BUFFER(SetBufferData, 3) {
    if (DsoundLog()) LOG_FIRST(8, "dsound: SetBufferData %08X data %08X bytes %X", v.obj, a[1], a[2]);
    if (a[1] == v.data && a[2] == v.bytes) return 0;
    // the library frees its own memory, and makes it again for a size with no data
    if (v.owned && v.owned != a[1]) {
        mem::FreeContiguous(v.owned);
        v.owned = 0;
    }
    v.data = a[1];
    if (!a[1] && a[2]) v.data = v.owned = mem::AllocContiguous(a[2], 0, 0xFFFFFFFF, 4);
    v.bytes = v.play_len = v.loop_len = a[2];
    v.play_start = v.loop_start = 0;
    v.pos = 0;
    v.step_was = 0;
    v.block = -1;
    return 0;
}
BUFFER(Play, 4) {
    if (DsoundLog()) LOG_FIRST(8, "dsound: Play %08X flags %X", v.obj, a[3]);
    v.playing = true;
    v.stopped = false;
    v.tail = 0;
    v.looping = a[3] & 1;
    if (a[3] & 2) v.pos = 0;
    v.sync = a[3] & 4;
    return 0;
}
// (this, how): 0 resumes, 1 pauses, 2 holds the voice until IDirectSound_SynchPlayback, as for a stream
BUFFER(Pause, 2) {
    v.paused = a[1] == 1;
    v.sync = a[1] == 2;
    return 0;
}
// (this, time low, time high, flags): plays now, the start time is not reproduced
BUFFER(PlayEx, 4) {
    v.playing = true;
    v.stopped = false;
    v.tail = 0;
    v.looping = a[3] & 1;
    if (a[3] & 2) v.pos = 0;
    v.sync = a[3] & 4;
    return 0;
}
BUFFER(Stop, 1) {
    if (v.playing) v.tail = 96;  // fades out (Render)
    v.playing = false;
    v.stopped = true;
    return 0;
}
// (this, time low, time high, flags): stops now, the release envelope is not reproduced
BUFFER(StopEx, 4) {
    if (v.playing) v.tail = 96;
    v.playing = false;
    v.stopped = true;
    return 0;
}
// (this, start, length) in bytes, 0 length plays to the end. The loop becomes the whole region.
BUFFER(SetPlayRegion, 3) {
    if (a[1] > v.bytes || a[2] > v.bytes - a[1]) return 0x88780032u;  // DSERR_INVALIDCALL
    v.play_start = a[1];
    v.play_len = v.loop_len = a[2] ? a[2] : v.bytes - a[1];
    v.loop_start = 0;
    v.pos = 0;
    v.block = -1;
    return 0;
}
BUFFER(SetLoopRegion, 3) {
    if (a[1] > v.play_len || a[2] > v.play_len - a[1]) return 0x88780032u;
    v.loop_start = a[1];
    v.loop_len = a[2] ? a[2] : v.play_len - a[1];
    return 0;
}
BUFFER(GetStatus, 2) {
    W32(a[1], (v.playing ? 1u : 0u) | (v.playing && v.looping ? 4u : 0u));  // DSBSTATUS_PLAYING, DSBSTATUS_LOOPING
    return 0;
}
BUFFER(GetCurrentPosition, 3) {
    uint32_t p = BytesOf(v, uint32_t(v.pos));
    if (a[1]) W32(a[1], p);
    if (a[2]) W32(a[2], v.play_len ? (p + BytesOf(v, 64 * 4)) % v.play_len : 0);
    return 0;
}
BUFFER(SetCurrentPosition, 2) {
    v.pos = FramesOf(v, a[1]);
    return 0;
}
BUFFER(Lock, 8) {
    if (DsoundLog())
        LOG_FIRST(16, "dsound: Lock %08X off %X bytes %X flags %X (play %X)", v.obj, a[1], a[2], a[7], BytesOf(v, uint32_t(v.pos)));
    uint32_t off = a[1], n = a[2];
    if (!v.bytes) return 0x80004005u;  // E_FAIL
    if (XDK_DSound_LockFlagsSwapped && (a[7] & 1)) {  // DSBLOCK_FROMWRITECURSOR, as GetCurrentPosition reports it
        uint32_t p = BytesOf(v, uint32_t(v.pos));
        off = v.play_len ? (p + BytesOf(v, 64 * 4)) % v.play_len : 0;
    }
    if (a[7] & (XDK_DSound_LockFlagsSwapped ? 2 : 1)) n = v.bytes;  // DSBLOCK_ENTIREBUFFER
    off %= v.bytes;
    uint32_t first = std::min(n, v.bytes - off);
    W32(a[3], v.data + off);
    W32(a[4], first);
    if (a[5]) W32(a[5], n > first ? v.data : 0);
    if (a[6]) W32(a[6], n > first ? n - first : 0);
    return 0;
}
BUFFER(SetVolume, 2) {
    if (DsoundLog()) LOG_FIRST(40, "dsound: SetVolume %08X %d", v.obj, int32_t(a[1]));
    v.volume = Db(int32_t(a[1]));
    return 0;
}
BUFFER(SetFrequency, 2) {
    v.freq = a[1];
    return 0;
}
BUFFER(SetPitch, 2) {
    v.freq = PitchToFreq(int32_t(a[1]));
    return 0;
}
BUFFER(GetVoiceProperties, 2) {
    VoiceProps(v, a[1]);
    return 0;
}
// envelopes, the LFO, cones and Doppler are not modelled: (this, description) and (this, values..., apply)
BUFFER(SetEG, 2) { return 0; }
BUFFER(SetLFO, 2) { return 0; }
BUFFER(SetConeAngles, 4) { return 0; }
BUFFER(SetConeOutsideVolume, 3) { return 0; }
BUFFER(SetDopplerFactor, 3) { return 0; }
// (this, 3D voice data or null): sets or clears a flag of the console voice; the name is inferred (no .XTLID
// entry), from that and from its user, XACT's 3D voices (Forza 0x3F2FF1 and the stream's 0x3F3057)
BUFFER(Use3DVoiceData, 2) { return 0; }
// (this, 3D voice data: flags, then the values they select): copied into the console voice's 3D block, which a host
// voice does not have; XACT calls it after its own 3D calculation (Forza 0x3F2FD5, the stream's 0x3F3052)
BUFFER(Set3DVoiceData, 2) { return 0; }
BUFFER(SetFilter, 2) {
    SetFilter(v, a[1]);
    return 0;
}
BUFFER(SetHeadroom, 2) {
    v.headroom = Db(-int32_t(a[1]));
    return 0;
}
BUFFER(SetMixBinVolumes, 2) {
    SetBinVolumes(v, a[1]);
    return 0;
}
BUFFER(SetMixBins, 2) {
    SetBins(v, a[1]);
    return 0;
}
BUFFER(SetMaxDistance, 3) {
    v.max_dist = F32(a[1]);
    return 0;
}
// (this, DS3DMODE, apply)
BUFFER(SetMode, 3) {
    v.mode = a[1];
    return 0;
}
// (this, x, y, z, apply): the cone is not modelled
BUFFER(SetConeOrientation, 5) { return 0; }
BUFFER(SetMinDistance, 3) {
    v.min_dist = F32(a[1]);
    return 0;
}
BUFFER(SetPosition, 5) {
    for (int i = 0; i < 3; i++) v.p[i] = F32(a[1 + i]);
    return 0;
}
BUFFER(SetVelocity, 5) { return 0; }
BUFFER(SetI3DL2Source, 3) { return 0; }
// (this, DS3DBUFFER, apply): position at +4, distances at +0x34 and +0x38, mode at +0x3C
BUFFER(SetAllParameters, 3) {
    for (int i = 0; i < 3; i++) v.p[i] = F32(R32(a[1] + 4 + i * 4));
    v.min_dist = F32(R32(a[1] + 0x34));
    v.max_dist = F32(R32(a[1] + 0x38));
    v.mode = R32(a[1] + 0x3C);
    return 0;
}
// (this, points, count, apply)
BUFFER(SetRolloffCurve, 4) {
    v.curve.clear();
    for (uint32_t i = 0; a[1] && i < std::min<uint32_t>(a[2], 64); i++) v.curve.push_back(F32(R32(a[1] + i * 4)));
    return 0;
}
// (this, the buffer): the voice plays into another buffer (a DSBCAPS_MIXIN one) instead of its own mix bins, and is heard
// where that buffer is: Project Gotham Racing gives each car a 3D mixin buffer at the car and routes its engine there
BUFFER(SetOutputBuffer, 2) {
    v.out = a[1];
    return 0;
}
BUFFER(SetFormat, 2) {
    ReadFormat(v, a[1]);
    v.freq = 0;
    v.step_was = 0;
    v.block = -1;
    return 0;
}

// streams, the object carries the XDK's own vtable

static uint32_t NewStream(uint32_t desc, uint32_t out, uint32_t caller);
HLE_STDCALL(DirectSoundCreateStream, 2) { return NewStream(a[0], a[1], R32(ctx.esp)); }
// (this, description, stream out, unknown)
HLE_STDCALL(IDirectSound_CreateSoundStream, 4) { return NewStream(a[1], a[2], R32(ctx.esp)); }

static uint32_t NewStream(uint32_t desc, uint32_t out, uint32_t caller) {
    XDK_REQUIRE("dsound", XDK_KEY(CDirectSoundStream_Vtable), XDK_KEY(CDirectSoundStream_Vtable2),
                XDK_DATA(DSound_StreamVtable), XDK_DATA(DSound_StreamVtable2));
    GuestLock lock;
    Start();
    uint32_t obj = mem::AllocSystem(0x80);
    std::memset(HostPtr(obj), 0, 0x80);
    W32(obj + XDK_CDirectSoundStream_Vtable, kStreamVtable);
    W32(obj + XDK_CDirectSoundStream_Vtable2, kStreamVtable2);
    Voice& v = g_voices[obj];
    v.obj = obj;
    v.stream = true;
    uint32_t flags = R32(desc);
    v.max_packets = std::max<uint32_t>(R32(desc + 4), 1);
    ReadFormat(v, R32(desc + 8));
    v.callback = R32(desc + 12);
    v.context = R32(desc + 16);
    SetBins(v, R32(desc + 20));
    v.is3d = flags & 0x10;  // DSBCAPS_CTRL3D
    v.headroom = DefaultHeadroom(flags);
    LogVoice("stream", v, flags, 0, R32(desc + 20), caller);
    W32(out, obj);
    return 0;
}

#define STREAM(name, nargs)                                     \
    static uint32_t str_##name(Voice& v, const Args& a);        \
    HLE_STDCALL(CDirectSoundStream_##name, nargs) {             \
        uint32_t r;                                             \
        std::vector<Done> flushed;                              \
        {                                                       \
            GuestLock lock; \
            Voice* v = Find(a[0]);                              \
            r = v ? str_##name(*v, a) : 0x80004005u;            \
            flushed.swap(t_flushed);                            \
        }                                                       \
        Run(ctx, flushed);                                      \
        return r;                                               \
    }                                                           \
    static uint32_t str_##name([[maybe_unused]] Voice& v, [[maybe_unused]] const Args& a)

// the stream's callbacks still queued and those of its flushed packets, in order, go to the calling thread
static void FlushStream(Voice& v) {
    for (auto& pk : v.packets) Complete(v, pk, kFlushed);
    v.packets.clear();
    v.pos = 0;
    v.tail_ok = false;
    for (auto it = g_done.begin(); it != g_done.end();) {
        if (it->voice != v.obj) {
            ++it;
            continue;
        }
        t_flushed.push_back(*it);
        it = g_done.erase(it);
    }
    Deactivate(v);
}

STREAM(AddRef, 1) { return uint32_t(++v.refs); }
STREAM(SetFormat, 2) {
    FlushStream(v);
    ReadFormat(v, a[1]);
    if (DsoundLog()) LOG_FIRST(64, "dsound: SetFormat %08X tag %X, %u ch, %u Hz", v.obj, v.tag, v.channels, v.rate);
    v.freq = 0;  // the XDK sets the pitch back to the new format's own rate
    v.step_was = 0;
    v.block = -1;
    return 0;
}
STREAM(Release, 1) {
    if (--v.refs > 0) return uint32_t(v.refs);
    FlushStream(v);
    uint32_t obj = v.obj;
    g_voices.erase(obj);
    mem::FreeSystem(obj);
    return 0;
}
STREAM(GetInfo, 2) {
    uint32_t info = a[1];
    W32(info, 0x3);  // fixed sample size, fixed packet alignment
    W32(info + 4, v.tag == 0x69 ? 36u * v.channels : v.align);
    W32(info + 8, 0);
    W32(info + 12, 0);
    return 0;
}
STREAM(GetStatus, 2) {
    W32(a[1], v.packets.size() < v.max_packets ? 1u : 0u);  // XMEDIASTATUS_ACCEPT_INPUT
    return 0;
}
STREAM(Process, 3) {
    uint32_t in = a[1];
    if (!in) return 0;
    Packet pk{R32(in), R32(in + 4), R32(in + 8), R32(in + 12), R32(in + 16)};
    if (pk.completed_ptr) W32(pk.completed_ptr, 0);
    if (pk.status_ptr) W32(pk.status_ptr, kPacketPending);
    v.packets.push_back(pk);
    if (!v.active) v.hold = kStartHold;
    v.active = true;
    v.ending = false;
    return 0;
}
STREAM(Discontinuity, 1) {
    if (!v.packets.empty()) v.ending = true;
    else if (v.active) FlushStream(v);
    return 0;
}
STREAM(Flush, 1) {
    FlushStream(v);
    return 0;
}
STREAM(FlushEx, 4) {
    if (a[3] && !v.active) return 0;
    FlushStream(v);
    return 0;
}
STREAM(Pause, 2) {
    v.paused = a[1] == 1;
    v.sync = a[1] == 2;
    return 0;
}
STREAM(SetVolume, 2) {
    v.volume = Db(int32_t(a[1]));
    return 0;
}
STREAM(SetFrequency, 2) {
    v.freq = a[1];
    return 0;
}
STREAM(SetFilter, 2) {
    SetFilter(v, a[1]);
    return 0;
}
// the library's own writes voice registers a host stream does not have; envelopes and the LFO are not played
HLE_STDCALL(IDirectSoundStream_SetEG, 2) { return 0; }
HLE_STDCALL(IDirectSoundStream_SetLFO, 2) { return 0; }
HLE_STDCALL(IDirectSoundStream_Use3DVoiceData, 2) { return 0; }
HLE_STDCALL(IDirectSoundStream_Set3DVoiceData, 2) { return 0; }
HLE_STDCALL(IDirectSoundStream_SetOutputBuffer, 2) { return 0; }  // the voice keeps its own mix bins
HLE_STDCALL(IDirectSoundStream_SetPitch, 2) {
    GuestLock lock;
    Voice* v = Find(a[0]);
    if (!v) return 0x80004005u;
    v->freq = PitchToFreq(int32_t(a[1]));
    return 0;
}
HLE_STDCALL(IDirectSoundStream_GetVoiceProperties, 2) {
    GuestLock lock;
    Voice* v = Find(a[0]);
    if (!v) return 0x80004005u;
    VoiceProps(*v, a[1]);
    return 0;
}
STREAM(SetHeadroom, 2) {
    v.headroom = Db(-int32_t(a[1]));
    return 0;
}
STREAM(SetMixBinVolumes, 2) {
    SetBinVolumes(v, a[1]);
    return 0;
}
STREAM(SetMixBins, 2) {
    SetBins(v, a[1]);
    return 0;
}
STREAM(SetMode, 3) {
    v.mode = a[1];
    return 0;
}
STREAM(SetRolloffCurve, 4) {
    v.curve.clear();
    for (uint32_t i = 0; a[1] && i < std::min<uint32_t>(a[2], 64); i++) v.curve.push_back(F32(R32(a[1] + i * 4)));
    return 0;
}
STREAM(SetMaxDistance, 3) {
    v.max_dist = F32(a[1]);
    return 0;
}
STREAM(SetMinDistance, 3) {
    v.min_dist = F32(a[1]);
    return 0;
}
// accepted, the mixer has no Doppler: the library's own writes through the voice it never made
STREAM(SetDopplerFactor, 3) { return 0; }
STREAM(SetPosition, 5) {
    for (int i = 0; i < 3; i++) v.p[i] = F32(a[1 + i]);
    return 0;
}
STREAM(SetVelocity, 5) { return 0; }
STREAM(SetI3DL2Source, 3) { return 0; }
