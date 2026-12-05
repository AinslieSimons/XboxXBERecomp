// The sound output on macOS, by the speakers setting (app.h):
//
// Stereo: an SDL stream on the default output, as it always was; also every fallback below.
// Dolby Digital 5.1 (the default): when the default output offers an AC-3 bitstream format at 48 kHz (HDMI, optical; a
//   TV passes it on over ARC or optical to a sound system, which no 6 channel LPCM can take), the device is taken for
//   this process (hog mode, no mixing), its stream switched to that format, and the mixer's 6 channels encoded to
//   AC-3 5.1 at 640 kbit/s (audio/ac3.h) and sent as IEC 61937 bursts. One AC-3 frame (1536 samples, 32 ms) is made
//   whenever the device has asked for all of the last, so it adds at most 32 ms. Hog mode or the format refused:
//   stereo, the device given back as it was. Given back on the way out too (atexit) and when the setting changes.
// LPCM 5.1: when the default output has 6 channels or more and its preferred channel layout (Audio MIDI Setup >
//   Configure Speakers) names a centre, an LFE and a surround pair, a Core Audio output unit on that device takes the
//   mixer's 6 channels (the Xbox's mix bin order: front left, front right, centre, LFE, back left, back right), each on
//   the device channel its layout gives it (an HDMI receiver: 1 L, 2 R, 3 LFE, 4 C, 5 Ls, 6 Rs), the rest silent. A
//   device reporting 6 channels is not enough on its own: a TV takes 8 channel LPCM and plays only two.
// Checked twice a second: a device plugged in or out, a new default output, the setting changed, or a Dolby Digital
// stream found back on LPCM (an HDMI link renegotiated) opens the right one; a refused 5.1 is tried again after 10 s.
//
// Testing: XBE_AUDIO_WAV=file records what the mixer hands the output (16 bit, 2 or 6 channels; channels in the mix
// bin order), XBE_MUTE=1 then silences the speakers (Dolby Digital: silence encoded), XBE_SPEAKERS=5.1 mixes 5.1 on
// any device (recorded as 6 channels, played folded to stereo), XBE_SPEAKERS=stereo|dolby|lpcm in place of the setting.
#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include "app/app.h"
#include "audio/ac3.h"
#include "audio/audio.h"
#include "core/log.h"

namespace audio {
namespace {

std::function<void(float*, uint32_t, uint32_t)>* g_pull = nullptr;

// XBE_SPEAKERS: "5.1" a 6 channel mix on any device (kFolded), "stereo", "dolby" or "lpcm" in place of the setting
constexpr int kFolded = 6, kNotForced = -1;
int ForcedSpeakers() {
    static const int f = [] {
        const char* e = std::getenv("XBE_SPEAKERS");
        if (!e) return kNotForced;
        if (!std::strcmp(e, "5.1") || !std::strcmp(e, "6")) return kFolded;
        if (!std::strcmp(e, "stereo") || !std::strcmp(e, "2")) return 1;
        if (!std::strcmp(e, "dolby") || !std::strcmp(e, "ac3")) return 0;
        if (!std::strcmp(e, "lpcm")) return 2;
        return kNotForced;
    }();
    return f;
}
// the speakers setting (app.h: 0 Dolby Digital, 1 stereo, 2 LPCM) or kFolded
int Speakers() { return ForcedSpeakers() != kNotForced ? ForcedSpeakers() : int(app::Get().speakers % 3); }

bool Muted() {
    static const bool mute = std::getenv("XBE_MUTE") && *std::getenv("XBE_MUTE") == '1';
    return mute;
}

// XBE_AUDIO_WAV=file (testing): what the mixer hands the output, 16 bit at kRate, beside the executable unless a path;
// its header is kept current, so the file plays even if the game is killed. The channels are the first block's; a
// later block of another count ends the recording
void Record(const float* buf, uint32_t frames, uint32_t ch) {
    static FILE* wav = [] {
        const char* e = std::getenv("XBE_AUDIO_WAV");
        if (!e || !*e) return (FILE*)nullptr;
        std::filesystem::path p = e;
        if (p.is_relative()) p = app::ExeDir() / p;
        FILE* f = std::fopen(p.string().c_str(), "wb");
        if (f) LOGR("audio: recording the output to %s", p.string().c_str());
        return f;
    }();
    if (!wav) return;
    static uint32_t bytes = 0, channels = 0;
    if (!channels) channels = ch;
    if (ch != channels) {
        LOGR("audio: the output went from %u to %u channels: recording ended", channels, ch);
        std::fclose(wav);
        wav = nullptr;
        return;
    }
    static std::vector<int16_t> pcm;
    pcm.resize(size_t(frames) * ch);
    for (size_t i = 0; i < pcm.size(); i++) pcm[i] = int16_t(std::lround(std::clamp(buf[i], -1.0f, 1.0f) * 32767));
    std::fseek(wav, 44 + long(bytes), SEEK_SET);
    std::fwrite(pcm.data(), 2, pcm.size(), wav);
    bytes += uint32_t(pcm.size() * 2);
    auto u32 = [](uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = uint8_t(v >> (8 * i)); };
    uint8_t h[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 16, 0, 0, 0, 1, 0, uint8_t(channels), 0};
    u32(h + 4, 36 + bytes);
    u32(h + 24, kRate);
    u32(h + 28, kRate * 2 * channels);
    h[32] = uint8_t(2 * channels), h[34] = 16;
    std::memcpy(h + 36, "data", 4);
    u32(h + 40, bytes);
    std::fseek(wav, 0, SEEK_SET);
    std::fwrite(h, 1, 44, wav);
    std::fflush(wav);
}

// ---- stereo through SDL

SDL_AudioStream* g_sdl = nullptr;

void SdlPull(void*, SDL_AudioStream* stream, int additional, int) {
    static std::vector<float> buf, six;
    // paused (app::Paused): the mixer is not pulled, so the title's sound and its sample clock stand still
    if (additional <= 0 || app::Paused()) return;
    int frames = additional / 8;
    buf.resize(size_t(frames) * 2);
    if (ForcedSpeakers() == kFolded) {
        // testing 5.1 on a stereo device: mixed and recorded as 6, played folded down
        six.resize(size_t(frames) * 6);
        (*g_pull)(six.data(), uint32_t(frames), 6);
        Record(six.data(), uint32_t(frames), 6);
        for (int i = 0; i < frames; i++) {
            const float* s = &six[size_t(i) * 6];
            const float c = s[2] * 0.707f;
            buf[size_t(i) * 2] = std::clamp(s[0] + c + s[4] * 0.707f, -1.0f, 1.0f);
            buf[size_t(i) * 2 + 1] = std::clamp(s[1] + c + s[5] * 0.707f, -1.0f, 1.0f);
        }
    } else {
        (*g_pull)(buf.data(), uint32_t(frames), 2);
        Record(buf.data(), uint32_t(frames), 2);
    }
    // testing: nothing from the speakers (after the recording, which keeps the sound)
    if (Muted()) std::fill(buf.begin(), buf.end(), 0.0f);
    SDL_PutAudioStreamData(stream, buf.data(), frames * 8);
}

bool OpenSdl() {
    SDL_AudioSpec spec{SDL_AUDIO_F32, 2, int(kRate)};
    g_sdl = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, SdlPull, nullptr);
    if (!g_sdl) {
        LOGE("audio: no output: %s", SDL_GetError());
        return false;
    }
    SDL_ResumeAudioStreamDevice(g_sdl);
    LOGR("audio: SDL output at %u Hz", kRate);
    return true;
}

void CloseSdl() {
    if (g_sdl) SDL_DestroyAudioStream(g_sdl);
    g_sdl = nullptr;
}

// ---- 5.1 through a Core Audio output unit

template <class T>
bool Get(AudioObjectID obj, AudioObjectPropertySelector sel, AudioObjectPropertyScope scope, T& out) {
    AudioObjectPropertyAddress a{sel, scope, kAudioObjectPropertyElementMain};
    UInt32 size = sizeof(T);
    return AudioObjectGetPropertyData(obj, &a, 0, nullptr, &size, &out) == noErr;
}

std::vector<uint8_t> GetBytes(AudioObjectID obj, AudioObjectPropertySelector sel, AudioObjectPropertyScope scope) {
    AudioObjectPropertyAddress a{sel, scope, kAudioObjectPropertyElementMain};
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(obj, &a, 0, nullptr, &size) != noErr || !size) return {};
    std::vector<uint8_t> b(size);
    if (AudioObjectGetPropertyData(obj, &a, 0, nullptr, &size, b.data()) != noErr) return {};
    b.resize(size);
    return b;
}

UInt32 OutputChannels(AudioObjectID dev) {
    std::vector<uint8_t> b = GetBytes(dev, kAudioDevicePropertyStreamConfiguration, kAudioObjectPropertyScopeOutput);
    if (b.empty()) return 0;
    auto* l = reinterpret_cast<AudioBufferList*>(b.data());
    UInt32 n = 0;
    for (UInt32 i = 0; i < l->mNumberBuffers; i++) n += l->mBuffers[i].mNumberChannels;
    return n;
}

// the device's preferred layout, a label a channel
std::vector<AudioChannelLabel> Labels(AudioObjectID dev) {
    std::vector<uint8_t> b = GetBytes(dev, kAudioDevicePropertyPreferredChannelLayout, kAudioObjectPropertyScopeOutput);
    if (b.size() < offsetof(AudioChannelLayout, mChannelDescriptions)) return {};
    auto* l = reinterpret_cast<AudioChannelLayout*>(b.data());
    std::vector<AudioChannelLabel> labels;
    if (l->mChannelLayoutTag == kAudioChannelLayoutTag_UseChannelDescriptions) {
        for (UInt32 i = 0; i < l->mNumberChannelDescriptions; i++) labels.push_back(l->mChannelDescriptions[i].mChannelLabel);
        return labels;
    }
    const bool bitmap = l->mChannelLayoutTag == kAudioChannelLayoutTag_UseChannelBitmap;
    const AudioFormatPropertyID prop = bitmap ? kAudioFormatProperty_ChannelLayoutForBitmap : kAudioFormatProperty_ChannelLayoutForTag;
    const void* spec = bitmap ? (const void*)&l->mChannelBitmap : (const void*)&l->mChannelLayoutTag;
    UInt32 size = 0;
    if (AudioFormatGetPropertyInfo(prop, sizeof(UInt32), spec, &size) != noErr) return {};
    std::vector<uint8_t> e(size);
    if (AudioFormatGetProperty(prop, sizeof(UInt32), spec, &size, e.data()) != noErr) return {};
    auto* x = reinterpret_cast<AudioChannelLayout*>(e.data());
    for (UInt32 i = 0; i < x->mNumberChannelDescriptions; i++) labels.push_back(x->mChannelDescriptions[i].mChannelLabel);
    return labels;
}

enum class Out { stereo, lpcm, dolby };
struct Plan {
    Out out = Out::stereo;
    AudioObjectID dev = 0;
    UInt32 channels = 0;
    int map[6] = {-1, -1, -1, -1, -1, -1};  // LPCM: device channel of each mix bin 0-5
    AudioStreamID stream = 0;               // Dolby Digital: the output stream, its index and its bitstream format
    UInt32 stream_index = 0;
    AudioStreamBasicDescription format{};
    std::string why;  // stereo: the reason, for the log
    bool operator==(const Plan& o) const {
        return out == o.out && dev == o.dev && channels == o.channels && std::equal(map, map + 6, o.map) &&
               stream == o.stream && format.mFormatID == o.format.mFormatID;
    }
};

std::string DeviceName(AudioObjectID dev) {
    CFStringRef name = nullptr;
    Get(dev, kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, name);
    char b[256] = "?";
    if (name) {
        CFStringGetCString(name, b, sizeof b, kCFStringEncodingUTF8);
        CFRelease(name);
    }
    return b;
}

bool IsBitstream(UInt32 id) { return id == kAudioFormat60958AC3 || id == kAudioFormatAC3 || id == 'IAC3'; }

// the device's first output stream offering AC-3 as 16 bit stereo words at 48 kHz
bool FindBitstream(AudioObjectID dev, Plan& p) {
    std::vector<uint8_t> sb = GetBytes(dev, kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput);
    const auto* streams = reinterpret_cast<const AudioStreamID*>(sb.data());
    for (size_t s = 0; s < sb.size() / sizeof(AudioStreamID); s++) {
        std::vector<uint8_t> fb = GetBytes(streams[s], kAudioStreamPropertyAvailablePhysicalFormats, kAudioObjectPropertyScopeGlobal);
        const auto* f = reinterpret_cast<const AudioStreamRangedDescription*>(fb.data());
        for (size_t k = 0; k < fb.size() / sizeof(AudioStreamRangedDescription); k++) {
            const AudioStreamBasicDescription& d = f[k].mFormat;
            if (IsBitstream(d.mFormatID) && d.mChannelsPerFrame == 2 && d.mBitsPerChannel == 16 &&
                (d.mSampleRate == 48000 || (d.mSampleRate == 0 && f[k].mSampleRateRange.mMinimum <= 48000 &&
                                            f[k].mSampleRateRange.mMaximum >= 48000))) {
                p.format = d;
                p.format.mSampleRate = 48000;
                p.stream = streams[s];
                p.stream_index = UInt32(s);
                return true;
            }
        }
    }
    return false;
}

Plan Decide() {
    Plan p;
    const int speakers = Speakers();
    if (speakers == 1) return p.why = "speakers set to stereo", p;
    if (speakers == kFolded) return p.why = "XBE_SPEAKERS=5.1 on the stereo output, for testing", p;
    AudioObjectID dev = 0;
    Get(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, dev);
    if (!dev) return p.why = "no default output", p;
    if (speakers == 0) {
        if (!FindBitstream(dev, p))
            return Plan{.why = "\"" + DeviceName(dev) + "\" takes no Dolby Digital (no AC-3 bitstream format at 48 kHz)"};
        p.out = Out::dolby;
        p.dev = dev;
        return p;
    }
    const UInt32 n = OutputChannels(dev);
    if (n < 6) return p.why = "the output has " + std::to_string(n) + " channels", p;
    const std::vector<AudioChannelLabel> labels = Labels(dev);
    auto find = [&](std::initializer_list<AudioChannelLabel> want) {
        for (AudioChannelLabel w : want)
            for (size_t c = 0; c < labels.size() && c < n; c++)
                if (labels[c] == w) return int(c);
        return -1;
    };
    p.map[0] = find({kAudioChannelLabel_Left});
    p.map[1] = find({kAudioChannelLabel_Right});
    p.map[2] = find({kAudioChannelLabel_Center});
    p.map[3] = find({kAudioChannelLabel_LFEScreen});
    p.map[4] = find({kAudioChannelLabel_LeftSurround, kAudioChannelLabel_LeftSurroundDirect, kAudioChannelLabel_RearSurroundLeft});
    p.map[5] = find({kAudioChannelLabel_RightSurround, kAudioChannelLabel_RightSurroundDirect, kAudioChannelLabel_RearSurroundRight});
    for (int m : p.map)
        if (m < 0)
            return Plan{.why = "the output's " + std::to_string(n) +
                               " channels have no centre, LFE and surround pair in its speaker setup (Audio MIDI Setup > "
                               "Configure Speakers)"};
    p.out = Out::lpcm;
    p.dev = dev;
    p.channels = n;
    return p;
}

struct Hal {
    AudioUnit unit = nullptr;
    Plan plan;
    std::vector<float> mix;
};
Hal* g_hal = nullptr;

OSStatus HalPull(void* ref, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 frames, AudioBufferList* io) {
    auto* h = static_cast<Hal*>(ref);
    for (UInt32 b = 0; b < io->mNumberBuffers; b++) std::memset(io->mBuffers[b].mData, 0, io->mBuffers[b].mDataByteSize);
    // paused (app::Paused): the mixer is not pulled, so the title's sound and its sample clock stand still
    if (app::Paused()) return noErr;
    h->mix.resize(size_t(frames) * 6);
    (*g_pull)(h->mix.data(), frames, 6);
    Record(h->mix.data(), frames, 6);
    if (Muted()) return noErr;
    // non-interleaved: one buffer a device channel
    for (int o = 0; o < 6; o++) {
        const int c = h->plan.map[o];
        if (c < 0 || UInt32(c) >= io->mNumberBuffers) continue;
        auto* d = static_cast<float*>(io->mBuffers[c].mData);
        const UInt32 n = std::min<UInt32>(frames, io->mBuffers[c].mDataByteSize / 4);
        for (UInt32 i = 0; i < n; i++) d[i] = h->mix[size_t(i) * 6 + o];
    }
    return noErr;
}

bool OpenHal(const Plan& p) {
    AudioComponentDescription d{kAudioUnitType_Output, kAudioUnitSubType_HALOutput, kAudioUnitManufacturer_Apple, 0, 0};
    AudioComponent comp = AudioComponentFindNext(nullptr, &d);
    auto* h = new Hal;
    h->plan = p;
    auto fail = [&](const char* what, OSStatus e) {
        LOGE("audio: 5.1 output on \"%s\": %s (%d), stereo instead", DeviceName(p.dev).c_str(), what, int(e));
        if (h->unit) AudioComponentInstanceDispose(h->unit);
        delete h;
        return false;
    };
    OSStatus e = comp ? AudioComponentInstanceNew(comp, &h->unit) : -1;
    if (e != noErr) return fail("no output unit", e);
    AudioObjectID dev = p.dev;
    e = AudioUnitSetProperty(h->unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &dev, sizeof dev);
    if (e != noErr) return fail("the device was refused", e);
    // the device's channels as they are, float, at the mixer's rate (the unit converts to the device's)
    AudioStreamBasicDescription f{};
    f.mSampleRate = kRate;
    f.mFormatID = kAudioFormatLinearPCM;
    f.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
    f.mChannelsPerFrame = p.channels;
    f.mFramesPerPacket = 1;
    f.mBitsPerChannel = 32;
    f.mBytesPerFrame = f.mBytesPerPacket = 4;
    e = AudioUnitSetProperty(h->unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &f, sizeof f);
    if (e != noErr) return fail("the format was refused", e);
    AURenderCallbackStruct cb{HalPull, h};
    e = AudioUnitSetProperty(h->unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof cb);
    if (e != noErr) return fail("no render callback", e);
    if ((e = AudioUnitInitialize(h->unit)) != noErr) return fail("cannot initialise", e);
    if ((e = AudioOutputUnitStart(h->unit)) != noErr) return fail("cannot start", e);
    g_hal = h;
    static const char* kBins[6] = {"FL", "FR", "C", "LFE", "BL", "BR"};
    std::string map;
    for (int o = 0; o < 6; o++) map += std::string(o ? ", " : "") + kBins[o] + " " + std::to_string(p.map[o] + 1);
    LOGR("audio: 5.1 output on \"%s\" (%u channels) at %u Hz: %s", DeviceName(p.dev).c_str(), p.channels, kRate, map.c_str());
    return true;
}

void CloseHal() {
    if (!g_hal) return;
    AudioOutputUnitStop(g_hal->unit);
    AudioUnitUninitialize(g_hal->unit);
    AudioComponentInstanceDispose(g_hal->unit);
    delete g_hal;
    g_hal = nullptr;
}

// ---- Dolby Digital: the device for this process, its stream on AC-3, IEC 61937 bursts

struct Dolby {
    Plan plan;
    AudioStreamBasicDescription was{};
    UInt32 mix_was = 1;
    bool mix_settable = false, hogged = false;
    AudioObjectID default_was = 0;  // the default output before: macOS moves it off a device taken by one process
    AudioDeviceIOProcID proc = nullptr;
    Ac3Encoder enc;
    std::vector<float> pcm = std::vector<float>(size_t(Ac3Encoder::kFrameSamples) * 6);
    std::vector<uint8_t> frame = std::vector<uint8_t>(Ac3Encoder::kFrameBytes);
    std::vector<int16_t> words = std::vector<int16_t>(size_t(Ac3Encoder::kFrameSamples) * 2);
    std::vector<uint8_t> queue;  // bytes made and not yet sent, from head
    size_t head = 0;
    std::atomic<bool> on{false};  // the stream is on AC-3: bursts played as LPCM would be loud noise, so silence if not
    bool listening = false;
};
Dolby* g_dolby = nullptr;

// one more AC-3 frame of the mixer's sound (silence while paused: the receiver keeps its lock), as the stream's bytes
void MakeFrame(Dolby& d) {
    const uint32_t n = Ac3Encoder::kFrameSamples;
    if (app::Paused()) {
        std::fill(d.pcm.begin(), d.pcm.end(), 0.0f);
    } else {
        (*g_pull)(d.pcm.data(), n, 6);
        Record(d.pcm.data(), n, 6);
        if (Muted()) std::fill(d.pcm.begin(), d.pcm.end(), 0.0f);
        for (float& x : d.pcm) x = std::clamp(x, -1.0f, 1.0f);
    }
    d.enc.Encode(d.pcm.data(), d.frame.data());
    Iec61937Ac3(d.frame.data(), uint32_t(d.frame.size()), d.words.data());
    const bool big = (d.plan.format.mFormatFlags & kAudioFormatFlagIsBigEndian) != 0;
    if (d.head) {
        d.queue.erase(d.queue.begin(), d.queue.begin() + long(d.head));
        d.head = 0;
    }
    for (int16_t w : d.words) {
        const uint16_t v = uint16_t(w);
        d.queue.push_back(uint8_t(big ? v >> 8 : v));
        d.queue.push_back(uint8_t(big ? v : v >> 8));
    }
}

OSStatus DolbyPull(AudioObjectID, const AudioTimeStamp*, const AudioBufferList*, const AudioTimeStamp*, AudioBufferList* out,
                   const AudioTimeStamp*, void* ref) {
    auto* d = static_cast<Dolby*>(ref);
    for (UInt32 i = 0; i < out->mNumberBuffers; i++) {
        AudioBuffer& buf = out->mBuffers[i];
        if (i != d->plan.stream_index) {
            std::memset(buf.mData, 0, buf.mDataByteSize);
            continue;
        }
        const size_t n = buf.mDataByteSize;
        if (!d->on.load()) {
            std::memset(buf.mData, 0, n);
            continue;
        }
        while (d->queue.size() - d->head < n) MakeFrame(*d);
        std::memcpy(buf.mData, d->queue.data() + d->head, n);
        d->head += n;
    }
    return noErr;
}

AudioObjectPropertyAddress Addr(AudioObjectPropertySelector sel) {
    return {sel, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
}

bool StreamOnAc3(const Plan& p) {
    AudioStreamBasicDescription now{};
    return Get(p.stream, kAudioStreamPropertyPhysicalFormat, kAudioObjectPropertyScopeGlobal, now) &&
           now.mFormatID == p.format.mFormatID;
}

OSStatus FormatChanged(AudioObjectID, UInt32, const AudioObjectPropertyAddress*, void* ref) {
    auto* d = static_cast<Dolby*>(ref);
    d->on = StreamOnAc3(d->plan);
    return noErr;
}

// the device as it was: its stream's format, mixing, and no longer this process's
void GiveBack(Dolby* d) {
    if (d->listening) {
        const AudioObjectPropertyAddress fa = Addr(kAudioStreamPropertyPhysicalFormat);
        AudioObjectRemovePropertyListener(d->plan.stream, &fa, FormatChanged, d);
    }
    if (d->proc) {
        AudioDeviceStop(d->plan.dev, d->proc);
        AudioDeviceDestroyIOProcID(d->plan.dev, d->proc);
    }
    if (d->was.mFormatID) {
        const AudioObjectPropertyAddress fa = Addr(kAudioStreamPropertyPhysicalFormat);
        AudioObjectSetPropertyData(d->plan.stream, &fa, 0, nullptr, sizeof d->was, &d->was);
    }
    if (d->mix_settable) {
        const AudioObjectPropertyAddress ma = Addr(kAudioDevicePropertySupportsMixing);
        AudioObjectSetPropertyData(d->plan.dev, &ma, 0, nullptr, sizeof d->mix_was, &d->mix_was);
    }
    if (d->hogged) {
        pid_t none = -1;
        const AudioObjectPropertyAddress ha = Addr(kAudioDevicePropertyHogMode);
        AudioObjectSetPropertyData(d->plan.dev, &ha, 0, nullptr, sizeof none, &none);
    }
    AudioObjectID now = 0;
    Get(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, now);
    if (d->default_was && now != d->default_was) {
        const AudioObjectPropertyAddress da = Addr(kAudioHardwarePropertyDefaultOutputDevice);
        AudioObjectSetPropertyData(kAudioObjectSystemObject, &da, 0, nullptr, sizeof d->default_was, &d->default_was);
    }
    delete d;
}

bool OpenDolby(const Plan& p) {
    auto* d = new Dolby;
    d->plan = p;
    const std::string name = DeviceName(p.dev);
    auto fail = [&](const char* what, OSStatus e) {
        LOGE("audio: Dolby Digital on \"%s\": %s (%d), stereo instead", name.c_str(), what, int(e));
        GiveBack(d);
        return false;
    };
    Get(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, d->default_was);
    pid_t pid = getpid(), owner = -1;
    const AudioObjectPropertyAddress ha = Addr(kAudioDevicePropertyHogMode);
    OSStatus e = AudioObjectSetPropertyData(p.dev, &ha, 0, nullptr, sizeof pid, &pid);
    Get(p.dev, kAudioDevicePropertyHogMode, kAudioObjectPropertyScopeGlobal, owner);
    if (e != noErr || owner != pid) return fail("the device could not be taken (hog mode)", e);
    d->hogged = true;
    const AudioObjectPropertyAddress ma = Addr(kAudioDevicePropertySupportsMixing);
    Boolean settable = false;
    if (Get(p.dev, kAudioDevicePropertySupportsMixing, kAudioObjectPropertyScopeGlobal, d->mix_was) &&
        AudioObjectIsPropertySettable(p.dev, &ma, &settable) == noErr && settable) {
        d->mix_settable = true;
        UInt32 off = 0;
        AudioObjectSetPropertyData(p.dev, &ma, 0, nullptr, sizeof off, &off);
    }
    Get(p.stream, kAudioStreamPropertyPhysicalFormat, kAudioObjectPropertyScopeGlobal, d->was);
    const AudioObjectPropertyAddress fa = Addr(kAudioStreamPropertyPhysicalFormat);
    e = AudioObjectSetPropertyData(p.stream, &fa, 0, nullptr, sizeof p.format, &p.format);
    if (e != noErr) return fail("the AC-3 format was refused", e);
    bool on = false;
    for (int i = 0; i < 40 && !(on = StreamOnAc3(p)); i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (!on) return fail("the stream did not change to AC-3", 0);
    d->on = true;
    d->listening = AudioObjectAddPropertyListener(p.stream, &fa, FormatChanged, d) == noErr;
    if ((e = AudioDeviceCreateIOProcID(p.dev, DolbyPull, d, &d->proc)) != noErr) return fail("no IO proc", e);
    if ((e = AudioDeviceStart(p.dev, d->proc)) != noErr) return fail("cannot start", e);
    g_dolby = d;
    const UInt32 id = p.format.mFormatID;
    LOGR("audio: Dolby Digital 5.1 on \"%s\": AC-3 640 kbit/s in IEC 61937 bursts, format '%c%c%c%c' %s endian, the device "
         "taken for the game",
         name.c_str(), char(id >> 24), char(id >> 16), char(id >> 8), char(id),
         (p.format.mFormatFlags & kAudioFormatFlagIsBigEndian) ? "big" : "little");
    return true;
}

void CloseDolby() {
    if (!g_dolby) return;
    Dolby* d = g_dolby;
    g_dolby = nullptr;
    GiveBack(d);
}

Plan g_plan;
// a 5.1 output that failed to open: not tried again for 10 s
Plan g_refused;
std::chrono::steady_clock::time_point g_refused_at;

void Open(const Plan& p) {
    g_plan = p;
    if (p.out == Out::dolby && OpenDolby(p)) return;
    if (p.out == Out::lpcm && OpenHal(p)) return;
    if (p.out == Out::stereo) LOGR("audio: stereo: %s", p.why.c_str());
    else g_refused = p, g_refused_at = std::chrono::steady_clock::now();
    g_plan.out = Out::stereo;
    OpenSdl();
}

}  // namespace

void StartOutput(std::function<void(float*, uint32_t, uint32_t)> render) {
    g_pull = new std::function<void(float*, uint32_t, uint32_t)>(std::move(render));
    static std::mutex& lock = *new std::mutex;  // the watcher's changes against the way out (never destroyed)
    {
        std::lock_guard l(lock);
        Open(Decide());
    }
    // the device given back on the way out: left on AC-3, nothing else could play on it
    std::atexit([] {
        std::lock_guard l(lock);
        CloseDolby();
    });
    // a device plugged in or out, a new default output, the setting changed: the right output opened
    std::thread([] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            std::lock_guard l(lock);
            // the device taken for Dolby Digital kept while it is there and the setting asks for it: taking it makes macOS
            // move the default output to another device, which is not a reason to let it go
            UInt32 alive = 0;
            const bool held = g_dolby && Speakers() == 0 &&
                              Get(g_plan.dev, kAudioDevicePropertyDeviceIsAlive, kAudioObjectPropertyScopeGlobal, alive) &&
                              alive;
            const Plan p = held ? g_plan : Decide();
            const bool same = p.out == g_plan.out && (p.out == Out::stereo || p == g_plan);  // SDL follows the default itself
            // an HDMI link renegotiated puts the stream back on LPCM: switched again
            const bool lost = same && g_dolby && !StreamOnAc3(g_plan);
            if (same && !lost) continue;
            if (!lost && p.out != Out::stereo && p == g_refused &&
                std::chrono::steady_clock::now() - g_refused_at < std::chrono::seconds(10))
                continue;
            if (lost) LOGR("audio: the Dolby Digital stream went back to LPCM: switching it again");
            CloseDolby();
            CloseHal();
            CloseSdl();
            Open(p);
        }
    }).detach();
}

}  // namespace audio
