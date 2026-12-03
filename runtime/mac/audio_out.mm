// The sound output on macOS.
//
// Stereo: an SDL stream on the default output, as it always was. 5.1: when the default output has 6 channels or more
// and its preferred channel layout (Audio MIDI Setup > Configure Speakers) names a centre, an LFE and a surround pair,
// and the speakers setting is Auto, a Core Audio output unit on that device takes the mixer's 6 channels (the Xbox's
// mix bin order: front left, front right, centre, LFE, back left, back right), each on the device channel its layout
// gives it (an HDMI receiver: 1 L, 2 R, 3 LFE, 4 C, 5 Ls, 6 Rs), the rest silent. Checked twice a second: a device
// plugged in or out, a new default output or the setting changed opens the right one.
//
// Testing: XBE_AUDIO_WAV=file records what the mixer hands the output (16 bit, 2 or 6 channels; channels in the mix
// bin order), XBE_MUTE=1 then silences the speakers, XBE_SPEAKERS=5.1 mixes 5.1 on any device (recorded as 6
// channels, played folded to stereo), XBE_SPEAKERS=stereo forces stereo.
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

#include "app/app.h"
#include "audio/audio.h"
#include "core/log.h"

namespace audio {
namespace {

std::function<void(float*, uint32_t, uint32_t)>* g_pull = nullptr;

// XBE_SPEAKERS: "5.1" a 6 channel mix on any device, "stereo" never 6; else the setting
int ForcedSpeakers() {
    static const int f = [] {
        const char* e = std::getenv("XBE_SPEAKERS");
        if (!e) return 0;
        if (!std::strcmp(e, "5.1") || !std::strcmp(e, "6")) return 6;
        if (!std::strcmp(e, "stereo") || !std::strcmp(e, "2")) return 2;
        return 0;
    }();
    return f;
}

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
    if (ForcedSpeakers() == 6) {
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

struct Plan {
    bool surround = false;
    AudioObjectID dev = 0;
    UInt32 channels = 0;
    int map[6] = {-1, -1, -1, -1, -1, -1};  // device channel of each mix bin 0-5
    std::string why;                         // stereo: the reason, for the log
    bool operator==(const Plan& o) const {
        return surround == o.surround && dev == o.dev && channels == o.channels && std::equal(map, map + 6, o.map);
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

Plan Decide() {
    Plan p;
    const int forced = ForcedSpeakers();
    if (forced == 2 || (!forced && app::Get().speakers == 1)) return p.why = "speakers set to stereo", p;
    if (forced == 6) return p.why = "XBE_SPEAKERS=5.1 on the stereo output, for testing", p;
    AudioObjectID dev = 0;
    Get(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, dev);
    if (!dev) return p.why = "no default output", p;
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
    p.surround = true;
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

Plan g_plan;

void Open(const Plan& p) {
    g_plan = p;
    if (p.surround && OpenHal(p)) return;
    if (!p.surround) LOGR("audio: stereo: %s", p.why.c_str());
    g_plan.surround = false;
    OpenSdl();
}

}  // namespace

void StartOutput(std::function<void(float*, uint32_t, uint32_t)> render) {
    g_pull = new std::function<void(float*, uint32_t, uint32_t)>(std::move(render));
    Open(Decide());
    // a device plugged in or out, a new default output, the setting changed: the right output opened
    std::thread([] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const Plan p = Decide();
            if (p.surround == g_plan.surround && (!p.surround || p == g_plan)) continue;  // SDL follows the default itself
            CloseHal();
            CloseSdl();
            Open(p);
        }
    }).detach();
}

}  // namespace audio
