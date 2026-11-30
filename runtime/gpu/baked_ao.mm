// Baked ambient occlusion: gpu/baked_ao.h says what it is.
#import <Metal/Metal.h>

#include "gpu/baked_ao.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "gpu/ao_bake.h"
#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

namespace gpu::ao {
namespace {

using Clock = std::chrono::steady_clock;

// the bake as a game draws (gpu/ao_bake.h has how): a value every kTexel metres along a triangle's longest edge, at most
// kCap. A scene baked whole beforehand (tools/aobake, scene_<id>.pre beside the cache) is loaded in its place, at once and
// before the scene's first draw: nothing is baked then, nothing fades in
using core::Mesh, core::Meshes, core::ValuesOf, core::Bounds, core::kTriCapacity, core::kValCapacity;
constexpr uint32_t kRays = 128;
// XBE_AO_TEXEL (metres) and XBE_AO_CAP (testing, to compare): the grid's spacing, and the most steps along a triangle's
// longest edge. A city's walls are mostly triangles tens of metres long, so the cap sets their spacing
float EnvOr(const char* name, float otherwise, float least, float most) {
    const char* e = std::getenv(name);
    return e && *e ? std::clamp(float(std::atof(e)), least, most) : otherwise;
}
const float kTexel = EnvOr("XBE_AO_TEXEL", 0.25f, 0.05f, 4.0f);
const uint32_t kCap = uint32_t(EnvOr("XBE_AO_CAP", 16, 1, 255));  // a byte a triangle holds its steps
constexpr size_t kBatchTriangles = 20000;                            // a bake starts at this many new triangles
constexpr auto kBatchAge = std::chrono::seconds(3);                  // or when the oldest has waited this long
// the world's meshes within kNear of a prop first seen are baked again, once none has come by them for kQuiet, or the
// first has waited kLongest
constexpr float kNear = 2.0f;
constexpr auto kQuiet = std::chrono::seconds(5), kLongest = std::chrono::seconds(20);

struct Store {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t want = 0, scene = 0;            // asked for, loaded
    std::atomic<uint32_t> ready{0};          // the scene loaded and taking draws
    std::atomic<uint32_t> gen{1};            // counts changes a waiting draw should look again for
    std::unordered_map<uint64_t, Mesh> meshes;
    std::deque<uint64_t> pending;
    std::unordered_multimap<uint64_t, uint64_t> props;  // a prop's object hash to its meshes
    std::unordered_set<uint64_t> dirty;                 // the world's meshes to bake again for new props beside them
    Clock::time_point dirty_first, dirty_last;
    size_t pending_tris = 0, total_tris = 0;
    Clock::time_point oldest;
    id<MTLDevice> dev;
    id<MTLBuffer> tri, val;
    size_t tri_at = 0, val_at = 0;
    bool started = false;
    // the scene was baked whole beforehand: what a draw does not find in it is counted and added to
    // scene_<id>.missed.bin, for the next whole bake to take in (tools/aobake/city.sh takes the file away as it does)
    bool whole = false;
    size_t found = 0, missed_world = 0, missed_props = 0;
    double reading_ms = 0;  // reading and matching the draws' triangles
    Clock::time_point said;
};
Store& S() {
    static Store s;
    return s;
}

std::filesystem::path FileOf(uint32_t scene, const char* kind = "bin") {
    char name[64];
    std::snprintf(name, sizeof name, "scene_%08X.%s", scene, kind);
    // XBE_AO_DIR: elsewhere (a test keeping its bakes across fresh copies of a game folder)
    if (const char* dir = std::getenv("XBE_AO_DIR"); dir && *dir) return std::filesystem::path(dir) / name;
    return app::ExeDir() / "metalcache" / "ao" / name;
}

// what made a live cache's values: another bake's file is no use
uint64_t Made() {
    const struct {
        float texel, radius, eps, layer, layer_cos;
        uint32_t cap, rays, format;
    } p{kTexel, core::kRadius, core::kEps, core::kLayer, core::kLayerCos, kCap, kRays, core::kFormat};
    return Hash(&p, sizeof p);
}

Meshes Load(uint32_t scene, size_t& records) {
    Meshes out;
    uint64_t made = 0;
    if (core::Read(FileOf(scene), core::kMagicLive, made, out, records) && made != Made()) {
        std::error_code ec;
        std::filesystem::remove(FileOf(scene), ec);
        out.clear(), records = 0;
    }
    // drawn from both sides and baked on one (an older bake): as new, to be baked on both
    for (auto& [content, m] : out)
        if (!m.facing && !core::TwoSided(m)) m.grid.assign(core::TrianglesOf(m), 0), m.values.clear(), m.lit.clear(), m.baked_with = 0;
    return out;
}

void Append(uint32_t scene, const std::vector<std::pair<uint64_t, const Mesh*>>& meshes, bool anew = false) {
    core::Write(FileOf(scene), core::kMagicLive, Made(), meshes, anew);
}

// into the buffers the pixel shaders read, with the store locked; false when they are full
bool Upload(Store& s, Mesh& m) {
    if (m.gpu) return true;
    const size_t n = m.grid.size();
    if (!n || m.values.empty() || s.tri_at + n > kTriCapacity || s.val_at + m.values.size() > kValCapacity) return false;
    uint32_t* t = static_cast<uint32_t*>(s.tri.contents) + s.tri_at * 2;
    uint32_t off = uint32_t(s.val_at);
    // an entry's second word: the grid's steps, 0x100 where the lamps' light follows its values and 0x200 where their
    // shadows' share does (after the light, where both)
    const bool two = core::TwoSided(m);
    const size_t tris = core::TrianglesOf(m);
    for (size_t i = 0; i < n; i++) {
        // two sides: a triangle's two entries beside each other (the grids are all of one side, then all of the other)
        const size_t e = two ? 2 * (i % tris) + i / tris : i;
        t[e * 2] = off;
        t[e * 2 + 1] = m.grid[i] | (i < m.lit.size() ? uint32_t(m.lit[i]) << 8 : 0u);
        off += uint32_t(core::BlockOf(m, i));
    }
    std::memcpy(static_cast<uint8_t*>(s.val.contents) + s.val_at, m.values.data(), m.values.size());
    m.gpu = uint32_t(s.tri_at) + 1;
    m.val_at = uint32_t(s.val_at);
    s.tri_at += n;
    s.val_at += m.values.size();
    return true;
}

void Worker() {
    Store& s = S();
    core::Baker baker;
    if (std::string error; !baker.Init(s.dev, error)) {
        LOGR("baked ao: the bake's shader did not build: %s", error.c_str());
        return;
    }
    std::unique_lock lock(s.mu);
    for (;;) {
        s.cv.wait_for(lock, std::chrono::milliseconds(500));
        if (s.want != s.scene) {
            const uint32_t want = s.want;
            s.ready = 0;
            s.scene = want;
            s.meshes.clear();
            s.props.clear(), s.dirty.clear();
            s.pending.clear();
            s.pending_tris = s.total_tris = 0;
            s.tri_at = s.val_at = 0;
            s.whole = false;
            lock.unlock();
            size_t records = 0;
            auto loaded = Load(want, records);
            // rebakes add records: the file written again with only the latest of each once half of it is old
            if (records > loaded.size() * 2) {
                std::vector<std::pair<uint64_t, const Mesh*>> all;
                for (auto& [content, m] : loaded) all.emplace_back(content, &m);
                Append(want, all, true);
            }
            lock.lock();
            if (s.want != want) continue;
            s.meshes = std::move(loaded);
            size_t stale = 0;
            for (auto& [content, m] : s.meshes) {
                s.total_tris += core::TrianglesOf(m);
                if (m.object) s.props.emplace(m.object, content);
            }
            // baked against a fifth fewer triangles than the scene has now: again, keeping the old values meanwhile
            for (auto& [content, m] : s.meshes)
                if (uint64_t(m.baked_with) * 5 < uint64_t(s.total_tris) * 4) s.pending.push_back(content), s.pending_tris += core::TrianglesOf(m), stale++;
            s.oldest = Clock::now();
            s.ready = want;
            s.gen++;
            LOGR("baked ao: scene %08X: %zu meshes, %zu triangles from the cache, %zu to bake again", want, s.meshes.size(), s.total_tris, stale);
            continue;
        }
        if (!s.dirty.empty() && (Clock::now() - s.dirty_last > kQuiet || Clock::now() - s.dirty_first > kLongest)) {
            const std::unordered_set<uint64_t> waiting(s.pending.begin(), s.pending.end());
            for (uint64_t content : s.dirty) {
                auto it = s.meshes.find(content);
                if (it == s.meshes.end() || waiting.count(content)) continue;
                if (s.pending.empty()) s.oldest = Clock::now();
                s.pending.push_back(content), s.pending_tris += it->second.xyz.size() / 9;
            }
            s.dirty.clear();
        }
        if (s.pending.empty() || (s.pending_tris < kBatchTriangles && Clock::now() - s.oldest < kBatchAge)) continue;
        // a copy of the batch's meshes and the scene, baked unlocked, then put back if the scene is the same
        const uint32_t scene = s.scene;
        std::vector<float> all;
        all.reserve(s.total_tris * 9);
        std::vector<int8_t> sides;
        sides.reserve(s.total_tris);
        std::unordered_map<uint64_t, uint32_t> first;
        for (auto& [content, m] : s.meshes) {
            first[content] = uint32_t(all.size() / 9);
            all.insert(all.end(), m.xyz.begin(), m.xyz.end());
            sides.insert(sides.end(), core::TrianglesOf(m), int8_t(!m.facing ? 0 : core::Turned(m) ? -1 : 1));
        }
        std::vector<std::pair<uint64_t, Mesh>> work;
        for (uint64_t content : s.pending) {
            auto it = s.meshes.find(content);
            if (it == s.meshes.end()) continue;
            Mesh copy;
            copy.xyz = it->second.xyz;
            std::memcpy(copy.eye, it->second.eye, sizeof copy.eye);  // the side it is baked on goes by these
            copy.facing = it->second.facing;
            copy.object = it->second.object;
            work.emplace_back(content, std::move(copy));
        }
        s.pending.clear();
        s.pending_tris = 0;
        const uint32_t with = uint32_t(all.size() / 9);
        lock.unlock();
        std::vector<std::pair<Mesh*, uint32_t>> batch;
        for (auto& [content, m] : work) batch.emplace_back(&m, first[content]);
        @autoreleasepool {
            const auto t0 = Clock::now();
            core::Settings how;
            how.texel = kTexel, how.cap = kCap, how.rays = kRays;
            core::Stats stats;
            if (baker.Scene(all, sides) && baker.Bake(batch, how, stats))
                LOGR("baked ao: %zu meshes, %zu of them props (%.0f%% of triangles baked on the side against their winding), %zu points (%.1f%% buried) against %u triangles in %.0f ms",
                     stats.meshes, stats.props, stats.triangles ? 100.0 * double(stats.against_winding) / double(stats.triangles) : 0.0, stats.points,
                     stats.points ? 100.0 * double(stats.buried) / double(stats.points) : 0.0, with,
                     std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            else
                for (auto& [content, m] : work) m.values.clear(), m.lit.clear();
        }
        lock.lock();
        if (s.scene != scene) continue;
        std::vector<std::pair<uint64_t, const Mesh*>> done;
        for (auto& [content, m] : work) {
            auto it = s.meshes.find(content);
            if (it == s.meshes.end() || m.values.empty()) continue;
            Mesh& to = it->second;
            to.grid = std::move(m.grid);
            to.values = std::move(m.values);
            to.lit = std::move(m.lit);
            to.baked_with = with;
            // baked again while drawn: the same grid, its new values in their old place
            if (to.gpu) std::memcpy(static_cast<uint8_t*>(s.val.contents) + to.val_at, to.values.data(), to.values.size());
            done.emplace_back(content, &to);
        }
        Append(scene, done);
        s.gen++;
    }
}

// on the thread that issues draws, with the store locked: the scene's whole bake, if there is one, read and put in the
// buffers now (a pause of its reading, where the scene begins, in place of a race that fills in)
bool LoadWhole(Store& s, uint32_t scene) {
    const auto path = FileOf(scene, "pre");
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return false;
    const auto t0 = Clock::now();
    Meshes loaded;
    uint64_t made = 0;
    size_t records = 0;
    bool complete = false;
    if (!core::Read(path, core::kMagicWhole, made, loaded, records, &complete) || made != core::kFormat || !complete) {
        LOGR("baked ao: %s is of another format or cut off: bake it again (tools/aobake)", path.filename().string().c_str());
        return false;
    }
    s.scene = scene;
    s.meshes = std::move(loaded);
    s.props.clear(), s.dirty.clear(), s.pending.clear();
    s.pending_tris = s.total_tris = 0;
    s.tri_at = s.val_at = 0;
    s.found = s.missed_world = s.missed_props = 0;
    s.reading_ms = 0;
    s.said = Clock::now();
    size_t left_out = 0;
    for (auto& [content, m] : s.meshes) {
        s.total_tris += core::TrianglesOf(m);
        if (!Upload(s, m)) left_out++;
        if (m.object) s.props.emplace(m.object, content);
    }
    s.whole = true;
    s.ready = scene;
    s.gen++;
    LOGR("baked ao: scene %08X baked beforehand: %zu meshes, %zu triangles, %zu values loaded in %.0f ms%s", scene, s.meshes.size(), s.total_tris,
         s.val_at, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
         left_out ? " (the buffers are full: some left out)" : "");
    return true;
}

bool Start() {
    Store& s = S();
    if (s.started) return s.tri != nil;
    s.started = true;
    s.dev = MTLCreateSystemDefaultDevice();
    if (!s.dev || !s.dev.supportsRaytracing) {
        LOGR("baked ao: no ray tracing on this GPU");
        return false;
    }
    s.tri = [s.dev newBufferWithLength:kTriCapacity * 8 options:MTLResourceStorageModeShared];
    s.val = [s.dev newBufferWithLength:kValCapacity options:MTLResourceStorageModeShared];
    if (!s.tri || !s.val) {
        LOGR("baked ao: no memory for the occlusion's buffers (%zu MB)", (kTriCapacity * 8 + kValCapacity) >> 20);
        return false;
    }
    std::thread(Worker).detach();
    return true;
}

struct Key {
    uint32_t data, iaddr, count, base, prim, start, place;
    bool operator==(const Key&) const = default;
};
struct KeyHash {
    size_t operator()(const Key& k) const { return Hash(&k, sizeof k); }
};
struct Draw {
    uint64_t content = 0;
    uint32_t gpu = 0, gen = 0;
    uint8_t state = 0;  // 0 not read, 1 waiting for its bake, 2 ready, 3 never
    bool two = false;       // baked on both sides
    bool mirrored = false;  // placed mirrored, which turns the side its winding shows
};

// A check of g_facing's answers, said now and then: flat ground faces up, so of the near flat triangles with an answer,
// the share it turns upward, and the share the old way (the side facing what c126 held) did
void CheckFacing(const std::vector<float>& xyz, int facing, const float held[3]) {
    static size_t flat = 0, up_facing = 0, up_viewer = 0, up_origin = 0, all = 0, differ = 0, said = 20000;
    if (!facing) return;
    for (size_t t = 0; t + 9 <= xyz.size(); t += 9) {
        const float* q = &xyz[t];
        const float a[3] = {q[3] - q[0], q[4] - q[1], q[5] - q[2]}, b[3] = {q[6] - q[0], q[7] - q[1], q[8] - q[2]};
        const float n[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (!(len > 1e-4f)) continue;
        const bool viewer_turned = n[0] * (held[0] - q[0]) + n[1] * (held[1] - q[1]) + n[2] * (held[2] - q[2]) < 0;
        const bool origin_turned = n[0] * q[0] + n[1] * q[1] + n[2] * q[2] > 0;
        all++, differ += origin_turned != (facing < 0);
        if (std::fabs(n[1]) < 0.95f * len) continue;
        flat++;
        up_facing += (facing < 0 ? -n[1] : n[1]) > 0;
        up_viewer += (viewer_turned ? -n[1] : n[1]) > 0;
        up_origin += (origin_turned ? -n[1] : n[1]) > 0;
    }
    if (all >= said) {
        said = all * 2;
        const double each = flat ? 100.0 / double(flat) : 0.0;
        LOGR("baked ao: facing: of %zu near flat triangles, upward: by the winding %.1f%%, toward the viewer %.1f%%, toward the world's origin "
             "(the old bakes) %.1f%%; the winding and the old bakes differ on %.0f%% of %zu triangles",
             flat, each * double(up_facing), each * double(up_viewer), each * double(up_origin), 100.0 * double(differ) / double(all), all);
    }
}

}  // namespace

id<MTLBuffer> Triangles() { return S().tri; }
id<MTLBuffer> Values() { return S().val; }

uint32_t Lookup(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if ((g_strength.load(std::memory_order_relaxed) <= 0 && !g_view.load(std::memory_order_relaxed)) || !g_eligible || prim < 5 || prim > 10 || !(s.vs_handle & 1))
        return 0;
    const bool prop = s.input_active;
    const auto& streams = prop ? s.input_streams : s.streams;
    if (!streams[0].vb || (prop ? !g_prop : !g_eligible(s))) return 0;
    Key key{kernel::R32(streams[0].vb + 4), indices ? uint32_t(indices - kernel::g_base) : 0, count, s.base_vertex, prim, indices ? 0 : start, 0};
    float world[12];
    if (prop) {
        const uint32_t what[8] = {key.data, key.iaddr, key.count, key.base, key.prim, key.start, s.vs_handle,
                                  streams[1].vb ? kernel::R32(streams[1].vb + 4) : 0};
        key.place = g_prop(s, Hash(what, sizeof what), world);
        if (!key.place) return 0;
    }
    const uint32_t scene = g_scene.load(std::memory_order_relaxed);
    if (!scene || !Start()) return 0;
    const bool provisional = (key.place & kProvisional) != 0;
    Store& st = S();
    static uint32_t current = 0;
    static std::unordered_map<Key, Draw, KeyHash> draws;
    if (scene != current) {
        current = scene;
        draws.clear();
        g_whole = false;
        {
            std::lock_guard lock(st.mu);
            st.want = scene;
            if (LoadWhole(st, scene)) g_whole = true;
        }
        st.cv.notify_one();
    }
    if (st.ready.load(std::memory_order_acquire) != scene) return 0;
    const bool whole = g_whole.load(std::memory_order_relaxed);
    if (whole) {
        static Clock::time_point looked;
        static size_t told = 0;
        if (Clock::now() - looked > std::chrono::seconds(10)) {
            looked = Clock::now();
            std::lock_guard lock(st.mu);
            const size_t sum = st.found + st.missed_world + st.missed_props;
            if (sum != told)
                told = sum, LOGR("baked ao: beforehand: %zu draws found theirs; missing %zu world and %zu prop meshes; %.1f ms spent reading draws in all",
                                 st.found, st.missed_world, st.missed_props, st.reading_ms);
        }
    }
    Draw& d = draws[key];
    // a ready draw's answer. For both sides, which of them its winding shows goes by the draw's camera, so asked each time
    auto answer = [&]() -> uint32_t {
        if (!d.two) return d.gpu;
        const bool clockwise = g_cross_clockwise && g_cross_clockwise(s);
        return d.gpu | kBothSides | (clockwise != d.mirrored ? kCrossClockwise : 0u);
    };
    if (d.state == 2) return answer();
    if (d.state == 3) return 0;
    const uint32_t gen = st.gen.load(std::memory_order_acquire);
    if (d.state == 1 && d.gen == gen) return 0;
    thread_local std::vector<float> xyz;
    uint64_t object = 0;
    const auto read_from = Clock::now();
    if (d.state == 0) {
        xyz.clear();
        if (!DrawTriangles(s, prim, start, count, indices, 0, xyz, prop) || xyz.size() < 9) {
            d.state = 3;
            return 0;
        }
        if (prop) {
            object = Hash(xyz.data(), xyz.size() * 4) | 1;
            for (size_t i = 0; i + 3 <= xyz.size(); i += 3) {
                const float p[3] = {xyz[i], xyz[i + 1], xyz[i + 2]};
                for (int r = 0; r < 3; r++) xyz[i + r] = world[r * 4] * p[0] + world[r * 4 + 1] * p[1] + world[r * 4 + 2] * p[2] + world[r * 4 + 3];
            }
        }
        d.content = Hash(xyz.data(), xyz.size() * 4);
    }
    if (prop)
        d.mirrored = world[0] * (world[5] * world[10] - world[6] * world[9]) - world[1] * (world[4] * world[10] - world[6] * world[8]) +
                         world[2] * (world[4] * world[9] - world[5] * world[8]) < 0;
    std::lock_guard lock(st.mu);
    if (st.scene != scene) return 0;
    d.gen = gen;
    struct Spent {  // a whole bake's cost left on this thread
        Store& s;
        Clock::time_point from;
        bool count;
        ~Spent() {
            if (count) s.reading_ms += std::chrono::duration<double, std::milli>(Clock::now() - from).count();
        }
    } spent{st, read_from, whole && d.state == 0};
    if (object) {  // a prop an earlier run placed a hair off is that one
        auto [from, to] = st.props.equal_range(object);
        for (; from != to; ++from) {
            auto known = st.meshes.find(from->second);
            if (known != st.meshes.end() && core::SameCorners(known->second.xyz, xyz)) {
                d.content = from->second;
                break;
            }
        }
    }
    auto it = st.meshes.find(d.content);
    if (it == st.meshes.end()) {
        if (d.state != 0) return 0;  // read once: its mesh went with a scene change, and comes back with the draw's next read
        if (whole && provisional) {  // not one the bake knows, and not yet seen to stay: perhaps moving
            d.state = 3;
            return 0;
        }
        Mesh m;
        m.xyz = xyz;
        float viewer[3] = {s.vsc[126][0], s.vsc[126][1], s.vsc[126][2]};  // the city programs' eye (as the car programs': src/game/car_reflections.cpp)
        const float held[3] = {viewer[0], viewer[1], viewer[2]};
        m.facing = g_facing ? g_facing(s, viewer) : 0;
        if (prop) {
            // g_facing answers in the object's own space: the viewer carried into the world, and a mirrored placing
            // turns the side
            const float v[3] = {viewer[0], viewer[1], viewer[2]};
            for (int r = 0; r < 3; r++) viewer[r] = world[r * 4] * v[0] + world[r * 4 + 1] * v[1] + world[r * 4 + 2] * v[2] + world[r * 4 + 3];
            if (d.mirrored) m.facing = -m.facing;
        }
        std::memcpy(m.eye, viewer, sizeof m.eye);
        if (!prop) CheckFacing(m.xyz, m.facing, held);
        m.object = object;
        Bounds(m);
        if (whole) {  // not baked here: kept for the next whole bake
            (prop ? st.missed_props : st.missed_world)++;
            core::Write(FileOf(scene, "missed.bin"), core::kMagicLive, Made(), {{d.content, &m}});
            d.state = 3;
            return 0;
        }
        if (prop) {
            st.props.emplace(object, d.content);
            const auto now = Clock::now();
            for (const auto& [content, other] : st.meshes) {
                if (other.object) continue;
                bool near = true;
                for (int a = 0; a < 3; a++) near = near && other.lo[a] <= m.hi[a] + kNear && other.hi[a] >= m.lo[a] - kNear;
                if (!near) continue;
                if (st.dirty.empty()) st.dirty_first = now;
                st.dirty.insert(content), st.dirty_last = now;
            }
        }
        if (st.pending.empty()) st.oldest = Clock::now();
        st.pending.push_back(d.content);
        st.pending_tris += xyz.size() / 9;
        st.total_tris += xyz.size() / 9;
        st.meshes.emplace(d.content, std::move(m));
        d.state = 1;
        return 0;
    }
    if (it->second.values.empty()) {
        d.state = 1;
        return 0;
    }
    if (!Upload(st, it->second)) {
        d.state = 3;
        return 0;
    }
    d.state = 2;
    d.gpu = it->second.gpu;
    d.two = core::TwoSided(it->second);
    if (whole) st.found++;
    return answer();
}

}  // namespace gpu::ao
