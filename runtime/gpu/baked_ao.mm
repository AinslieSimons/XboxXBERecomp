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
#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

namespace gpu::ao {
namespace {

using Clock = std::chrono::steady_clock;

// the bake: a value every kTexel metres along a triangle's longest edge, at most kCap; kRays cosine-weighted rays each,
// kRadius metres long, from kEps off the surface on the side the camera was on when the mesh was first drawn (the game's
// meshes are wound either way: roads face down, barriers out, and every visible face reports front facing). A hit on a surface facing within about 18 degrees of the
// point's own and less than kLayer from its plane is not an occluder: the city's roads are laid in overlapping layers
// (nearly half of Hong Kong's ground cells hold two within 30 cm), which otherwise darken each other a flat grey
constexpr float kRadius = 8.0f, kEps = 0.02f, kLayer = 0.25f, kLayerCos = 0.95f, kInset = 0.05f;
constexpr uint32_t kRays = 128;
// XBE_AO_TEXEL (metres) and XBE_AO_CAP (testing, to compare): the grid's spacing, and the most steps along a triangle's
// longest edge. A city's walls are mostly triangles tens of metres long, so the cap sets their spacing
float EnvOr(const char* name, float otherwise, float least, float most) {
    const char* e = std::getenv(name);
    return e && *e ? std::clamp(float(std::atof(e)), least, most) : otherwise;
}
const float kTexel = EnvOr("XBE_AO_TEXEL", 0.25f, 0.05f, 4.0f);
const uint32_t kCap = uint32_t(EnvOr("XBE_AO_CAP", 16, 1, 255));  // a byte a triangle holds its steps
constexpr uint32_t kFormat = 9;                                      // the file's layout and the bake's method
constexpr size_t kTriCapacity = size_t(4) << 20, kValCapacity = size_t(128) << 20;
constexpr uint64_t kRaysPerBuffer = uint64_t(4) << 20;               // one command buffer's rays: about a millisecond
constexpr size_t kBatchTriangles = 20000;                            // a bake starts at this many new triangles
constexpr auto kBatchAge = std::chrono::seconds(3);                  // or when the oldest has waited this long
constexpr char kMagic[8] = {'X', 'B', 'E', 'A', 'O', 'B', 'K', '1'};

uint32_t GridOf(const float* p) {
    float longest = 0;
    for (int a = 0; a < 3; a++) {
        const float* u = p + a * 3;
        const float* v = p + ((a + 1) % 3) * 3;
        const float d[3] = {u[0] - v[0], u[1] - v[1], u[2] - v[2]};
        longest = std::max(longest, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
    }
    return std::clamp(uint32_t(std::ceil(longest / kTexel)), 1u, kCap);
}
size_t ValuesOf(uint32_t n) { return size_t(n + 1) * (n + 2) / 2; }

struct Mesh {
    std::vector<float> xyz;  // 9 a triangle, as the draw lists them
    std::vector<uint8_t> grid, values;  // each triangle's n; a value a point, empty until baked
    float eye[3] = {};        // the viewer when first drawn
    int32_t facing = 0;       // g_facing's answer: the side baked, else the side facing eye
    uint32_t baked_with = 0;  // the scene's triangles when baked
    uint32_t gpu = 0;         // first triangle in the buffers plus one, 0 not there
    uint32_t val_at = 0;      // its first value in the buffer, while gpu
    // a prop's (g_prop): its object space triangles' hash, to know it again where a later run places it a hair off
    uint64_t object = 0;      // 0 the world's own
    float lo[3] = {}, hi[3] = {};
};
void Bounds(Mesh& m) {
    for (int a = 0; a < 3; a++) m.lo[a] = 1e30f, m.hi[a] = -1e30f;
    for (size_t i = 0; i < m.xyz.size(); i++) m.lo[i % 3] = std::min(m.lo[i % 3], m.xyz[i]), m.hi[i % 3] = std::max(m.hi[i % 3], m.xyz[i]);
}
// the world's meshes within kNear of a prop first seen are baked again, once none has come by them for kQuiet, or the
// first has waited kLongest
constexpr float kNear = 2.0f;
constexpr auto kQuiet = std::chrono::seconds(5), kLongest = std::chrono::seconds(20);
// one prop placed again: every corner within so far
constexpr float kSame = 0.1f;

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
};
Store& S() {
    static Store s;
    return s;
}

std::filesystem::path FileOf(uint32_t scene) {
    char name[64];
    std::snprintf(name, sizeof name, "scene_%08X.bin", scene);
    // XBE_AO_DIR: elsewhere (a test keeping its bakes across fresh copies of a game folder)
    if (const char* dir = std::getenv("XBE_AO_DIR"); dir && *dir) return std::filesystem::path(dir) / name;
    return app::ExeDir() / "metalcache" / "ao" / name;
}

// XBE_AO_FACING (testing, to compare): "viewer", every triangle baked on the side facing the viewer, g_facing not asked;
// "origin", the side facing the world's origin, as every bake was until 2026-11-26 (the bake's copy of a mesh left its
// viewer behind). Else g_facing's side, the viewer's where it has none
enum FacingMode : uint32_t { kByWinding, kByViewer, kByOrigin };
FacingMode Facing() {
    static const FacingMode mode = [] {
        const char* e = std::getenv("XBE_AO_FACING");
        return e && !std::strcmp(e, "viewer") ? kByViewer : e && !std::strcmp(e, "origin") ? kByOrigin : kByWinding;
    }();
    return mode;
}

uint64_t Params() {
    const struct {
        float texel, radius, eps, layer, layer_cos;
        uint32_t cap, rays, format;
    } p{kTexel, kRadius, kEps, kLayer, kLayerCos, kCap, kRays, kFormat + 100u * Facing()};
    return Hash(&p, sizeof p);
}

// the scene's file: a header, then a record a baked mesh (the last of one content counts)
std::unordered_map<uint64_t, Mesh> Load(uint32_t scene, size_t& records) {
    std::unordered_map<uint64_t, Mesh> out;
    records = 0;
    FILE* f = std::fopen(FileOf(scene).string().c_str(), "rb");
    if (!f) return out;
    char magic[8];
    uint64_t params = 0;
    if (std::fread(magic, 8, 1, f) != 1 || std::memcmp(magic, kMagic, 8) || std::fread(&params, 8, 1, f) != 1 || params != Params()) {
        std::fclose(f);
        std::error_code ec;
        std::filesystem::remove(FileOf(scene), ec);  // another bake's
        return out;
    }
    for (;;) {
        uint64_t content;
        uint32_t head[3];  // triangles, baked with, values
        if (std::fread(&content, 8, 1, f) != 1 || std::fread(head, 12, 1, f) != 1) break;
        Mesh m;
        m.xyz.resize(size_t(head[0]) * 9);
        m.grid.resize(head[0]);
        m.values.resize(head[2]);
        if (std::fread(m.xyz.data(), 4, m.xyz.size(), f) != m.xyz.size() || std::fread(m.grid.data(), 1, m.grid.size(), f) != m.grid.size() ||
            std::fread(m.values.data(), 1, m.values.size(), f) != m.values.size())
            break;  // cut off
        if (std::fread(m.eye, 4, 3, f) != 3 || std::fread(&m.facing, 4, 1, f) != 1 || std::fread(&m.object, 8, 1, f) != 1) break;
        Bounds(m);
        m.baked_with = head[1];
        out[content] = std::move(m);
        records++;
    }
    std::fclose(f);
    return out;
}

void Append(uint32_t scene, const std::vector<std::pair<uint64_t, const Mesh*>>& meshes, bool whole = false) {
    namespace fs = std::filesystem;
    const fs::path path = FileOf(scene), tmp = fs::path(path).concat(".new");
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    const bool fresh = whole || !fs::exists(path, ec);
    FILE* f = std::fopen((whole ? tmp : path).string().c_str(), whole ? "wb" : "ab");
    if (!f) return;
    if (fresh) {
        const uint64_t params = Params();
        std::fwrite(kMagic, 8, 1, f);
        std::fwrite(&params, 8, 1, f);
    }
    for (auto& [content, m] : meshes) {
        const uint32_t head[3] = {uint32_t(m->grid.size()), m->baked_with, uint32_t(m->values.size())};
        std::fwrite(&content, 8, 1, f);
        std::fwrite(head, 12, 1, f);
        std::fwrite(m->xyz.data(), 4, m->xyz.size(), f);
        std::fwrite(m->grid.data(), 1, m->grid.size(), f);
        std::fwrite(m->values.data(), 1, m->values.size(), f);
        std::fwrite(m->eye, 4, 3, f);
        std::fwrite(&m->facing, 4, 1, f);
        std::fwrite(&m->object, 8, 1, f);
    }
    std::fclose(f);
    if (whole) fs::rename(tmp, path, ec);
}

// whether a triangle's outside is against cross(b - a, c - a)
bool Turned(const Mesh& m, const float* q) {
    if (m.facing && Facing() == kByWinding) return m.facing < 0;
    const float e1[3] = {q[3] - q[0], q[4] - q[1], q[5] - q[2]}, e2[3] = {q[6] - q[0], q[7] - q[1], q[8] - q[2]};
    const float nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
    const float to[3] = {m.eye[0] - (q[0] + q[3] + q[6]) / 3, m.eye[1] - (q[1] + q[4] + q[7]) / 3, m.eye[2] - (q[2] + q[5] + q[8]) / 3};
    return nx * to[0] + ny * to[1] + nz * to[2] < 0;
}

// into the buffers the pixel shaders read, with the store locked; false when they are full
bool Upload(Store& s, Mesh& m) {
    if (m.gpu) return true;
    const size_t n = m.grid.size();
    if (!n || m.values.empty() || s.tri_at + n > kTriCapacity || s.val_at + m.values.size() > kValCapacity) return false;
    uint32_t* t = static_cast<uint32_t*>(s.tri.contents) + s.tri_at * 2;
    uint32_t off = uint32_t(s.val_at);
    for (size_t i = 0; i < n; i++) {
        t[i * 2] = off;
        t[i * 2 + 1] = m.grid[i];
        off += uint32_t(ValuesOf(m.grid[i]));
    }
    std::memcpy(static_cast<uint8_t*>(s.val.contents) + s.val_at, m.values.data(), m.values.size());
    m.gpu = uint32_t(s.tri_at) + 1;
    m.val_at = uint32_t(s.val_at);
    s.tri_at += n;
    s.val_at += m.values.size();
    return true;
}

const char* kBakeSource = R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Point { uint tri; float a, b; };
struct Params { uint rays; float radius, eps, layer, layer_cos, inset; };
// weights moved to at least d metres from each edge (a small triangle's: at most 0.3 of the way across). A point on the
// edge of an inside corner lies in the neighbouring surface's plane, and its rays pass that surface by: it came out open,
// and the grid spread that light along the corner
float3 inset_weights(float3 A, float3 B, float3 C, float3 w, float d) {
    const float area2 = length(cross(B - A, C - A));
    const float3 m = min(d * float3(length(C - B), length(A - C), length(B - A)) / max(area2, 1e-9), 0.3);
    const float3 over = max(w - m, 0.0);
    return m + over * ((1.0 - (m.x + m.y + m.z)) / max(over.x + over.y + over.z, 1e-9));
}
float radical(uint b) { return float(reverse_bits(b)) * 2.3283064365386963e-10; }
kernel void bake(uint id [[thread_position_in_grid]], const device Point* pts [[buffer(0)]], const device packed_float3* v [[buffer(1)]],
                 device float* out [[buffer(2)]], constant Params& p [[buffer(3)]], primitive_acceleration_structure as [[buffer(4)]],
                 const device char* sides [[buffer(5)]]) {
    Point x = pts[id];
    const bool back = (x.tri >> 31) != 0;  // the camera on the other side of the triangle's winding
    x.tri &= 0x7FFFFFFFu;
    float3 A = v[x.tri * 3], B = v[x.tri * 3 + 1], C = v[x.tri * 3 + 2];
    float3 n = cross(B - A, C - A);
    float l = length(n);
    if (l < 1e-9) { out[id] = 1; return; }
    n /= l;
    const float3 at_w = inset_weights(A, B, C, float3(1.0 - x.a - x.b, x.a, x.b), p.inset);
    float3 o = A * at_w.x + B * at_w.y + C * at_w.z;
    float3 u = normalize(abs(n.x) > 0.5 ? float3(n.y, -n.x, 0) : float3(0, n.z, -n.y)), w = cross(n, u);
    intersection_params ip;
    ip.set_triangle_cull_mode(triangle_cull_mode::none);
    intersection_query<triangle_data> q;
    ray r;
    r.min_distance = p.eps;
    r.max_distance = p.radius;
    float j1 = fract(float(id) * 0.7548776662), j2 = fract(float(id) * 0.5698402910);
    {
        float3 m = back ? -n : n;
        // the nearest hit of each ray, and how many of those are met from behind
        float occluded = 0, behind = 0;
        for (uint i = 0; i < p.rays; i++) {
            float r1 = fract((float(i) + 0.5) / float(p.rays) + j1), r2 = fract(radical(i) + j2);
            float s = sqrt(r1), ph = 6.2831853 * r2;
            r.origin = o + m * p.eps;
            r.direction = normalize(u * (s * cos(ph)) + w * (s * sin(ph)) + m * sqrt(max(0.0, 1 - r1)));
            q.reset(r, as, ip);
            while (q.next()) {
                if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
                const uint t = q.get_candidate_primitive_id();
                float3 h = cross(v[t * 3 + 1] - v[t * 3], v[t * 3 + 2] - v[t * 3]);
                const float hl = length(h);
                const float3 at = r.origin + r.direction * q.get_candidate_triangle_distance();
                if (hl > 1e-9 && abs(dot(h / hl, n)) > p.layer_cos && abs(dot(at - o, n)) < p.layer) continue;  // a layer of this surface
                q.commit_triangle_intersection();
            }
            if (q.get_committed_intersection_type() == intersection_type::none) continue;
            occluded += 1;
            const uint t = q.get_committed_primitive_id();
            const float3 h = cross(v[t * 3 + 1] - v[t * 3], v[t * 3 + 2] - v[t * 3]);
            if (dot(r.direction, h) * float(sides[t]) > 0) behind += 1;
        }
        const float open = 1 - occluded / float(p.rays);
        // a quarter of the rays or more met a surface from behind: the point is in or half in something solid (a post through a rail), where no
        // pixel shows it. Marked (below 0) to take its value from the points beside it
        if (behind > 0.25 * float(p.rays)) {
            out[id] = -1 - open;
            return;
        }
        out[id] = open;
    }
}
)";

// the buried points of each triangle's grid (below 0, kernel bake) take the mean of the points beside them that are not,
// spreading inward; a triangle buried whole keeps what its rays saw. Returns how many were buried
size_t FillBuried(float* v, const std::vector<std::pair<Mesh*, uint32_t>>& batch) {
    size_t buried = 0, at = 0;
    std::vector<std::pair<size_t, float>> filled;
    for (auto& [m, first] : batch)
        for (uint8_t grid : m->grid) {
            const int k = grid;
            float* t = v + at;
            at += ValuesOf(uint32_t(k));
            auto index = [k](int r, int c) { return size_t(r * (k + 1) - r * (r - 1) / 2 + c); };
            for (size_t i = 0; i < ValuesOf(uint32_t(k)); i++) buried += t[i] < 0;
            for (;;) {
                filled.clear();
                for (int r = 0; r <= k; r++)
                    for (int c = 0; c <= k - r; c++) {
                        if (!(t[index(r, c)] < 0)) continue;
                        const int beside[6][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, -1}, {-1, 1}};
                        float sum = 0;
                        int n = 0;
                        for (const auto& d : beside) {
                            const int y = r + d[0], x = c + d[1];
                            if (y >= 0 && x >= 0 && y + x <= k && t[index(y, x)] >= 0) sum += t[index(y, x)], n++;
                        }
                        if (n) filled.emplace_back(index(r, c), sum / float(n));
                    }
                if (filled.empty()) break;
                for (const auto& [i, value] : filled) t[i] = value;
            }
            for (size_t i = 0; i < ValuesOf(uint32_t(k)); i++)
                if (t[i] < 0) t[i] = -1 - t[i];
        }
    return buried;
}

struct Baker {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso;
    bool Init(id<MTLDevice> dev) {
        queue = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kBakeSource) options:nil error:&err];
        if (!lib) {
            LOGR("baked ao: the bake's shader did not build: %s", err.localizedDescription.UTF8String);
            return false;
        }
        pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bake"] error:&err];
        return pso != nil;
    }

    // every triangle of the batch, against every triangle of the scene (scene: 9 floats a triangle; first: each
    // batch mesh's first triangle in it)
    // sides: a triangle each of the scene's, +1 outward along cross(b - a, c - a), -1 against it, 0 not known
    void Run(id<MTLDevice> dev, const std::vector<float>& scene, const std::vector<int8_t>& sides,
             const std::vector<std::pair<Mesh*, uint32_t>>& batch) {
        const auto t0 = Clock::now();
        const uint32_t tris = uint32_t(scene.size() / 9);
        id<MTLBuffer> vb = [dev newBufferWithBytes:scene.data() length:scene.size() * 4 options:MTLResourceStorageModeShared];
        MTLAccelerationStructureTriangleGeometryDescriptor* g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        g.vertexBuffer = vb;
        g.vertexStride = 12;
        g.triangleCount = tris;
        g.opaque = NO;  // every hit to the bake's query, which leaves out layers
        MTLPrimitiveAccelerationStructureDescriptor* d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        d.geometryDescriptors = @[ g ];
        const MTLAccelerationStructureSizes sz = [dev accelerationStructureSizesWithDescriptor:d];
        id<MTLAccelerationStructure> as = [dev newAccelerationStructureWithSize:sz.accelerationStructureSize];
        id<MTLBuffer> scratch = [dev newBufferWithLength:std::max<NSUInteger>(sz.buildScratchBufferSize, 256) options:MTLResourceStorageModePrivate];
        if (!as || !scratch) return;
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
            [e buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        // the points: each triangle's grid, pulled a hair inside so a point on an edge is on the triangle
        struct Point {
            uint32_t tri;
            float a, b;
        };
        std::vector<Point> pts;
        size_t back = 0, all = 0;
        for (auto& [m, first] : batch) {
            const size_t n = m->xyz.size() / 9;
            m->grid.resize(n);
            for (size_t i = 0; i < n; i++) {
                const float* q = &m->xyz[i * 9];
                const uint32_t side = Turned(*m, q) ? 0x80000000u : 0u;
                back += side != 0, all++;
                const uint32_t k = GridOf(q);
                m->grid[i] = uint8_t(k);
                for (uint32_t r = 0; r <= k; r++)
                    for (uint32_t c = 0; c <= k - r; c++) {
                        constexpr float kIn = 0.999f, kMid = 1.0f / 3;
                        pts.push_back({(first + uint32_t(i)) | side, kMid + (float(r) / k - kMid) * kIn, kMid + (float(c) / k - kMid) * kIn});
                    }
            }
        }
        if (pts.empty()) return;
        id<MTLBuffer> pb = [dev newBufferWithBytes:pts.data() length:pts.size() * sizeof(Point) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:pts.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [dev newBufferWithBytes:sides.data() length:sides.size() options:MTLResourceStorageModeShared];
        const struct {
            uint32_t rays;
            float radius, eps, layer, layer_cos, inset;
        } params{kRays, kRadius, kEps, kLayer, kLayerCos, kInset};
        const size_t per = size_t(std::max<uint64_t>(1, kRaysPerBuffer / kRays));
        for (size_t at = 0; at < pts.size(); at += per) {
            const size_t n = std::min(per, pts.size() - at);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:pb offset:at * sizeof(Point) atIndex:0];
            [e setBuffer:vb offset:0 atIndex:1];
            [e setBuffer:ob offset:at * 4 atIndex:2];
            [e setBytes:&params length:sizeof params atIndex:3];
            [e setAccelerationStructure:as atBufferIndex:4];
            [e setBuffer:sb offset:0 atIndex:5];
            [e useResource:vb usage:MTLResourceUsageRead];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(pso.threadExecutionWidth, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::this_thread::sleep_for(std::chrono::milliseconds(1));  // the frames' GPU time first
        }
        float* v = static_cast<float*>(ob.contents);
        const size_t buried = FillBuried(v, batch);
        size_t at = 0;
        for (auto& [m, first] : batch) {
            size_t count = 0;
            for (uint8_t k : m->grid) count += ValuesOf(k);
            m->values.resize(count);
            for (size_t i = 0; i < count; i++) m->values[i] = uint8_t(std::lround(std::clamp(v[at + i], 0.0f, 1.0f) * 255.0f));
            at += count;
        }
        size_t of_props = 0;
        for (auto& [m, first] : batch) of_props += m->object != 0;
        LOGR("baked ao: %zu meshes, %zu of them props (%.0f%% of triangles baked on the side against their winding), %zu points (%.1f%% buried) against %u triangles in %.0f ms",
             batch.size(), of_props, all ? 100.0 * double(back) / double(all) : 0.0, pts.size(), 100.0 * double(buried) / double(pts.size()), tris,
             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
};

void Worker() {
    Store& s = S();
    Baker baker;
    if (!baker.Init(s.dev)) return;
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
                s.total_tris += m.grid.size();
                if (m.object) s.props.emplace(m.object, content);
            }
            // baked against a fifth fewer triangles than the scene has now: again, keeping the old values meanwhile
            for (auto& [content, m] : s.meshes)
                if (uint64_t(m.baked_with) * 5 < uint64_t(s.total_tris) * 4) s.pending.push_back(content), s.pending_tris += m.grid.size(), stale++;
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
            for (size_t i = 0; i + 9 <= m.xyz.size(); i += 9) sides.push_back(!m.facing ? 0 : Turned(m, &m.xyz[i]) ? -1 : 1);
        }
        std::vector<std::pair<uint64_t, Mesh>> work;
        for (uint64_t content : s.pending) {
            auto it = s.meshes.find(content);
            if (it == s.meshes.end()) continue;
            Mesh copy;
            copy.xyz = it->second.xyz;
            if (Facing() != kByOrigin) std::memcpy(copy.eye, it->second.eye, sizeof copy.eye);  // the side it is baked on goes by these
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
            baker.Run(s.dev, all, sides, batch);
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
            to.baked_with = with;
            // baked again while drawn: the same grid, its new values in their old place
            if (to.gpu) std::memcpy(static_cast<uint8_t*>(s.val.contents) + to.val_at, to.values.data(), to.values.size());
            done.emplace_back(content, &to);
        }
        Append(scene, done);
        s.gen++;
    }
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
    if (!s.tri || !s.val) return false;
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
    Store& st = S();
    static uint32_t current = 0;
    static std::unordered_map<Key, Draw, KeyHash> draws;
    if (scene != current) {
        current = scene;
        draws.clear();
        {
            std::lock_guard lock(st.mu);
            st.want = scene;
        }
        st.cv.notify_one();
    }
    if (st.ready.load(std::memory_order_acquire) != scene) return 0;
    Draw& d = draws[key];
    if (d.state == 2) return d.gpu;
    if (d.state == 3) return 0;
    const uint32_t gen = st.gen.load(std::memory_order_acquire);
    if (d.state == 1 && d.gen == gen) return 0;
    thread_local std::vector<float> xyz;
    uint64_t object = 0;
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
    std::lock_guard lock(st.mu);
    if (st.scene != scene) return 0;
    d.gen = gen;
    if (object) {  // a prop an earlier run placed a hair off is that one
        auto [from, to] = st.props.equal_range(object);
        for (; from != to; ++from) {
            auto known = st.meshes.find(from->second);
            if (known == st.meshes.end() || known->second.xyz.size() != xyz.size()) continue;
            size_t i = 0;
            while (i < xyz.size() && std::fabs(known->second.xyz[i] - xyz[i]) < kSame) i++;
            if (i == xyz.size()) {
                d.content = from->second;
                break;
            }
        }
    }
    auto it = st.meshes.find(d.content);
    if (it == st.meshes.end()) {
        if (d.state != 0) return 0;  // read once: its mesh went with a scene change, and comes back with the draw's next read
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
            const float det = world[0] * (world[5] * world[10] - world[6] * world[9]) - world[1] * (world[4] * world[10] - world[6] * world[8]) +
                              world[2] * (world[4] * world[9] - world[5] * world[8]);
            if (det < 0) m.facing = -m.facing;
        }
        std::memcpy(m.eye, Facing() == kByViewer && !prop ? held : viewer, sizeof m.eye);
        if (!prop) CheckFacing(m.xyz, m.facing, held);
        m.object = object;
        Bounds(m);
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
    return d.gpu;
}

}  // namespace gpu::ao
