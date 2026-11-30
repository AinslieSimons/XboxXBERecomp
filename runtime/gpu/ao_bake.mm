// The baked occlusion's core: gpu/ao_bake.h says what it is.
#include "gpu/ao_bake.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

namespace gpu::ao::core {
namespace {

constexpr uint64_t kRaysPerBuffer = uint64_t(4) << 20;  // one command buffer's rays: about a millisecond
// the step counts a grid may take: each has several that divide it, whose points are among its own
constexpr uint32_t kSteps[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};

const char* kBakeSource = R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Point { uint tri; float a, b; };
struct Params { uint rays; float radius, eps, layer, layer_cos, inset; uint lamps; float fitting, gap, gain, buried_within, size; uint lamp_rays; float shadow_base; };
struct Lamp { packed_float3 p; float reach, fade, own; };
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
                 const device char* sides [[buffer(5)]], const device Lamp* lamps [[buffer(6)]]) {
    Point x = pts[id];
    const bool back = (x.tri >> 31) != 0;  // the camera on the other side of the triangle's winding
    x.tri &= 0x7FFFFFFFu;
    float3 A = v[x.tri * 3], B = v[x.tri * 3 + 1], C = v[x.tri * 3 + 2];
    float3 n = cross(B - A, C - A);
    float l = length(n);
    if (l < 1e-9) { out[id * 3] = 1; out[id * 3 + 1] = 0; out[id * 3 + 2] = 0; return; }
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
            // only from close by: inside a solid its walls are at hand. A roofed street's ceiling is often one surface facing up
            // (the deck above), met from behind by half a road point's rays without the point being in anything
            if (dot(r.direction, h) * float(sides[t]) > 0 && q.get_committed_distance() < p.buried_within) behind += 1;
        }
        const float open = 1 - occluded / float(p.rays);
        // the lamps' light here: the most any one gives (they hang a few metres apart, and added up they were full nearly
        // everywhere, with no pools left). Falling with the square of what is left of its reach, softened by how it faces
        // the point; to a lamp that could raise it, kLampRays rays, each to its own point of a ball the lamp's size, so that
        // what stands in the way casts a soft edge (as one point, a lamp threw razor edged shapes across walls from its
        // own bracket, which the samples then drew as steps). The same points of the ball for every sample: no grain
        float light = 0;
        // and their shadows: of the lamps by their own reaches, what they would give here and how much of it is blocked
        float due = 0, lost = 0;
        for (uint i = 0; i < p.lamps; i++) {
            const float3 to = float3(lamps[i].p) - (o + m * p.eps);
            const float d = length(to);
            if (d >= lamps[i].reach) continue;
            if (d < p.fitting) { light = 1; lost = 0; break; }
            const float3 dir = to / d;
            const float facing = dot(m, dir);
            if (facing <= 0) continue;
            const float left = saturate(1 - d / lamps[i].reach), gives = min(left * left * sqrt(facing) * p.gain, 1.0);
            const float near = saturate(1 - d / lamps[i].own), part = min(near * near * sqrt(facing) * p.gain, 1.0);
            if (gives <= light && part < 0.02) continue;
            float seen = 0;
            for (uint s2 = 0; s2 < p.lamp_rays; s2++) {
                // points spread evenly through the ball (a Fibonacci spiral, their distance from its middle as its volume)
                const float up = 1 - 2 * (float(s2) + 0.5) / float(p.lamp_rays), round = 2.3999632 * float(s2);
                const float3 spot = float3(sqrt(max(0.0, 1 - up * up)) * cos(round), up, sqrt(max(0.0, 1 - up * up)) * sin(round)) *
                                    (p.size * pow(fract(float(s2) * 0.6180339887 + 0.5), 1.0 / 3.0));
                const float3 at_spot = to + spot;
                const float far = length(at_spot);
                r.origin = o + m * p.eps;
                r.direction = at_spot / max(far, 1e-6);
                r.max_distance = max(far - p.gap, p.eps * 2);
                q.reset(r, as, ip);
                while (q.next()) {
                    if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
                    const uint t = q.get_candidate_primitive_id();
                    float3 h = cross(v[t * 3 + 1] - v[t * 3], v[t * 3 + 2] - v[t * 3]);
                    const float hl = length(h);
                    const float3 at = r.origin + r.direction * q.get_candidate_triangle_distance();
                    if (hl > 1e-9 && abs(dot(h / hl, n)) > p.layer_cos && abs(dot(at - o, n)) < p.layer) continue;
                    q.commit_triangle_intersection();
                }
                if (q.get_committed_intersection_type() == intersection_type::none) seen += 1;
            }
            light = max(light, gives * seen / float(p.lamp_rays));
            if (part >= 0.02) due += part, lost += part * (1 - seen / float(p.lamp_rays));
        }
        out[id * 3 + 1] = light;
        out[id * 3 + 2] = lost / (p.shadow_base + due);
        // a quarter of the rays or more met a surface from behind, close by: the point is in or half in something solid (a post through a rail), where no
        // pixel shows it. Marked (below 0) to take its value from the points beside it
        if (behind > 0.25 * float(p.rays)) {
            out[id * 3] = -1 - open;
            return;
        }
        out[id * 3] = open;
    }
}
)";

struct Point {
    uint32_t tri;
    float a, b;
};

uint32_t GridOf(const float* p, const Settings& how) {
    float longest = 0;
    for (int a = 0; a < 3; a++) {
        const float* u = p + a * 3;
        const float* v = p + ((a + 1) % 3) * 3;
        const float d[3] = {u[0] - v[0], u[1] - v[1], u[2] - v[2]};
        longest = std::max(longest, std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
    }
    const uint32_t wanted = std::clamp(uint32_t(std::ceil(longest / how.texel)), 1u, std::min(how.cap, 255u));
    if (how.keep_rms <= 0) return wanted;
    for (uint32_t n : kSteps)
        if (n >= wanted) return std::min(n, std::max(how.cap, 1u));
    return 128;
}

size_t Index(int k, int r, int c) { return size_t(r * (k + 1) - r * (r - 1) / 2 + c); }

// the buried points of one triangle's grid (below 0, the kernel) take the mean of the points beside them that are not,
// spreading inward; a triangle buried whole keeps what its rays saw. Returns how many were buried
size_t FillBuried(float* t, int k, std::vector<std::pair<size_t, float>>& filled) {
    size_t buried = 0;
    for (size_t i = 0; i < ValuesOf(uint32_t(k)); i++) buried += t[i] < 0;
    if (!buried) return 0;
    for (;;) {
        filled.clear();
        for (int r = 0; r <= k; r++)
            for (int c = 0; c <= k - r; c++) {
                if (!(t[Index(k, r, c)] < 0)) continue;
                const int beside[6][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, -1}, {-1, 1}};
                float sum = 0;
                int n = 0;
                for (const auto& d : beside) {
                    const int y = r + d[0], x = c + d[1];
                    if (y >= 0 && x >= 0 && y + x <= k && t[Index(k, y, x)] >= 0) sum += t[Index(k, y, x)], n++;
                }
                if (n) filled.emplace_back(Index(k, r, c), sum / float(n));
            }
        if (filled.empty()) break;
        for (const auto& [i, value] : filled) t[i] = value;
    }
    for (size_t i = 0; i < ValuesOf(uint32_t(k)); i++)
        if (t[i] < 0) t[i] = -1 - t[i];
    return buried;
}

// whether every step'th point of the fine grid, read as the pixel shader reads a grid (gpu/shaders.cpp bakedao_at), comes
// within the limits of all of its points
bool Fits(const float* fine, int k, int step, const Settings& how) {
    const int n = k / step;
    auto at = [&](int r, int c) { return fine[Index(k, r * step, std::min(c, n - r) * step)]; };
    double sum = 0;
    for (int fr = 0; fr <= k; fr++)
        for (int fc = 0; fc <= k - fr; fc++) {
            const float fu = float(fr) / float(step), fv = float(fc) / float(step);
            const int r = std::min(int(fu), n - 1), c = std::min(int(fv), n - 1);
            const float a = fu - float(r), b = fv - float(c);
            float v;
            if (r + c >= n) v = at(r, c);
            else if (a + b <= 1) v = at(r, c) * (1 - a - b) + at(r + 1, c) * a + at(r, c + 1) * b;
            else v = at(r + 1, c + 1) * (a + b - 1) + at(r + 1, c) * (1 - b) + at(r, c + 1) * (1 - a);
            const float off = std::fabs(v - fine[Index(k, fr, fc)]) * 255.0f;
            if (off > how.keep_max) return false;
            sum += double(off) * off;
        }
    return sum <= double(how.keep_rms) * how.keep_rms * double(ValuesOf(uint32_t(k)));
}

}  // namespace

void Bounds(Mesh& m) {
    for (int a = 0; a < 3; a++) m.lo[a] = 1e30f, m.hi[a] = -1e30f;
    for (size_t i = 0; i < m.xyz.size(); i++) m.lo[i % 3] = std::min(m.lo[i % 3], m.xyz[i]), m.hi[i % 3] = std::max(m.hi[i % 3], m.xyz[i]);
}

bool Turned(const Mesh& m) { return m.facing < 0; }

bool SameCorners(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (!(std::fabs(a[i] - b[i]) < kSame)) return false;
    return true;
}

bool Read(const std::filesystem::path& path, const char magic[8], uint64_t& made, Meshes& out, size_t& records, bool* whole) {
    records = 0;
    if (whole) *whole = false;
    FILE* f = std::fopen(path.string().c_str(), "rb");
    if (!f) return false;
    char have[8];
    if (std::fread(have, 8, 1, f) != 1 || std::memcmp(have, magic, 8) || std::fread(&made, 8, 1, f) != 1) {
        std::fclose(f);
        return false;
    }
    for (;;) {
        uint64_t content;
        uint32_t head[3];  // triangles, baked with, values
        const size_t got = std::fread(&content, 1, 8, f);
        if (!got && std::feof(f) && whole) *whole = true;
        if (got != 8 || std::fread(head, 12, 1, f) != 1) break;
        const uint32_t tris = head[0] & ~(kTwoSides | kHasLamps), grids = head[0] & kTwoSides ? 2 * tris : tris;
        if (tris > (1u << 22) || head[2] > (1u << 28)) break;
        Mesh m;
        m.xyz.resize(size_t(tris) * 9);
        m.grid.resize(grids);
        m.values.resize(head[2]);
        if (head[0] & kHasLamps) m.lit.resize(grids);
        if (std::fread(m.xyz.data(), 4, m.xyz.size(), f) != m.xyz.size() || std::fread(m.grid.data(), 1, m.grid.size(), f) != m.grid.size() ||
            (!m.lit.empty() && std::fread(m.lit.data(), 1, m.lit.size(), f) != m.lit.size()) ||
            std::fread(m.values.data(), 1, m.values.size(), f) != m.values.size())
            break;  // cut off
        if (std::fread(m.eye, 4, 3, f) != 3 || std::fread(&m.facing, 4, 1, f) != 1 || std::fread(&m.object, 8, 1, f) != 1) break;
        Bounds(m);
        m.baked_with = head[1];
        out[content] = std::move(m);
        records++;
    }
    std::fclose(f);
    return true;
}

void Write(const std::filesystem::path& path, const char magic[8], uint64_t made,
           const std::vector<std::pair<uint64_t, const Mesh*>>& meshes, bool fresh) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::path(path).concat(".new");
    std::error_code ec;
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path(), ec);
    const bool header = fresh || !fs::exists(path, ec);
    FILE* f = std::fopen((fresh ? tmp : path).string().c_str(), fresh ? "wb" : "ab");
    if (!f) return;
    if (header) {
        std::fwrite(magic, 8, 1, f);
        std::fwrite(&made, 8, 1, f);
    }
    std::vector<uint8_t> none;
    for (auto& [content, m] : meshes) {
        const uint32_t tris = uint32_t(m->xyz.size() / 9);
        const bool two = TwoSided(*m);
        const bool lamps = !m->lit.empty() && m->lit.size() == m->grid.size();
        const uint32_t head[3] = {tris | (two ? kTwoSides : 0u) | (lamps ? kHasLamps : 0u), m->baked_with, uint32_t(m->values.size())};
        std::fwrite(&content, 8, 1, f);
        std::fwrite(head, 12, 1, f);
        std::fwrite(m->xyz.data(), 4, m->xyz.size(), f);
        if (two || m->grid.size() == tris) std::fwrite(m->grid.data(), 1, m->grid.size(), f);
        else {  // not baked
            none.assign(tris, 0);
            std::fwrite(none.data(), 1, tris, f);
        }
        if (lamps) std::fwrite(m->lit.data(), 1, m->lit.size(), f);
        std::fwrite(m->values.data(), 1, m->values.size(), f);
        std::fwrite(m->eye, 4, 3, f);
        std::fwrite(&m->facing, 4, 1, f);
        std::fwrite(&m->object, 8, 1, f);
    }
    const bool good = !std::ferror(f);
    std::fclose(f);
    if (fresh && good) fs::rename(tmp, path, ec);
}

bool Baker::Init(id<MTLDevice> dev, std::string& error) {
    dev_ = dev;
    queue_ = [dev newCommandQueue];
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kBakeSource) options:nil error:&err];
    if (lib) pso_ = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bake"] error:&err];
    if (!pso_) error = err ? err.localizedDescription.UTF8String : "no pipeline";
    return pso_ != nil;
}

void Baker::Lamps(const std::vector<Lamp>& lamps) {
    lamp_count_ = uint32_t(lamps.size());
    const Lamp none{};
    lamps_ = [dev_ newBufferWithBytes:lamps.empty() ? &none : lamps.data() length:std::max<size_t>(lamps.size(), 1) * sizeof(Lamp)
                              options:MTLResourceStorageModeShared];
}

bool Baker::Scene(const std::vector<float>& xyz, const std::vector<int8_t>& sides) {
    scene_ = nil;
    if (xyz.empty() || sides.size() != xyz.size() / 9) return false;
    verts_ = [dev_ newBufferWithBytes:xyz.data() length:xyz.size() * 4 options:MTLResourceStorageModeShared];
    sides_ = [dev_ newBufferWithBytes:sides.data() length:sides.size() options:MTLResourceStorageModeShared];
    MTLAccelerationStructureTriangleGeometryDescriptor* g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = verts_;
    g.vertexStride = 12;
    g.triangleCount = xyz.size() / 9;
    g.opaque = NO;  // every hit to the bake's query, which leaves out layers
    MTLPrimitiveAccelerationStructureDescriptor* d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ g ];
    const MTLAccelerationStructureSizes sz = [dev_ accelerationStructureSizesWithDescriptor:d];
    id<MTLAccelerationStructure> as = [dev_ newAccelerationStructureWithSize:sz.accelerationStructureSize];
    id<MTLBuffer> scratch = [dev_ newBufferWithLength:std::max<NSUInteger>(sz.buildScratchBufferSize, 256) options:MTLResourceStorageModePrivate];
    if (!as || !scratch) return false;
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> e = [cb accelerationStructureCommandEncoder];
    [e buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    scene_ = as;
    return true;
}

bool Baker::Bake(const std::vector<std::pair<Mesh*, uint32_t>>& batch, const Settings& how, Stats& stats) {
    if (!scene_) return false;
    if (!lamps_) Lamps({});
    // the points: each triangle's grid, pulled a hair inside so a point on an edge is on the triangle (the kernel then
    // keeps them kInset from the edges)
    std::vector<Point> pts;
    for (auto& [m, first] : batch) {
        const size_t n = TrianglesOf(*m), sides = m->facing ? 1 : 2;
        m->grid.resize(n * sides);
        for (size_t g = 0; g < n * sides; g++) {
            const size_t i = g % n;
            const float* q = &m->xyz[i * 9];
            // both sides: the first of the grids on the side cross() points to, the second on the other
            const uint32_t side = (sides == 2 ? g >= n : Turned(*m)) ? 0x80000000u : 0u;
            stats.against_winding += side != 0, stats.triangles++;
            const uint32_t k = GridOf(q, how);
            m->grid[g] = uint8_t(k);
            for (uint32_t r = 0; r <= k; r++)
                for (uint32_t c = 0; c <= k - r; c++) {
                    constexpr float kIn = 0.999f, kMid = 1.0f / 3;
                    pts.push_back({(first + uint32_t(i)) | side, kMid + (float(r) / k - kMid) * kIn, kMid + (float(c) / k - kMid) * kIn});
                }
        }
        stats.meshes++, stats.props += m->object != 0;
    }
    if (pts.empty()) return true;
    id<MTLBuffer> pb = [dev_ newBufferWithBytes:pts.data() length:pts.size() * sizeof(Point) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [dev_ newBufferWithLength:pts.size() * 12 options:MTLResourceStorageModeShared];
    if (!pb || !ob) return false;
    const struct {
        uint32_t rays;
        float radius, eps, layer, layer_cos, inset;
        uint32_t lamps;
        float fitting, gap, gain, buried_within, size;
        uint32_t lamp_rays;
        float shadow_base;
    } params{how.rays, kRadius, kEps, kLayer, kLayerCos, kInset, lamp_count_, kFitting, kLampGap, kLampGain, kBuriedWithin, kLampSize, kLampRays,
             kShadowBase};
    const size_t per = size_t(std::max<uint64_t>(1, kRaysPerBuffer / how.rays));
    for (size_t at = 0; at < pts.size(); at += per) {
        const size_t n = std::min(per, pts.size() - at);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso_];
            [e setBuffer:pb offset:at * sizeof(Point) atIndex:0];
            [e setBuffer:verts_ offset:0 atIndex:1];
            [e setBuffer:ob offset:at * 12 atIndex:2];
            [e setBytes:&params length:sizeof params atIndex:3];
            [e setAccelerationStructure:scene_ atBufferIndex:4];
            [e setBuffer:sides_ offset:0 atIndex:5];
            [e setBuffer:lamps_ offset:0 atIndex:6];
            [e useResource:verts_ usage:MTLResourceUsageRead];
            [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(pso_.threadExecutionWidth, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
        }
        if (how.pause_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(how.pause_us));
    }
    stats.points += pts.size();
    const float* v = static_cast<const float*>(ob.contents);
    size_t at = 0;
    std::vector<std::pair<size_t, float>> filled;
    std::vector<float> open, lamp, shade;
    Settings lamp_fit = how;  // held twice as close: the boost the game may give it magnifies a coarse grid's error
    lamp_fit.keep_rms /= 2, lamp_fit.keep_max /= 2;
    for (auto& [m, first] : batch) {
        m->values.clear();
        m->lit.assign(m->grid.size(), 0);
        bool any = false;
        for (size_t g = 0; g < m->grid.size(); g++) {
            const int k = m->grid[g];
            const size_t count = ValuesOf(uint32_t(k));
            open.resize(count), lamp.resize(count), shade.resize(count);
            bool reached = false, shadowed = false;
            for (size_t i = 0; i < count; i++) {
                open[i] = v[(at + i) * 3];
                lamp[i] = v[(at + i) * 3 + 1];
                shade[i] = v[(at + i) * 3 + 2];
                reached = reached || lamp[i] * 255.0f >= 2.0f;
                shadowed = shadowed || shade[i] * 255.0f >= 6.0f;
            }
            at += count;
            stats.buried += FillBuried(open.data(), k, filled);
            // the lamps' light stays as traced, buried points' too: each is its own ray's answer. Filled from beside them
            // as the occlusion is, a tunnel's road (much of it marked buried under a ceiling seen from behind) took one
            // point's light across a whole triangle, in hard edged wedges
            int step = 1;
            if (how.keep_rms > 0)
                for (uint32_t n : kSteps) {  // fewest first
                    if (int(n) >= k) break;
                    if (k % int(n) == 0 && Fits(open.data(), k, k / int(n), how) && (!reached || Fits(lamp.data(), k, k / int(n), lamp_fit)) &&
                        (!shadowed || Fits(shade.data(), k, k / int(n), how))) {
                        step = k / int(n);
                        break;
                    }
                }
            const int n = k / step;
            m->grid[g] = uint8_t(n);
            auto keep = [&](const std::vector<float>& t) {
                for (int r = 0; r <= n; r++)
                    for (int c = 0; c <= n - r; c++)
                        m->values.push_back(uint8_t(std::lround(std::clamp(t[Index(k, r * step, c * step)], 0.0f, 1.0f) * 255.0f)));
            };
            keep(open);
            if (reached) keep(lamp), m->lit[g] |= kLitLamps, any = true, stats.lit++;
            if (shadowed) keep(shade), m->lit[g] |= kLitShadow, any = true, stats.shadowed++;
        }
        if (!any) m->lit.clear();
        stats.values += m->values.size();
    }
    return true;
}

}  // namespace gpu::ao::core
