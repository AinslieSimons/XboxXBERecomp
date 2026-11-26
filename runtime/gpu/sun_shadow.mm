// gpu/sun_shadow.h
#include "gpu/sun_shadow.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "core/log.h"

namespace gpu::sun {
namespace {

constexpr uint32_t kSize = 2048;
constexpr float kHalf = 80.0f;    // metres from the viewer to the map's edges
constexpr float kDepth = 600.0f;  // metres toward and from the sun the map holds
constexpr float kStep = 16.0f;    // the viewer moves this far before the map follows
constexpr uint64_t kNewFrames = 30;  // new casters are drawn in at most this often
constexpr size_t kCapacity = 2u << 20;  // triangles a layer

const char* kSource = R"(
#include <metal_stdlib>
using namespace metal;
vertex float4 caster(const device packed_float3* p [[buffer(0)]], constant float4* m [[buffer(1)]], uint id [[vertex_id]]) {
    float4 at = float4(float3(p[id]), 1);
    float2 uv = float2(dot(m[0], at), dot(m[1], at));
    return float4(uv.x * 2 - 1, 1 - uv.y * 2, dot(m[2], at), 1);
}
)";

struct Store {
    std::mutex mu;
    // handed in, under mu
    uint32_t scene = 0;
    float travel[3] = {}, eye[3] = {};
    std::vector<float> pending[kLayers];
    bool reset = false;
    // the renderer's own
    id<MTLRenderPipelineState> pipeline = nil;
    id<MTLDepthStencilState> depth = nil;
    id<MTLTexture> maps = nil;
    id<MTLBuffer> triangles[kLayers] = {};
    size_t count[kLayers] = {};
    uint32_t drawn_scene = 0;
    float centre[3] = {}, drawn_travel[3] = {};
    float matrix[12] = {};
    bool ready = false, fresh = false, failed = false;
    uint64_t frame = 0, drawn_at = 0, draws = 0;
};
Store& S() {
    static Store* s = new Store;
    return *s;
}

bool Init(Store& s, id<MTLDevice> dev) {
    if (s.pipeline || s.failed) return !s.failed;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSource) options:nil error:&err];
    MTLRenderPipelineDescriptor* p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [lib newFunctionWithName:@"caster"];
    p.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    p.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    if (lib) s.pipeline = [dev newRenderPipelineStateWithDescriptor:p error:&err];
    MTLDepthStencilDescriptor* d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = MTLCompareFunctionLess;
    d.depthWriteEnabled = YES;
    s.depth = [dev newDepthStencilStateWithDescriptor:d];
    MTLTextureDescriptor* t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:kSize height:kSize mipmapped:NO];
    t.textureType = MTLTextureType2DArray;
    t.arrayLength = kLayers;
    t.storageMode = MTLStorageModePrivate;
    t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    s.maps = [dev newTextureWithDescriptor:t];
    for (auto& b : s.triangles) b = [dev newBufferWithLength:kCapacity * 36 options:MTLResourceStorageModeShared];
    s.failed = !s.pipeline || !s.maps || !s.triangles[0] || !s.triangles[1];
    if (s.failed) LOGR("sun shadows: not set up: %s", err ? err.localizedDescription.UTF8String : "no memory");
    return !s.failed;
}

}  // namespace

void SetScene(uint32_t scene) {
    Store& s = S();
    std::lock_guard lock(s.mu);
    if (scene && scene != s.scene) {  // another scene's casters go; scene 0 (shadows off for now) keeps them
        static uint32_t held = 0;
        if (scene != held) {
            for (auto& p : s.pending) p.clear();
            s.reset = true, held = scene;
        }
    }
    s.scene = scene;
}

void SetView(const float travel[3], const float eye[3]) {
    Store& s = S();
    std::lock_guard lock(s.mu);
    std::memcpy(s.travel, travel, 12);
    std::memcpy(s.eye, eye, 12);
}

void AddCasters(uint32_t scene, Layer layer, const float* xyz, size_t floats) {
    Store& s = S();
    std::lock_guard lock(s.mu);
    if (!scene || scene != s.scene || s.pending[layer].size() / 9 >= kCapacity) return;
    s.pending[layer].insert(s.pending[layer].end(), xyz, xyz + floats / 9 * 9);
}

bool Ready() { return S().ready; }
id<MTLTexture> Maps() { return S().maps; }

void Constants(float matrix[12], float toward[3], float& texel, float& per_metre) {
    Store& s = S();
    std::memcpy(matrix, s.matrix, sizeof s.matrix);
    for (int i = 0; i < 3; i++) toward[i] = -s.drawn_travel[i];
    texel = 2 * kHalf / float(kSize);
    per_metre = 1 / (2 * kDepth);
}

void Render(id<MTLDevice> dev, id<MTLCommandBuffer> cb) {
    Store& s = S();
    s.frame++;
    if (g_strength.load(std::memory_order_relaxed) <= 0) {
        s.ready = false;
        return;
    }
    float travel[3], eye[3];
    uint32_t scene;
    {
        std::lock_guard lock(s.mu);
        scene = s.scene;
        std::memcpy(travel, s.travel, 12);
        std::memcpy(eye, s.eye, 12);
        if (!scene) {
            s.ready = false;
            return;
        }
        if (!Init(s, dev)) return;
        if (s.reset) s.count[0] = s.count[1] = 0, s.reset = false, s.ready = false, s.drawn_scene = 0;
        for (int l = 0; l < kLayers; l++) {
            const size_t n = std::min(s.pending[l].size() / 9, kCapacity - s.count[l]);
            if (!n) continue;
            // past what earlier frames' passes read
            std::memcpy(static_cast<char*>(s.triangles[l].contents) + s.count[l] * 36, s.pending[l].data(), n * 36);
            s.count[l] += n;
            s.pending[l].clear();
            s.fresh = true;
        }
    }
    // XBE_SUN_TRAVEL="x y z" (testing): the sun's travel in place of the title's, to stretch or turn the shadows
    if (static const char* e = std::getenv("XBE_SUN_TRAVEL"); e && *e) std::sscanf(e, "%f %f %f", &travel[0], &travel[1], &travel[2]);
    const float length = std::sqrt(travel[0] * travel[0] + travel[1] * travel[1] + travel[2] * travel[2]);
    if (!(length > 0.5f) || !(s.count[0] + s.count[1])) return;
    for (float& v : travel) v /= length;
    // across the sun's way: right and up of the map
    float right[3] = {travel[2], 0, -travel[0]};
    float rl = std::sqrt(right[0] * right[0] + right[2] * right[2]);
    if (rl < 1e-3f) right[0] = 1, right[2] = 0, rl = 1;
    right[0] /= rl, right[2] /= rl;
    const float up[3] = {travel[1] * right[2] - travel[2] * right[1], travel[2] * right[0] - travel[0] * right[2],
                         travel[0] * right[1] - travel[1] * right[0]};
    auto dot = [](const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    bool moved = !s.ready || scene != s.drawn_scene || dot(travel, s.drawn_travel) < 0.9999f;
    for (int i = 0; i < 3; i++) moved = moved || std::fabs(eye[i] - s.centre[i]) > kStep;
    if (!moved && !(s.fresh && s.frame - s.drawn_at >= kNewFrames)) return;
    // the centre in whole texels across the sun's way, so edges hold still as the map follows
    const float texel = 2 * kHalf / float(kSize);
    float centre[3] = {eye[0], eye[1], eye[2]};
    const float across = dot(eye, right), along = dot(eye, up);
    const float da = std::round(across / texel) * texel - across, du = std::round(along / texel) * texel - along;
    for (int i = 0; i < 3; i++) centre[i] += right[i] * da + up[i] * du;
    float m[12];
    for (int i = 0; i < 3; i++) m[i] = right[i] / (2 * kHalf), m[4 + i] = -up[i] / (2 * kHalf), m[8 + i] = travel[i] / (2 * kDepth);
    m[3] = 0.5f - dot(centre, right) / (2 * kHalf);
    m[7] = 0.5f + dot(centre, up) / (2 * kHalf);
    m[11] = 0.5f - dot(centre, travel) / (2 * kDepth);
    for (int l = 0; l < kLayers; l++) {
        MTLRenderPassDescriptor* d = [MTLRenderPassDescriptor renderPassDescriptor];
        d.depthAttachment.texture = s.maps;
        d.depthAttachment.slice = NSUInteger(l);
        d.depthAttachment.loadAction = MTLLoadActionClear;
        d.depthAttachment.clearDepth = 1;
        d.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:d];
        if (s.count[l]) {
            [e setRenderPipelineState:s.pipeline];
            [e setDepthStencilState:s.depth];
            [e setCullMode:MTLCullModeNone];
            [e setDepthClipMode:MTLDepthClipModeClamp];
            [e setVertexBuffer:s.triangles[l] offset:0 atIndex:0];
            [e setVertexBytes:m length:sizeof m atIndex:1];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:s.count[l] * 3];
        }
        [e endEncoding];
    }
    // XBE_SUN_DUMP=file (testing): the casters and the viewer at each drawing of the maps, the last 12 in file.0 to .11:
    // eye, travel (3 floats each), the two triangle counts (u32), then each layer's triangles. Game geometry: keep local
    if (static const char* dump = std::getenv("XBE_SUN_DUMP"); dump && *dump) {
        const std::string path = std::string(dump) + "." + std::to_string(s.draws % 12);
        LOGR("sun shadows: map %llu, eye %.1f %.1f %.1f, dumped to .%llu", (unsigned long long)s.draws + 1, eye[0], eye[1], eye[2],
             (unsigned long long)(s.draws % 12));
        if (std::FILE* out = std::fopen(path.c_str(), "wb")) {
            const uint32_t n[2] = {uint32_t(s.count[0]), uint32_t(s.count[1])};
            std::fwrite(eye, 4, 3, out), std::fwrite(travel, 4, 3, out), std::fwrite(n, 4, 2, out);
            for (int l = 0; l < kLayers; l++) std::fwrite(s.triangles[l].contents, 36, s.count[l], out);
            std::fclose(out);
        }
    }
    std::memcpy(s.matrix, m, sizeof m);
    std::memcpy(s.centre, eye, 12);
    std::memcpy(s.drawn_travel, travel, 12);
    s.drawn_scene = scene, s.drawn_at = s.frame, s.fresh = false, s.ready = true;
    if (s.draws++ % 120 == 0)
        LOGR("sun shadows: map %llu drawn: %zu held and %zu new triangles, sun travels %.3f %.3f %.3f", (unsigned long long)s.draws,
             s.count[0], s.count[1], travel[0], travel[1], travel[2]);
}

}  // namespace gpu::sun
