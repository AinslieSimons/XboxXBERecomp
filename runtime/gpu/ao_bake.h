// The baked occlusion's core (gpu/baked_ao.h): the meshes, their files and the ray tracing that fills their grids. Used
// by the renderer, which bakes as a game draws, and by tools/aobake, which bakes a whole collected scene beforehand.
// Plain Metal and the standard library only. Objective-C++.
#pragma once
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gpu::ao::core {

// a bake: kRays cosine-weighted rays a point, kRadius metres long, from kEps off the surface on its outer side. A hit on
// a surface facing within about 18 degrees of the point's own and less than kLayer from its plane is not an occluder: the
// city's roads are laid in overlapping layers (nearly half of Hong Kong's ground cells hold two within 30 cm), which
// otherwise darken each other a flat grey. Points keep kInset from their triangle's edges
constexpr float kRadius = 8.0f, kEps = 0.02f, kLayer = 0.25f, kLayerCos = 0.95f, kInset = 0.05f;
constexpr uint32_t kFormat = 9;  // the files' record layout and the bake's method
// the renderer's buffers, sized for a whole city baked finely: 128 MB for the triangles and 1.5 GB for their values,
// set aside only once a scene is drawn with the occlusion on (a machine short of memory leaves it off). The pixel shader
// reads a draw's first triangle as a float: whole up to 16M
constexpr size_t kTriCapacity = size_t(16) << 20, kValCapacity = size_t(1536) << 20;
// one prop placed again: every corner within so far
constexpr float kSame = 0.1f;
// in a record's triangle count: its grids are of both sides (Mesh::grid)
constexpr uint32_t kTwoSides = 0x80000000u;
// and this: some of its grids carry the lamps' light (Mesh::lit)
constexpr uint32_t kHasLamps = 0x40000000u;
// a lamp's light is stored up to this far from it whatever it faces or what stands between: the fitting itself, which gives
// light and must not be darkened. Rays to a lamp stop this far short of it, inside its housing
// a surface met from behind farther than this does not mark its sample as buried in something
constexpr float kBuriedWithin = 2.0f;
// a lamp is a ball of this radius for its shadows, each sample asking it this many ways
constexpr float kLampSize = 0.6f;
constexpr uint32_t kLampRays = 16;
// the share of a place's light that what stands before its lamps takes: each lamp's own part, blocked, over that of all of
// them and kShadowBase (the light of the sky and the walls round about, in the units of a lamp's: 1 close under one). By
// the game's own reaches, not the bake's longer ones, which would count lamps blocks away behind whole buildings
constexpr float kShadowBase = 0.35f;
// Mesh::lit's bits: a grid's values followed by the lamps' light, and then by the share their shadows take
constexpr uint8_t kLitLamps = 1, kLitShadow = 2;
constexpr float kFitting = 0.5f, kLampGap = 0.4f, kLampGain = 1.6f;
// a file's first eight bytes: the renderer's own bakes as it goes, and a scene baked whole beforehand
constexpr char kMagicLive[8] = {'X', 'B', 'E', 'A', 'O', 'B', 'K', '1'};
constexpr char kMagicWhole[8] = {'X', 'B', 'E', 'A', 'O', 'P', 'B', '1'};

struct Mesh {
    std::vector<float> xyz;  // 9 a triangle, as the draw lists them
    // each triangle's n, and a value a point, empty until baked. A mesh drawn from both sides (facing 0) has two of each
    // for a triangle: all of the side cross(b - a, c - a) points to, then all of the other
    std::vector<uint8_t> grid, values;
    // empty, or one a grid of kLit bits: the grid's values are followed by as many again for each bit set, in this order:
    // the light the lamps give each point (0 to 255, shadowed), kept for grids a lamp reaches; and the share of the
    // light their shadows take there, kept for grids one falls on
    std::vector<uint8_t> lit;
    float eye[3] = {};        // the viewer when first drawn
    int32_t facing = 0;       // +1 outward along cross(b - a, c - a), -1 against it, 0 not known: drawn from both sides
    uint32_t baked_with = 0;  // the scene's triangles when baked
    uint32_t gpu = 0;         // the renderer's: first triangle in its buffers plus one, 0 not there
    uint32_t val_at = 0;      // its first value there, while gpu
    uint64_t object = 0;      // a prop's: its object space triangles' hash, to know it again placed a hair off. 0 the world's own
    float lo[3] = {}, hi[3] = {};
};
using Meshes = std::unordered_map<uint64_t, Mesh>;  // by the hash of the world space triangles

inline size_t ValuesOf(uint32_t n) { return size_t(n + 1) * (n + 2) / 2; }
inline size_t TrianglesOf(const Mesh& m) { return m.xyz.size() / 9; }
// the values grid g of a mesh takes
inline size_t BlockOf(const Mesh& m, size_t g) {
    const uint8_t lit = g < m.lit.size() ? m.lit[g] : 0;
    return ValuesOf(m.grid[g]) * (1 + ((lit & kLitLamps) != 0) + ((lit & kLitShadow) != 0));
}
inline bool TwoSided(const Mesh& m) { return !m.grid.empty() && m.grid.size() == 2 * TrianglesOf(m); }
void Bounds(Mesh& m);
// whether a one sided triangle's outside is against cross(b - a, c - a)
bool Turned(const Mesh& m);
// a prop of this object with every corner within kSame
bool SameCorners(const std::vector<float>& a, const std::vector<float>& b);

// a file: the magic, a hash of how it was made, then a record a mesh (the last of one content counts). Read returns
// false for no file or another magic; made is the file's hash; whole false where the last record is cut off
bool Read(const std::filesystem::path& path, const char magic[8], uint64_t& made, Meshes& out, size_t& records, bool* whole = nullptr);
// appends the records, or with fresh (or no file there yet) writes the file anew, whole or not at all
void Write(const std::filesystem::path& path, const char magic[8], uint64_t made,
           const std::vector<std::pair<uint64_t, const Mesh*>>& meshes, bool fresh = false);

struct Settings {
    float texel = 0.25f;  // metres a step along a triangle's longest edge, at most cap steps (at most 255)
    uint32_t cap = 16, rays = 128;
    // above 0: a triangle is sampled at that spacing and keeps the fewest of its steps whose straight lines come within
    // these of every sample (values of 255: the root mean square and the largest)
    float keep_rms = 0, keep_max = 0;
    int pause_us = 1000;  // between command buffers, for a game's frames
};

// a lamp. Its light at d metres is (1 - d / reach)^2 x sqrt(facing) x kLampGain, no more than 1: pools rather than the
// game's own falloff (0x409E0: whole to reach - fade), which with the reach stretched lit everything alike. fade is unused
struct Lamp {
    float place[3], reach, fade, own;  // own: the game's reach, for the shadows
};

struct Stats {
    size_t lit = 0, shadowed = 0;  // grids the lamps reach, grids their shadows fall on
    size_t meshes = 0, props = 0, triangles = 0, against_winding = 0, points = 0, buried = 0, values = 0;
};

class Baker {
  public:
    bool Init(id<MTLDevice> dev, std::string& error);
    // the scene the next bakes see: 9 floats a triangle, and for each +1, -1 or 0 as Mesh::facing says of it
    bool Scene(const std::vector<float>& xyz, const std::vector<int8_t>& sides);
    // the lamps whose light the next bakes keep beside the occlusion (none: no second values)
    void Lamps(const std::vector<Lamp>& lamps);
    // fills grid, values and lit of each mesh; first: its first triangle in the scene
    bool Bake(const std::vector<std::pair<Mesh*, uint32_t>>& batch, const Settings& how, Stats& stats);

  private:
    id<MTLDevice> dev_;
    id<MTLCommandQueue> queue_;
    id<MTLComputePipelineState> pso_;
    id<MTLAccelerationStructure> scene_;
    id<MTLBuffer> verts_, sides_, lamps_;
    uint32_t lamp_count_ = 0;
};

}  // namespace gpu::ao::core
