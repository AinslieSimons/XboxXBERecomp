// Baked ambient occlusion (Metal): the static world's occlusion, ray traced in the background from the triangles a title
// draws and kept per scene beside the shader cache (metalcache/ao), then read by those draws' pixel shaders.
//
// A title says which draws are static world geometry in world coordinates (g_eligible, on the thread that issues draws)
// and which scene they belong to (g_scene: draws of different scenes may overlap in space). Each such draw is known by
// its vertex data, its indices' address and its count; the first time one is drawn its triangles are read, and the
// store bakes every triangle not yet baked against all the scene's triangles seen so far. Each triangle gets a small
// grid of values across it (one every kTexel, at most kCap along an edge), which the pixel shader reads by
// [[primitive_id]] and [[barycentric_coord]]. A later run rebakes what was baked against far fewer triangles than the
// scene has since shown, so coverage and quality fill in as places are seen; nothing is ever waited for.
#pragma once

#include <atomic>
#include <cstdint>

namespace gpu {
struct State;
namespace ao {

// the title's: whether a draw is static world geometry in world coordinates (may set g_scene)
inline bool (*g_eligible)(const State&) = nullptr;
// the title's, for an eligible draw: which side of its triangles is the outside. +1 the side cross(b - a, c - a) points to
// (a, b, c as the draw lists a triangle's corners), -1 the other, 0 not known (drawn from both sides): then both sides
// are baked, and a pixel takes the one it shows. viewer: set here to where the draw is seen from
inline int (*g_facing)(const State&, float viewer[3]) = nullptr;
// the title's, for a draw baked on both sides: whether a triangle seen from the side cross(b - a, c - a) points to winds
// clockwise on screen (the draw's corners in its own space, as the vertex program gets them)
inline bool (*g_cross_clockwise)(const State&) = nullptr;
// Lookup's answer: the draw's first entry plus one in the low bits, and for one baked on both sides
constexpr uint32_t kBothSides = 0x80000000u, kCrossClockwise = 0x40000000u, kEntry = 0x3FFFFFFFu;
inline std::atomic<uint32_t> g_scene{0};     // the scene being drawn, 0 none
inline std::atomic<float> g_strength{0.0f};  // 0 off, 1 the occlusion as baked
// where the bake kept the lamps' light (tools/aobake --lamps): how much of the occlusion's darkening it takes back there
// (0 none, 1 all of it where the light is full), how much it brightens there (1 twice as bright at full light), and the
// power the light is raised to first (above 1 tightens the pools, below 1 spreads them)
inline std::atomic<float> g_lamp_keep{0.0f}, g_lamp_boost{0.0f}, g_lamp_focus{1.0f};
// and how much their shadows take: the baked share of a place's light that what stands before its lamps blocks, times
// this (0 none, 1 that share; never more than 0.85 of the colour)
inline std::atomic<float> g_lamp_shadow{0.0f};
// a debug view of the eligible draws, in place of their colour: 0 none, 1 the occlusion alone, 2 their vertex colour
// alone (a title's baked light), 13 the lamps' light alone, 14 what their shadows leave. XBE_AO_DEBUG sets the start
inline std::atomic<uint32_t> g_view{0};
// g_view 8 leaves out blended 3D draws: all of them, or with any set only those of these vertex programs (microcode hashes)
inline std::atomic<uint64_t> g_hide[8]{};
// the title's, for a draw through SetVertexShaderInput: a still object it places. mesh names what is drawn (its buffers,
// indices and count). Returns 0 for none, else an id of this mesh at this place, with world the object's transform
// (3 rows of 4), the same bits every time for one id. Such a draw takes the baked occlusion and casts into it: its
// triangles join the scene in world places, and the world's meshes beside it are baked again
inline uint32_t (*g_prop)(const State&, uint64_t mesh, float world[12]) = nullptr;
// the scene drawn was baked whole beforehand (tools/aobake). g_prop may then answer at a mesh's first sight in a place,
// with kProvisional set in the id: such a draw takes the occlusion if the bake knows the prop, and is left alone if not
inline std::atomic<bool> g_whole{false};
constexpr uint32_t kProvisional = 0x80000000u;
// the draw being executed: its entry from Lookup (0 none), set by the render thread around the backend's Draw
inline uint32_t g_draw = 0;

// on the thread that issues draws, before they are queued: the draw's first entry in Triangles() plus one (kEntry) with
// the bits above, 0 none
uint32_t Lookup(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices);

}  // namespace ao
}  // namespace gpu

#ifdef __OBJC__
#import <Metal/Metal.h>
namespace gpu::ao {
// per triangle (uint2): its first value in Values() and its grid size n, (n + 1)(n + 2) / 2 values in rows of n + 1 - i.
// A draw baked on both sides has two for each triangle: the side cross() points to, then the other
id<MTLBuffer> Triangles();
id<MTLBuffer> Values();  // uchar, 255 open
}  // namespace gpu::ao
#endif
