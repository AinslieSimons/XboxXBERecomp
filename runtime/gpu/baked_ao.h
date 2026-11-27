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
// (a, b, c as the draw lists a triangle's corners), -1 the other, 0 not known (drawn from both sides): then the side the
// viewer is on when it is first drawn, with viewer set here
inline int (*g_facing)(const State&, float viewer[3]) = nullptr;
inline std::atomic<uint32_t> g_scene{0};     // the scene being drawn, 0 none
inline std::atomic<float> g_strength{0.0f};  // 0 off, 1 the occlusion as baked
// a debug view of the eligible draws, in place of their colour: 0 none, 1 the occlusion alone, 2 their vertex colour
// alone (a title's baked light). XBE_AO_DEBUG sets the start
inline std::atomic<uint32_t> g_view{0};
// g_view 8 leaves out blended 3D draws: all of them, or with any set only those of these vertex programs (microcode hashes)
inline std::atomic<uint64_t> g_hide[8]{};
// per pixel (testing): above 0, a baked draw's pixels trace this many rays each at the scene instead of reading the
// stored grid, for an answer free of the grid's spacing. No smoothing: the noise is the rays' own. A draw takes part once
// its grid is baked, as ever
inline std::atomic<uint32_t> g_pixel_rays{0};
// g_view 13 (testing, with g_pixel_rays above 0): each pixel's triangle by the direction the bake takes as outward, as
// colour (outward * 0.5 + 0.5: up light green, +x pink, +z lilac)
// asks the title to log the camera of the next city draw it sees, to rebuild the view from the bake's file
inline std::atomic<bool> g_want_camera{false};
// the draw being executed: its entry from Lookup (0 none), set by the render thread around the backend's Draw
inline uint32_t g_draw = 0;

// on the thread that issues draws, before they are queued: the draw's first triangle in Triangles() plus one, 0 none
uint32_t Lookup(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices);

}  // namespace ao
}  // namespace gpu

#ifdef __OBJC__
#import <Metal/Metal.h>
namespace gpu::ao {
// per triangle (uint2): its first value in Values() and its grid size n, (n + 1)(n + 2) / 2 values in rows of n + 1 - i
id<MTLBuffer> Triangles();
id<MTLBuffer> Values();  // uchar, 255 open
// for the rays of g_pixel_rays: per triangle of Triangles(), 10 floats, its corners and +1 or -1 for the side of
// cross(b - a, c - a) that is outside
id<MTLBuffer> Corners();
// the scene as the last build had it: the structure and its triangles, 9 floats each; false while there is none
bool Live(id<MTLAccelerationStructure>* as, id<MTLBuffer>* verts);
}  // namespace gpu::ao
#endif
