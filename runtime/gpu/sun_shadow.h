// Sun shadows cast on the static world (Metal): a title hands in the triangles of what casts them, the backend draws
// them from the sun into a depth map around the viewer, and the world's pixel shaders read it (DrawAdjust::sun_receive).
//
// Two layers, because a title's world may already hold some shadows in its own light: kHeld casts the ones it does,
// kNew the ones it does not. A pixel is darkened only where a kNew caster takes the sun and no kHeld one does, so
// nothing is darkened twice: colour times lerp(1, g_shade, g_strength x (1 - Vnew) x Vheld).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace gpu::sun {

enum Layer : int { kHeld = 0, kNew = 1, kLayers = 2 };

inline std::atomic<float> g_strength{0.0f};                        // 0 off
inline std::atomic<float> g_shade[3] = {0.55f, 0.58f, 0.66f};      // shaded over lit, a channel
// 1 the terms as colour: blue a kNew shadow, red a kHeld one. 2 each pixel's place: 1 m stripes, its height as red. 3 the kNew layer alone, blue where shadowed
inline std::atomic<uint32_t> g_debug{0};

// any thread. scene: casters of different scenes may overlap in space; 0 none (no shadows drawn or read)
void SetScene(uint32_t scene);
// the way the sun's light travels, and the viewer's place: the map is drawn around it (metres, y up)
void SetView(const float travel[3], const float eye[3]);
// testing, the renderer's thread: the camera of the draws that receive, for Snapshot: rows 0 to 11 take a place (and 1)
// to the program's x, y and w; then the console pixel's scale x, y and offset x, y
void SetLens(const float lens[16]);
// floats / 9 triangles in world coordinates, wound either way; dropped when the layer is full
void AddCasters(uint32_t scene, Layer layer, const float* xyz, size_t floats);

}  // namespace gpu::sun

#ifdef __OBJC__
#import <Metal/Metal.h>
namespace gpu::sun {
// the renderer's thread, between its passes (once a frame): the maps drawn again where the view or the casters moved on
void Render(id<MTLDevice> dev, id<MTLCommandBuffer> cb);
// XBE_SUN_DUMP=file (testing), as a screenshot is taken: file.N holds the map's centre and sun travel (3 floats each),
// the two triangle counts (u32), each layer's triangles, then the frame's SetLens. Game geometry: keep local
void Snapshot();
// whether there is a drawn map to read
bool Ready();
id<MTLTexture> Maps();  // depth, kLayers slices
// of the drawn maps: world (and 1) to u, v and depth, three rows of four; toward the sun; metres a texel, depth a metre
void Constants(float matrix[12], float toward[3], float& texel, float& per_metre);
}  // namespace gpu::sun
#endif
