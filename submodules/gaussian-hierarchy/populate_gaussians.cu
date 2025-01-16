// #include "cuda_runtime.h"
// #include "device_launch_parameters.h"
// #include <cuda.h>
// #include "populate_gaussians.h"


// __global__ void populate_gaussians_kernel(
//     int P,
//     const Gaussian* gaussians,
//     float* pos,
//     float* shs,
//     float* opacity,
//     float* scale,
//     float* rot
// ) {
//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i >= P) return;

//     const Gaussian& g = gaussians[i];

//     pos[i * 3 + 0] = g.position.x();
//     pos[i * 3 + 1] = g.position.y();
//     pos[i * 3 + 2] = g.position.z();

//     for (int j = 0; j < 3; j++) {
//         for (int k = 0; k < 25; k++) {
//             shs[i * (3 * 25) + j * 25 + k] = g.shs[j * 25 + k];
//         }
//     }

//     opacity[i] = g.opacity;

//     scale[i * 3 + 0] = g.scale.x();
//     scale[i * 3 + 1] = g.scale.y();
//     scale[i * 3 + 2] = g.scale.z();

//     rot[i * 4 + 0] = g.rotation.w();
//     rot[i * 4 + 1] = g.rotation.x();
//     rot[i * 4 + 2] = g.rotation.y();
//     rot[i * 4 + 3] = g.rotation.z();
// }


// void launch_populate_gaussians_kernel(
//     int P,
//     const Gaussian* d_gaussians,
//     float* d_pos,
//     float* d_shs,
//     float* d_opacity,
//     float* d_scale,
//     float* d_rot
// ) {
//     dim3 blockDim(256);
//     dim3 gridDim((P + blockDim.x - 1) / blockDim.x);

//     populate_gaussians_kernel<<<gridDim, blockDim>>>(
//         P, d_gaussians, d_pos, d_shs, d_opacity, d_scale, d_rot
//     );

//     cudaDeviceSynchronize(); // Ensure kernel execution is complete
// }