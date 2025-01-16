
// #pragma once


// struct GaussianGPU {
//     float3 position;    // Replaces Eigen::Vector3f
//     float shs[75];      // SHs assumed to have 75 elements (3 * 25)
//     float opacity;
//     float3 scale;       // Replaces Eigen::Vector3f
//     float4 rotation;    // Replaces Eigen::Vector4f
//     float covariance[6]; // Covariance matrix diagonal and off-diagonal terms
// };


// void launch_populate_gaussians_kernel(
//     int P,
//     const GaussianGPU* d_gaussians,
//     float* d_pos,
//     float* d_shs,
//     float* d_opacity,
//     float* d_scale,
//     float* d_rot);