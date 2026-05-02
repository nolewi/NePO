/**
 * Copyright (c) 2021 Darius Rückert
* Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

// #undef CUDA_DEBUG
// #define CUDA_NDEBUG

// #include "saiga/colorize.h"
#include "saiga/cuda/reduce.h"
#include "saiga/vision/torch/CudaHelper.h"

#include "Octree.h"
#include "PointRenderer.h"
#include "PointRendererHelper.h"

#include <c10/cuda/CUDACachingAllocator.h>

#include "cooperative_groups.h"

#ifdef CUDA_DEBUG
#    define CUDA_DEBUG_ASSERT(_x) CUDA_KERNEL_ASSERT(_x)
#else
#    define CUDA_DEBUG_ASSERT(_x)
#endif

#define DEPTH_FILL_VALUE 100000

// Blog: https://ai.googleblog.com/2019/08/turbo-improved-rainbow-colormap-for.html
// Code: https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d476c7
__device__ inline vec3 colorizeTurbo(float x)
{
    const vec4 kRedVec4   = vec4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f);
    const vec4 kGreenVec4 = vec4(0.09140261f, 2.19418839f, 4.84296658f, -14.18503333f);
    const vec4 kBlueVec4  = vec4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f);
    const vec2 kRedVec2   = vec2(-152.94239396f, 59.28637943f);
    const vec2 kGreenVec2 = vec2(4.27729857f, 2.82956604f);
    const vec2 kBlueVec2  = vec2(-89.90310912f, 27.34824973f);

    x       = __saturatef(x);
    vec4 v4 = vec4(1.0f, x, x * x, x * x * x);
    // vec2 v2 = v4.zw * v4.z;
    vec2 v2 = vec2(v4[2], v4[3]) * v4[2];
    return vec3(dot(v4, kRedVec4) + dot(v2, kRedVec2), dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
                dot(v4, kBlueVec4) + dot(v2, kBlueVec2));
}

static constexpr int default_block_size = 256;

int PointRendererCache::epoch = 0;

struct DeviceRenderParams
{
    int num_texture_channels;
    bool check_normal;
    float dropout;
    bool ghost_gradients;
    float dist_cutoff;
    int num_layers;
    float depth_accept;
    float drop_out_radius_threshold;
    bool drop_out_points_by_radius;
    int test_backward_mode;
    float distortion_gradient_factor;
    float K_gradient_factor;
    bool screen_size_cutoff_per_layer;
    float screen_size_cutoff;
    float screen_size_cutoff_per_layer_divisor;

    // For every layer a batch of images
    // [layers, batches, 1, height_of_layer, width_of_layer]
    StaticDeviceTensor<float, 4> depth[max_layers];
    StaticDeviceTensor<float, 4> weight[max_layers];

    StaticDeviceTensor<float, 2> in_texture;
    StaticDeviceTensor<float, 3> tmp_projections;

    // for every image one pose
    Sophus::SE3d* _poses;

    HD inline Sophus::SE3f Pose(int image_index) { return _poses[image_index].cast<float>(); }

    // [num_cameras, num_model_params]
    StaticDeviceTensor<float, 2> intrinsics;

    HD inline thrust::pair<IntrinsicsPinholef, Distortionf> PinholeIntrinsics(int camera_index)
    {
        float* ptr             = &intrinsics(camera_index, 0);
        IntrinsicsPinholef K   = ((vec5*)ptr)[0];
        Distortionf distortion = ((vec8*)(ptr + 5))[0];

        // Distortionf zero_distortion;  // use this if you are sure you want no distortion at all (like in recordings)
        return {K, distortion};
    }

    HD inline thrust::pair<Vector<float, 5>, ArrayView<const float>> OcamIntrinsics(int camera_index)
    {
        float* ptr = &intrinsics(camera_index, 0);
        int count  = intrinsics.sizes[1];

        Vector<float, 5> aff = ((vec5*)ptr)[0];
        ArrayView<const float> poly((ptr + 5), count - 5);

        return {aff, poly};
    }

    // vec5* intrinsics_pinhole;
    // vec8* intrinsics_distortion;

    DeviceRenderParams() {}

    DeviceRenderParams(RenderParams params)
    {
        num_texture_channels                 = params.num_texture_channels;
        check_normal                         = params.check_normal;
        dropout                              = params.dropout;
        ghost_gradients                      = params.ghost_gradients;
        dist_cutoff                          = params.dist_cutoff;
        depth_accept                         = params.depth_accept;
        drop_out_points_by_radius            = params.drop_out_points_by_radius;
        drop_out_radius_threshold            = params.drop_out_radius_threshold;
        test_backward_mode                   = params.test_backward_mode;
        distortion_gradient_factor           = params.distortion_gradient_factor;
        K_gradient_factor                    = params.K_gradient_factor;
        screen_size_cutoff_per_layer         = params.screen_size_cutoff_per_layer;
        screen_size_cutoff                   = params.screen_size_cutoff;
        screen_size_cutoff_per_layer_divisor = params.screen_size_cutoff_per_layer_divisor;
    }
};

struct DeviceForwardParams
{
    StaticDeviceTensor<float, 4> neural_out[max_layers];
};

struct DeviceBackwardParams
{
    Vec6* out_gradient_pose;
    float* out_gradient_pose_count;

    vec4* out_gradient_points;
    float* out_gradient_points_count;

    StaticDeviceTensor<float, 2> out_gradient_intrinsics;
    float* out_gradient_intrinsics_count;

    StaticDeviceTensor<float, 2> out_gradient_texture;
    StaticDeviceTensor<float, 4> in_gradient_image[max_layers];
};

static __device__ __constant__ DeviceRenderParams d_render_params;
static __device__ __constant__ DeviceForwardParams d_forward_params;
static __device__ __constant__ DeviceBackwardParams d_backward_params;

__global__ void Clear(ImageView<Packtype> src, ImageView<float> dsrc)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= src.width || gy >= src.height) return;


    CUDA_DEBUG_ASSERT(dsrc(gy, gx) == 100000);
    src(gy, gx)  = PackIndex(1000000, 0);
    dsrc(gy, gx) = 100000;
}

#ifdef _CG_HAS_MATCH_COLLECTIVE

template <int GROUP_SIZE = 32>
__device__ cooperative_groups::coalesced_group subgroupPartitionNV(ivec2 p)
{
    using namespace cooperative_groups;
    thread_block block                   = this_thread_block();
    thread_block_tile<GROUP_SIZE> tile32 = tiled_partition<GROUP_SIZE>(block);

    coalesced_group g1 = labeled_partition(tile32, p(0));
    coalesced_group g2 = labeled_partition(tile32, p(1));

    details::_coalesced_group_data_access acc;
    return acc.construct_from_mask<coalesced_group>(acc.get_mask(g1) & acc.get_mask(g2));
}


template <typename T, int GROUP_SIZE = 32>
__device__ T subgroupPartitionedAddNV(T value, cooperative_groups::coalesced_group group)
{
    int s = group.size();
    int r = group.thread_rank();

    for (int offset = GROUP_SIZE / 2; offset > 0; offset /= 2)
    {
        auto v = group.template shfl_down(value, offset);
        if (r + offset < s) value += v;
    }
    return value;
}

template <typename T, int GROUP_SIZE = 32>
__device__ T subgroupPartitionedMinNV(T value, cooperative_groups::coalesced_group group)
{
    int s = group.size();
    int r = group.thread_rank();

    for (int offset = GROUP_SIZE / 2; offset > 0; offset /= 2)
    {
        auto v = group.template shfl_down(value, offset);
        if (r + offset < s) value = min(value, v);
    }
    return value;
}

#endif

template <int num_layers, bool opt_test, bool opt_ballot, bool opt_early_z>
__device__ void DepthPrepassMultiImpl(DevicePointCloud& point_cloud, ReducedImageInfo& cam, int batch, int offset = 0)
{
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();

    for (int point_id = grid.thread_rank() - offset; point_id < point_cloud.Size(); point_id += grid.size())
    {
        vec2 ip;
        float z;
        float radius_pixels;

        if (opt_test)
        {
            float* dst    = &d_render_params.tmp_projections.Get({batch, point_id, 0});
            float4 res    = ((float4*)dst)[0];
            ip(0)         = res.x;
            ip(1)         = res.y;
            z             = res.z;
            radius_pixels = res.w;

            if (z <= 0) continue;
        }
        else
        {
            vec3 position;
            vec3 normal;
            vec2 image_p_a;
            float drop_out_radius;

            CUDA_KERNEL_ASSERT(cam.image_index >= 0);

            Sophus::SE3f V                                 = d_render_params.Pose(cam.image_index);
            thrust::tie(position, normal, drop_out_radius) = point_cloud.GetPoint(point_id);

            if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
            {
                CUDA_KERNEL_ASSERT(cam.camera_model_type == CameraModel::PINHOLE_DISTORTION);
                auto [K, distortion]      = d_render_params.PinholeIntrinsics(cam.camera_index);
                thrust::tie(image_p_a, z) = ProjectPointPinhole(
                    position, normal, V, K, distortion, d_render_params.check_normal, d_render_params.dist_cutoff);
                radius_pixels = K.fx * cam.crop_transform.fx * drop_out_radius / z;
            }
            else if (cam.camera_model_type == CameraModel::OCAM)
            {
                auto [aff, poly]          = d_render_params.OcamIntrinsics(cam.camera_index);
                thrust::tie(image_p_a, z) = ProjectPointOcam(position, normal, V, aff, poly,
                                                             d_render_params.check_normal, d_render_params.dist_cutoff);

                radius_pixels = d_render_params.depth[0].Image().w * cam.crop_transform.fx * drop_out_radius / z;
            }

            if (z == 0) continue;
            ip = cam.crop_transform.normalizedToImage(image_p_a);
        }

#pragma unroll
        for (int layer = 0; layer < num_layers; ++layer, radius_pixels *= 0.5f, ip *= 0.5f)
        {
            if (d_render_params.drop_out_points_by_radius && radius_pixels < d_render_params.drop_out_radius_threshold)
            {
                break;
            }

            ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

            // Check in image
            if (!d_render_params.depth[layer].Image().inImage2(p_imgi(1), p_imgi(0))) continue;



            float* dst_pos = &(d_render_params.depth[layer](batch, 0, p_imgi(1), p_imgi(0)));

            if (opt_early_z)
            {
                // earlyz
                if (z >= *dst_pos) continue;
            }

            int i_depth = reinterpret_cast<int*>(&z)[0];

#ifdef _CG_HAS_MATCH_COLLECTIVE
            if constexpr (opt_ballot)
            {
                auto ballot   = subgroupPartitionNV(p_imgi);
                int min_depth = subgroupPartitionedMinNV(i_depth, ballot);
                if (ballot.thread_rank() == 0)
                {
                    atomicMin((int*)dst_pos, min_depth);
                }
            }
            else
#endif

            {
                atomicMin((int*)dst_pos, i_depth);
            }
        }
    }
}

template <int num_layers, bool opt_test, bool opt_ballot, bool opt_early_z>
__global__ void DepthPrepassMulti(DevicePointCloud point_cloud, ReducedImageInfo cam, int batch)
{
    DepthPrepassMultiImpl<num_layers, opt_test, opt_ballot, opt_early_z>(point_cloud, cam, batch);
}

template <int num_layers, bool opt_test, bool opt_ballot, bool opt_early_z>
__global__ void DepthPrepassMultiOctree(ArrayView<OctreeNodeCuda> nodes, int node_id, ReducedImageInfo cam, int batch)
{
    DepthPrepassMultiImpl<num_layers, opt_test, opt_ballot, opt_early_z>(nodes[node_id].point_cloud, cam, batch);
}

template <int num_layers, bool opt_test, bool opt_ballot, bool opt_early_z>
__device__ void write_to_depth_tex(vec2& ip, float z, float radius_pixels, int batch, float node_screen_size)
{
#pragma unroll
    for (int layer = 0; layer < num_layers; ++layer, radius_pixels *= 0.5f, ip *= 0.5f,
             node_screen_size /= d_render_params.screen_size_cutoff_per_layer_divisor)
    {
        if (d_render_params.drop_out_points_by_radius && radius_pixels < d_render_params.drop_out_radius_threshold)
        {
            break;
        }
        if (d_render_params.screen_size_cutoff_per_layer && node_screen_size < d_render_params.screen_size_cutoff)
        {
            break;
        }

        ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

        // Check in image
        if (!d_render_params.depth[layer].Image().inImage2(p_imgi(1), p_imgi(0))) continue;



        float* dst_pos = &(d_render_params.depth[layer](batch, 0, p_imgi(1), p_imgi(0)));

        if (opt_early_z)
        {
            // earlyz
            if (z >= *dst_pos) continue;
        }

        int i_depth = reinterpret_cast<int*>(&z)[0];

#ifdef _CG_HAS_MATCH_COLLECTIVE
        if constexpr (opt_ballot)
        {
            auto ballot   = subgroupPartitionNV(p_imgi);
            int min_depth = subgroupPartitionedMinNV(i_depth, ballot);
            if (ballot.thread_rank() == 0)
            {
                atomicMin((int*)dst_pos, min_depth);
            }
        }
        else
#endif

        {
            atomicMin((int*)dst_pos, i_depth);
        }
    }
}

template <int num_layers, bool opt_test, bool opt_ballot, bool opt_early_z>
__device__ void test_nop_function(DevicePointCloud& point_cloud, ReducedImageInfo& cam, Sophus::SE3f& V,
                                  IntrinsicsPinholef& K, Distortionf& distortion, int batch, int point_id,
                                  float node_screen_size)
{
    if (point_id >= point_cloud.Size())
    {
        return;
    }

    vec2 ip;
    float z;
    float radius_pixels;

    if (opt_test)
    {
        float* dst    = &d_render_params.tmp_projections.Get({batch, point_id, 0});
        float4 res    = ((float4*)dst)[0];
        ip(0)         = res.x;
        ip(1)         = res.y;
        z             = res.z;
        radius_pixels = res.w;

        if (z <= 0) return;
    }
    else
    {
        vec3 position;
        vec3 normal;
        vec2 image_p_a;
        float drop_out_radius;

        CUDA_KERNEL_ASSERT(cam.image_index >= 0);

        //        Sophus::SE3f V                                 = d_render_params.Pose(cam.image_index);
        thrust::tie(position, normal, drop_out_radius) = point_cloud.GetPoint(point_id);


        if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
        {
            CUDA_KERNEL_ASSERT(cam.camera_model_type == CameraModel::PINHOLE_DISTORTION);

            thrust::tie(image_p_a, z) = ProjectPointPinhole(position, normal, V, K, distortion,
                                                            d_render_params.check_normal, d_render_params.dist_cutoff);
            radius_pixels             = K.fx * cam.crop_transform.fx * drop_out_radius / z;
        }
        else if (cam.camera_model_type == CameraModel::OCAM)
        {
            auto [aff, poly]          = d_render_params.OcamIntrinsics(cam.camera_index);
            thrust::tie(image_p_a, z) = ProjectPointOcam(position, normal, V, aff, poly, d_render_params.check_normal,
                                                         d_render_params.dist_cutoff);

            radius_pixels = d_render_params.depth[0].Image().w * cam.crop_transform.fx * drop_out_radius / z;
        }

        if (z == 0) return;
        ip = cam.crop_transform.normalizedToImage(image_p_a);
    }

    write_to_depth_tex<num_layers, opt_test, opt_ballot, opt_early_z>(ip, z, radius_pixels, batch, node_screen_size);
}



template <int num_layers, bool opt_test, bool opt_ballot, bool opt_early_z>
__global__ void DepthPrepassMultiTotalOctree(ArrayView<OctreeNodeCuda> nodes, ArrayView<int> start_address,
                                             ReducedImageInfo cam, int batch)
{
    // get first point id
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    int point_start_id                  = grid.thread_rank();
    if (point_start_id >= start_address[nodes.size()]) return;
    // find node
    int start_id = 0;
    int end_id   = nodes.size() - 1;
    while (start_id != end_id)
    {
        int mid = (start_id + end_id) / 2;
        if (point_start_id < start_address[mid])
        {
            end_id = mid;
        }
        else if (point_start_id >= start_address[mid])
        {
            start_id = mid;
            if (start_address[mid + 1] > point_start_id)
            {
                break;
            }
            else if (start_address[mid + 1] <= point_start_id)
            {
                start_id = mid + 1;
            }
        }
    }

    __shared__ Sophus::SE3f V;
    __shared__ vec5 vK;
    __shared__ vec8 vDistortion;
    if (threadIdx.x == 0)
    {
        V           = d_render_params.Pose(cam.image_index);
        float* ptr  = &d_render_params.intrinsics(cam.camera_index, 0);
        vK          = ((vec5*)ptr)[0];
        vDistortion = ((vec8*)(ptr + 5))[0];
    }
    __syncthreads();

    auto K               = IntrinsicsPinholef(vK);
    auto distortion      = Distortionf(vDistortion);
    int point_id_in_node = point_start_id - start_address[start_id];

    //    if (point_start_id % 100 == 0)
    //    {
    //        printf("%4d, [%8d, %8d], id: %8d, nid: %8d, %8llu, %8llu\n", start_id, start_address[start_id],
    //        start_address[start_id + 1],
    //               point_start_id, point_start_id - start_address[start_id], grid.size(),
    //               point_start_id - start_address[start_id] + grid.size());
    //    }

    // pass the start address at the node as offset so the correct point from that node is used
    test_nop_function<num_layers, opt_test, opt_ballot, opt_early_z>(
        nodes[start_id].point_cloud, cam, V, K, distortion, batch, point_id_in_node, nodes[start_id].screen_size);
    //    DepthPrepassMultiImpl<num_layers, opt_test, opt_ballot, opt_early_z>(nodes[start_id].point_cloud, cam, batch,
    //                                                                         start_address[start_id]);

    //    if (point_start_id % 100 == 0)
    //    {
    //        printf("DONE\n");
    //    }
}


template <int num_layers, bool opt_test>
__device__ void RenderForwardMultiImpl(DevicePointCloud& point_cloud, StaticDeviceTensor<float, 2>& in_texture,
                                       float* dropout_p, ReducedImageInfo& cam, int batch, int offset = 0)
{
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    //    CUDA_KERNEL_ASSERT(point_cloud.Size() == in_texture.sizes[1]);
    for (int point_id = grid.thread_rank() - offset; point_id < point_cloud.Size(); point_id += grid.size())
    {
        //        if (point_id == 0)
        //        {
        //            printf("dist cutoff %f\n", d_render_params.dist_cutoff);
        //        }

        if (d_render_params.dropout > 0)
        {
            CUDA_KERNEL_ASSERT(d_render_params.dropout == 0);
            bool drop_out = dropout_p[point_id] == 1;
            if (drop_out) return;
        }

        vec2 ip;
        float z;
        float radius_pixels;

        if (opt_test)
        {
            float* dst    = &d_render_params.tmp_projections.Get({batch, point_id, 0});
            float4 res    = ((float4*)dst)[0];
            ip(0)         = res.x;
            ip(1)         = res.y;
            z             = res.z;
            radius_pixels = res.w;

            if (z <= 0) continue;
        }
        else
        {
            vec3 position;
            vec3 normal;
            vec2 image_p_a;
            vec2 uip;
            vec2 cip;
            float drop_out_radius;

            Sophus::SE3f V                                 = d_render_params.Pose(cam.image_index);
            thrust::tie(position, normal, drop_out_radius) = point_cloud.GetPoint(point_id);

            if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
            {
                auto [K, distortion]      = d_render_params.PinholeIntrinsics(cam.camera_index);
                thrust::tie(image_p_a, z) = ProjectPointPinhole(
                    position, normal, V, K, distortion, d_render_params.check_normal, d_render_params.dist_cutoff);
                radius_pixels = K.fx * cam.crop_transform.fx * drop_out_radius / z;
            }
            else if (cam.camera_model_type == CameraModel::OCAM)
            {
                auto [aff, poly]          = d_render_params.OcamIntrinsics(cam.camera_index);
                thrust::tie(image_p_a, z) = ProjectPointOcam(position, normal, V, aff, poly,
                                                             d_render_params.check_normal, d_render_params.dist_cutoff);
                radius_pixels = d_render_params.depth[0].Image().w * cam.crop_transform.fx * drop_out_radius / z;
            }

            if (z == 0) continue;
            ip = cam.crop_transform.normalizedToImage(image_p_a);
        }

        int texture_index = point_cloud.GetIndex(point_id);
        //        CUDA_KERNEL_ASSERT(point_id < in_texture.sizes[1]);
        //        CUDA_KERNEL_ASSERT(texture_index == point_id);
        // these two were the original checks
        CUDA_KERNEL_ASSERT(texture_index >= 0);
        CUDA_KERNEL_ASSERT(texture_index < in_texture.sizes[1]);

#pragma unroll
        for (int layer = 0; layer < num_layers; ++layer, radius_pixels *= 0.5f, ip *= 0.5f)
        // for (int layer = num_layers - 1; layer >= 0; --layer, radius_pixels *= 2.f, ip *= 2.f)
        {
            if (d_render_params.drop_out_points_by_radius && radius_pixels < d_render_params.drop_out_radius_threshold)
            {
                break;
            }

            ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

            // Check in image
            if (!d_render_params.depth[layer].Image().inImage2(p_imgi(1), p_imgi(0))) continue;


            float image_depth = d_render_params.depth[layer](batch, 0, p_imgi(1), p_imgi(0));
            if (z > image_depth * (d_render_params.depth_accept + 1)) continue;

            //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[0] >= batch);
            //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[1] >= in_texture.sizes[0]);
            //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[2] >=  p_imgi(1));
            //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[3] >=  p_imgi(0));
            //            CUDA_KERNEL_ASSERT(d_render_params.weight[layer].sizes[1] >=  1);

            for (int ci = 0; ci < in_texture.sizes[0]; ++ci)
            {
                float t = in_texture(ci, texture_index);
                atomicAdd(&d_forward_params.neural_out[layer](batch, ci, p_imgi(1), p_imgi(0)), t);
            }

            auto* dst_pos_weight = &(d_render_params.weight[layer](batch, 0, p_imgi(1), p_imgi(0)));
            atomicAdd(dst_pos_weight, 1);
        }
    }
}

template <int num_layers, bool opt_test>
__global__ void RenderForwardMulti(DevicePointCloud point_cloud, float* dropout_p, ReducedImageInfo cam, int batch)
{
    RenderForwardMultiImpl<num_layers, opt_test>(point_cloud, d_render_params.in_texture, dropout_p, cam, batch);
}

template <int num_layers, bool opt_test>
__global__ void RenderForwardMultiOctree(ArrayView<OctreeNodeCuda> nodes, int node_id, float* dropout_p,
                                         ReducedImageInfo cam, int batch)
{
    RenderForwardMultiImpl<num_layers, opt_test>(nodes[node_id].point_cloud, nodes[node_id].texture, dropout_p, cam,
                                                 batch);
}


template <int num_layers>
__device__ void write_to_render_tex(StaticDeviceTensor<float, 2>& in_texture, int texture_index, vec2& ip, float z,
                                    float radius_pixels, int batch, float node_screen_size)
{
#pragma unroll
    for (int layer = 0; layer < num_layers; ++layer, radius_pixels *= 0.5f, ip *= 0.5f,
             node_screen_size /= d_render_params.screen_size_cutoff_per_layer_divisor)
    // for (int layer = num_layers - 1; layer >= 0; --layer, radius_pixels *= 2.f, ip *= 2.f)
    {
        if (d_render_params.drop_out_points_by_radius && radius_pixels < d_render_params.drop_out_radius_threshold)
        {
            break;
        }
        if (d_render_params.screen_size_cutoff_per_layer && node_screen_size < d_render_params.screen_size_cutoff)
        {
            break;
        }

        ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

        // Check in image
        if (!d_render_params.depth[layer].Image().inImage2(p_imgi(1), p_imgi(0))) continue;


        float image_depth = d_render_params.depth[layer](batch, 0, p_imgi(1), p_imgi(0));
        if (z > image_depth * (d_render_params.depth_accept + 1)) continue;

        //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[0] >= batch);
        //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[1] >= in_texture.sizes[0]);
        //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[2] >=  p_imgi(1));
        //            CUDA_KERNEL_ASSERT(d_forward_params.neural_out[layer].sizes[3] >=  p_imgi(0));
        //            CUDA_KERNEL_ASSERT(d_render_params.weight[layer].sizes[1] >=  1);

        for (int ci = 0; ci < in_texture.sizes[0]; ++ci)
        {
            float t = in_texture(ci, texture_index);
            atomicAdd(&d_forward_params.neural_out[layer](batch, ci, p_imgi(1), p_imgi(0)), t);
        }

        auto* dst_pos_weight = &(d_render_params.weight[layer](batch, 0, p_imgi(1), p_imgi(0)));
        atomicAdd(dst_pos_weight, 1);
    }
}

template <int num_layers, bool opt_test>
__device__ void test_render_func(DevicePointCloud& point_cloud, StaticDeviceTensor<float, 2>& in_texture,
                                 float* dropout_p, ReducedImageInfo& cam, Sophus::SE3f& V, IntrinsicsPinholef& K,
                                 Distortionf& distortion, int& batch, int point_id, int node_id, float node_screen_size)
{
    if (point_id >= point_cloud.Size())
    {
        return;
    }
    //        if (point_id == 0)
    //        {
    //            printf("dist cutoff %f\n", d_render_params.dist_cutoff);
    //        }
    CUDA_KERNEL_ASSERT(point_cloud.Size() == in_texture.sizes[1]);

    if (d_render_params.dropout > 0)
    {
        CUDA_KERNEL_ASSERT(d_render_params.dropout == 0);
        bool drop_out = dropout_p[point_id] == 1;
        if (drop_out) return;
    }

    vec2 ip;
    float z;
    float radius_pixels;

    if (opt_test)
    {
        float* dst    = &d_render_params.tmp_projections.Get({batch, point_id, 0});
        float4 res    = ((float4*)dst)[0];
        ip(0)         = res.x;
        ip(1)         = res.y;
        z             = res.z;
        radius_pixels = res.w;

        if (z <= 0) return;
    }
    else
    {
        vec3 position;
        vec3 normal;
        vec2 image_p_a;
        vec2 uip;
        vec2 cip;
        float drop_out_radius;

        thrust::tie(position, normal, drop_out_radius) = point_cloud.GetPoint(point_id);

        if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
        {
            thrust::tie(image_p_a, z) = ProjectPointPinhole(position, normal, V, K, distortion,
                                                            d_render_params.check_normal, d_render_params.dist_cutoff);
            radius_pixels             = K.fx * cam.crop_transform.fx * drop_out_radius / z;
        }
        else if (cam.camera_model_type == CameraModel::OCAM)
        {
            auto [aff, poly]          = d_render_params.OcamIntrinsics(cam.camera_index);
            thrust::tie(image_p_a, z) = ProjectPointOcam(position, normal, V, aff, poly, d_render_params.check_normal,
                                                         d_render_params.dist_cutoff);
            radius_pixels = d_render_params.depth[0].Image().w * cam.crop_transform.fx * drop_out_radius / z;
        }

        if (z == 0) return;
        ip = cam.crop_transform.normalizedToImage(image_p_a);
    }

    int texture_index = point_cloud.GetIndex(point_id);
    if (point_cloud.Size() != in_texture.sizes[1])
    {
        printf(
            "SIZES DON'T MATCH! nid: %d, idx: %d, pid: %d, pcs: %d, its: %d, index_ptr: %p, norm_ptr: %p, tex_ptr: "
            "%p\n",
            node_id, texture_index, point_id, point_cloud.Size(), in_texture.sizes[1], point_cloud.index,
            point_cloud.normal, in_texture.data);
    }
    if ((texture_index != point_id || texture_index < 0 || texture_index >= in_texture.sizes[1]) && point_id % 10 == 0)
    {
        printf("nid: %d, idx: %d, pid: %d, its: %d, pos_ptr: %p, index_ptr: %p, norm_ptr: %p, tex_ptr: %p\n", node_id,
               texture_index, point_id, in_texture.sizes[1], point_cloud.position, point_cloud.index,
               point_cloud.normal, in_texture.data);
    }
    if (texture_index != point_id || texture_index < 0 || texture_index >= in_texture.sizes[1])
    {
        texture_index               = point_id;
        point_cloud.index[point_id] = point_id;
    }
    CUDA_KERNEL_ASSERT(point_id < in_texture.sizes[1]);
    CUDA_KERNEL_ASSERT(texture_index >= 0);
    CUDA_KERNEL_ASSERT(texture_index < in_texture.sizes[1]);
    CUDA_KERNEL_ASSERT(texture_index == point_id);
    // these two were the original checks

    write_to_render_tex<num_layers>(in_texture, texture_index, ip, z, radius_pixels, batch, node_screen_size);
}

template <int num_layers, bool opt_test>
__global__ void RenderForwardMultiTotalOctree(ArrayView<OctreeNodeCuda> nodes, ArrayView<int> start_address,
                                              float* dropout_p, ReducedImageInfo cam, int batch)
{
    // get first point id
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    int point_start_id                  = grid.thread_rank();
    if (point_start_id >= start_address[nodes.size()]) return;
    // find node
    int start_id = 0;
    int end_id   = nodes.size() - 1;
    while (start_id != end_id)
    {
        int mid = (start_id + end_id) / 2;
        if (point_start_id < start_address[mid])
        {
            end_id = mid;
        }
        else if (point_start_id >= start_address[mid])
        {
            start_id = mid;
            if (start_address[mid + 1] > point_start_id)
            {
                break;
            }
            else if (start_address[mid + 1] <= point_start_id)
            {
                start_id = mid + 1;
            }
        }
    }

    __shared__ Sophus::SE3f V;
    __shared__ vec5 vK;
    __shared__ vec8 vDistortion;
    if (threadIdx.x == 0)
    {
        V           = d_render_params.Pose(cam.image_index);
        float* ptr  = &d_render_params.intrinsics(cam.camera_index, 0);
        vK          = ((vec5*)ptr)[0];
        vDistortion = ((vec8*)(ptr + 5))[0];
    }
    __syncthreads();

    CUDA_KERNEL_ASSERT(start_id < start_address.size());
    CUDA_KERNEL_ASSERT(start_id < nodes.size());

    auto K               = IntrinsicsPinholef(vK);
    auto distortion      = Distortionf(vDistortion);
    int point_id_in_node = point_start_id - start_address[start_id];

    // pass the start address at the node as offset so the correct point from that node is used
    //    RenderForwardMultiImpl<num_layers, opt_test>(nodes[start_id].point_cloud, nodes[start_id].texture, dropout_p,
    //    cam,
    //                                                 batch, start_address[start_id]);
    test_render_func<num_layers, opt_test>(nodes[start_id].point_cloud, nodes[start_id].texture, dropout_p, cam, V, K,
                                           distortion, batch, point_id_in_node, start_id, nodes[start_id].screen_size);
}

__device__ void RenderBackwardImpl(DevicePointCloud& point_cloud, StaticDeviceTensor<float, 2>& in_texture,
                                   StaticDeviceTensor<float, 2>& out_gradient_texture, vec4* out_gradient_points,
                                   float* out_gradient_points_count, float* dropout_p, ReducedImageInfo& cam, int layer,
                                   int batch, int offset = 0, float node_screen_size = 1000000)
{
    int point_id = blockIdx.x * blockDim.x + threadIdx.x - offset;
    if (point_id >= point_cloud.Size()) return;
    bool drop_out = false;
    if (d_render_params.dropout > 0)
    {
        CUDA_KERNEL_ASSERT(d_render_params.dropout == 0);
        drop_out = dropout_p[point_id] == 1;
    }



    vec2 ip;
    float z;
    float radius_pixels;

    vec3 position;
    vec3 normal;
    Sophus::SE3f V = d_render_params.Pose(cam.image_index);

    {
        vec2 image_p_a;
        float drop_out_radius;

        thrust::tie(position, normal, drop_out_radius) = point_cloud.GetPoint(point_id);

        if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
        {
            CUDA_KERNEL_ASSERT(cam.camera_model_type == CameraModel::PINHOLE_DISTORTION);
            auto [K, distortion]      = d_render_params.PinholeIntrinsics(cam.camera_index);
            thrust::tie(image_p_a, z) = ProjectPointPinhole(position, normal, V, K, distortion,
                                                            d_render_params.check_normal, d_render_params.dist_cutoff);
            radius_pixels             = K.fx * cam.crop_transform.fx * drop_out_radius / z;
        }
        else if (cam.camera_model_type == CameraModel::OCAM)
        {
            auto [aff, poly]          = d_render_params.OcamIntrinsics(cam.camera_index);
            thrust::tie(image_p_a, z) = ProjectPointOcam(position, normal, V, aff, poly, d_render_params.check_normal,
                                                         d_render_params.dist_cutoff);

            radius_pixels = d_render_params.depth[0].Image().w * cam.crop_transform.fx * drop_out_radius / z;
        }

        if (z == 0) return;
        ip = cam.crop_transform.normalizedToImage(image_p_a);
    }

    auto texture_index = point_cloud.GetIndex(point_id);
    float scale        = 1;

#pragma unroll
    for (int layer = 0; layer < max_layers; ++layer, scale *= 0.5f, radius_pixels *= 0.5f, ip *= 0.5f,
             node_screen_size /= d_render_params.screen_size_cutoff_per_layer_divisor)
    {
        if (layer < d_render_params.num_layers)
        {
            // ip            = cam.crop_transform.scale(scale).normalizedToImage(image_p_a, nullptr, nullptr);
            // radius_pixels = scale * cam.base_K.fx * cam.crop_transform.fx * drop_out_radius / z;

            if (d_render_params.drop_out_points_by_radius && radius_pixels < d_render_params.drop_out_radius_threshold)
            {
                continue;
            }
            if (d_render_params.screen_size_cutoff_per_layer && node_screen_size < d_render_params.screen_size_cutoff)
            {
                break;
            }

            ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

            // Check in image
            if (!d_render_params.depth[layer].Image().inImage2(p_imgi(1), p_imgi(0))) continue;

            float image_depth = d_render_params.depth[layer](batch, 0, p_imgi(1), p_imgi(0));
            if (z > image_depth * (d_render_params.depth_accept + 1)) break;

            auto* dst_pos_weight = &(d_render_params.weight[layer](batch, 0, p_imgi(1), p_imgi(0)));
            float w              = *dst_pos_weight;



            if (!drop_out)
            {
                // This is currently necessary because somehow the results cam.crop_transform transformation gives
                // different results here compared to the forward function even though the inputs are the same.
                if (w == 0) continue;

                float iw = 1.f / w;
                CUDA_DEBUG_ASSERT(w > 0);

                for (int ci = 0; ci < out_gradient_texture.sizes[0]; ++ci)
                {
                    float g = iw * d_backward_params.in_gradient_image[layer](batch, ci, p_imgi.y(), p_imgi.x());
                    CUDA_KERNEL_ASSERT(isfinite(g));
                    // g = clamp(g * 100, -10, 10);
                    CUDA_KERNEL_ASSERT(texture_index < out_gradient_texture.sizes[1]);

                    atomicAdd(&out_gradient_texture(ci, texture_index), g);
                }
            }

            bool point_grad =
                (d_render_params.ghost_gradients && drop_out) | (!d_render_params.ghost_gradients && !drop_out);
            if (point_grad && d_render_params.depth[layer].Image().distanceFromEdge(p_imgi.y(), p_imgi.x()) > 2)
            {
                // We have the following pixel constellation were p is the pixel of the current point and px0, px1,...
                // are the left, right, bottom and top neighbors.
                //
                //        py1
                //         |
                //   px0 - p - px1
                //         |
                //        py0
                //
                // The output neural image of the render operation is I.
                // The intensity of a pixel in I is for example I(px1). The texture of a point is T(p). The background
                // color is B(p). We now compute the gradient of p w.r.t. I.
                //
                // If the point moves from p to px1 and I(px1) was previously the background color
                // then I(px1) is now colored by the texture of p. The new value NV of px1 is then:
                //   NV(px1) = T(p)
                //
                // The change of I at px1 is then:
                // Motion p -> px1 (positive X):
                //   dI(x)/dp|x=px1 = NV(px1) - I(px1)
                //
                // There is a special case that if I(px1) is already colored by one or more points which have a similar
                // z-value then the point is blended into the neighbors instead of overriding them. This change is then
                // defined using the weight at that pixel W(p).
                //
                // New value if p -> px1:
                //   NV(px1) = W(px1)/(W(px1)+1)*I(px1)+1/(W(px1)+1)*T(p)
                // The gradient is therefore:
                //   dI(x)/dp|x=px1 = NV(px1) - I(px1)
                //

                ivec2 px0 = p_imgi + ivec2(-1, 0);
                ivec2 px1 = p_imgi + ivec2(1, 0);
                ivec2 py0 = p_imgi + ivec2(0, -1);
                ivec2 py1 = p_imgi + ivec2(0, 1);

                float iw = 1.f / (w + 1);

                float dR_dpx = 0;
                float dR_dpy = 0;

                auto sample_grad = [&](int ci, ivec2 p) -> float
                { return d_backward_params.in_gradient_image[layer](batch, ci, p.y(), p.x()); };
                auto sample_forward = [&](int ci, ivec2 p) -> float
                { return d_forward_params.neural_out[layer](batch, ci, p.y(), p.x()); };
                auto sample_tex = [&](int ci, int uv) -> float { return in_texture(ci, uv); };

                auto compute_dR_dp_at_x = [&](ivec2 x, int ci, float W_x, float D_x, float T_p) -> float
                {
                    auto I_x = sample_forward(ci, x);
                    auto G_x = sample_grad(ci, x);

                    if (d_render_params.test_backward_mode == 4)
                    {
                        float dI_dp_at_x;
                        if (W_x == 0 || z * (d_render_params.depth_accept + 1) < D_x)
                        {
                            // Full override
                            dI_dp_at_x = T_p - I_x;
                        }
                        else if (z > D_x * (d_render_params.depth_accept + 1))
                        {
                            // Discard
                            dI_dp_at_x = 0;
                            //                             dI_dp_at_x = T_p - I_x;
                        }
                        else
                        {
                            // Blend
                            dI_dp_at_x = (W_x / (W_x + 1) * I_x + 1 / (W_x + 1) * T_p - I_x);
                            //                            dI_dp_at_x = T_p - I_x;
                        }

                        float dR_dp_at_x = dI_dp_at_x * G_x;
                        return dR_dp_at_x;
                    }
                    else
                    {
                        float dI_dp_at_x = T_p - I_x;

                        float dR_dp_at_x = dI_dp_at_x * G_x;
                        return dR_dp_at_x;
                    }
                };

                float W_px0 = d_render_params.weight[layer](batch, 0, px0(1), px0(0));
                float W_px1 = d_render_params.weight[layer](batch, 0, px1(1), px1(0));
                float W_py0 = d_render_params.weight[layer](batch, 0, py0(1), py0(0));
                float W_py1 = d_render_params.weight[layer](batch, 0, py1(1), py1(0));

                float D_px0 = d_render_params.depth[layer](batch, 0, px0(1), px0(0));
                float D_px1 = d_render_params.depth[layer](batch, 0, px1(1), px1(0));
                float D_py0 = d_render_params.depth[layer](batch, 0, py0(1), py0(0));
                float D_py1 = d_render_params.depth[layer](batch, 0, py1(1), py1(0));

                int texture_channels = out_gradient_texture.sizes[0];

#pragma unroll
                for (int ci = 0; ci < texture_channels; ++ci)
                {
                    auto g = sample_grad(ci, p_imgi);

                    auto T_p = sample_tex(ci, texture_index);

                    // The spatial derivatives at the neighboring points.
                    float dI_dp_at_px0 = 0;  //-(T_p - I_px0);
                    float dI_dp_at_px1 = 0;  // T_p - I_px1;
                    float dI_dp_at_py0 = 0;  //-(T_p - I_py0);
                    float dI_dp_at_py1 = 0;  // T_p - I_py1;

                    dI_dp_at_px0 = -compute_dR_dp_at_x(px0, ci, W_px0, D_px0, T_p);
                    dI_dp_at_px1 = compute_dR_dp_at_x(px1, ci, W_px1, D_px1, T_p);
                    dI_dp_at_py0 = -compute_dR_dp_at_x(py0, ci, W_py0, D_py0, T_p);
                    dI_dp_at_py1 = compute_dR_dp_at_x(py1, ci, W_py1, D_py1, T_p);

                    // Average between forward and backward diff. to get symmetric central diff.
                    dR_dpx += 0.5f * (dI_dp_at_px0 + dI_dp_at_px1);
                    dR_dpy += 0.5f * (dI_dp_at_py0 + dI_dp_at_py1);
                }

                vec2 dR_dp = vec2(dR_dpx, dR_dpy) / float(texture_channels);


                float grad_scale    = 1.f;
                auto cam2           = cam;
                cam2.crop_transform = cam.crop_transform.scale(scale * grad_scale);


                if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
                {
                    auto [K, distortion] = d_render_params.PinholeIntrinsics(cam.camera_index);
                    auto [g_point, g_pose, g_k, g_dis] =
                        ProjectPointPinholeBackward(position, normal, dR_dp, V, K, cam2.crop_transform, distortion,
                                                    d_render_params.check_normal, d_render_params.dist_cutoff);

                    if (out_gradient_points)
                    {
                        for (int k = 0; k < g_point.rows(); ++k)
                        {
                            atomicAdd(&out_gradient_points[point_id][k], g_point(k));
                        }
                        atomicAdd(&out_gradient_points_count[point_id], 1);
                    }

                    if (d_backward_params.out_gradient_pose)
                    {
                        // Extrinsics
                        for (int k = 0; k < g_pose.rows(); ++k)
                        {
                            atomicAdd(&d_backward_params.out_gradient_pose[cam.image_index][k], g_pose(k));
                        }
                        atomicAdd(&d_backward_params.out_gradient_pose_count[cam.image_index], 1);
                    }

                    if (d_backward_params.out_gradient_intrinsics_count)
                    {
                        float k_factor = d_render_params.K_gradient_factor;
                        // Intrinsics
                        // g_k(2) *= 0.5;
                        // g_k(3) *= 0.5;

                        // sheer
                        g_k(4) *= 0.1f;
                        g_k(4) *= 0;  // remove sheer (so that we can use it in colmap)
                        for (int k = 0; k < 5; ++k)
                        {
                            atomicAdd(&d_backward_params.out_gradient_intrinsics(cam.camera_index, k),
                                      k_factor * g_k(k));
                        }

                        float distortion_factor = d_render_params.distortion_gradient_factor;

                        // k3
                        g_dis(2) *= 0.25f;

                        // k4 - 6
                        g_dis(3) *= 0.1f;
                        g_dis(4) *= 0.1f;
                        g_dis(5) *= 0.1f;

                        // tangential distortion
                        g_dis(6) *= 0.1f;
                        g_dis(7) *= 0.1f;
                        for (int k = 0; k < 8; ++k)
                        {
                            atomicAdd(&d_backward_params.out_gradient_intrinsics(cam.camera_index, k + 5),
                                      distortion_factor * g_dis(k));
                        }
                        // Note we add a value less than 1 to increase float precision
                        float factor = 1.f / 1024.f;
                        atomicAdd(&d_backward_params.out_gradient_intrinsics_count[cam.camera_index], factor);
                    }
                }
                else if (cam.camera_model_type == CameraModel::OCAM)
                {
                    auto [aff, poly] = d_render_params.OcamIntrinsics(cam.camera_index);
                    auto [g_point, g_pose, g_affine] =
                        ProjectPointOcamBackward(position, normal, dR_dp, V, cam2.crop_transform, aff, poly,
                                                 d_render_params.check_normal, d_render_params.dist_cutoff);

                    if (out_gradient_points)
                    {
                        // Points
                        for (int k = 0; k < g_point.rows(); ++k)
                        {
                            atomicAdd(&out_gradient_points[point_id][k], g_point(k));
                        }
                        atomicAdd(&out_gradient_points_count[point_id], 1);
                    }

                    if (d_backward_params.out_gradient_pose)
                    {
                        // Extrinsics
                        for (int k = 0; k < g_pose.rows(); ++k)
                        {
                            atomicAdd(&d_backward_params.out_gradient_pose[cam.image_index][k], g_pose(k));
                        }
                        atomicAdd(&d_backward_params.out_gradient_pose_count[cam.image_index], 1);
                    }

                    if (d_backward_params.out_gradient_intrinsics_count)
                    {
                        // Intrinsics
                        for (int k = 0; k < 5; ++k)
                        {
                            atomicAdd(&d_backward_params.out_gradient_intrinsics(cam.camera_index, k), g_affine(k));
                        }
                        atomicAdd(&d_backward_params.out_gradient_intrinsics_count[cam.camera_index], 1);
                    }
                }
            }
        }
    }
}

__global__ void RenderBackward(DevicePointCloud point_cloud, float* dropout_p, ReducedImageInfo cam, int layer,
                               int batch)
{
    RenderBackwardImpl(point_cloud, d_render_params.in_texture, d_backward_params.out_gradient_texture,
                       d_backward_params.out_gradient_points, d_backward_params.out_gradient_points_count, dropout_p,
                       cam, layer, batch);
}

__global__ void RenderBackwardOctree(ArrayView<OctreeNodeCuda> nodes, int node_id,
                                     ArrayView<StaticDeviceTensor<float, 2>> out_gradient_textures,
                                     ArrayView<vec4*> out_gradient_points, ArrayView<float*> out_gradient_points_count,
                                     float* dropout_p, ReducedImageInfo cam, int layer, int batch)
{
    RenderBackwardImpl(nodes[node_id].point_cloud, nodes[node_id].texture, out_gradient_textures[node_id],
                       out_gradient_points[node_id], out_gradient_points_count[node_id], dropout_p, cam, layer, batch,
                       0);
}

__global__ void RenderBackwardTotalOctree(ArrayView<OctreeNodeCuda> nodes, ArrayView<int> start_address,
                                          ArrayView<StaticDeviceTensor<float, 2>> out_gradient_textures,
                                          ArrayView<vec4*> out_gradient_points,
                                          ArrayView<float*> out_gradient_points_count, float* dropout_p,
                                          ReducedImageInfo cam, int layer, int batch)
{
    // get first point id
    //    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    int point_start_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_start_id >= start_address[nodes.size()]) return;
    // find node
    int start_id = 0;
    int end_id   = nodes.size() - 1;
    while (start_id < end_id)
    {
        int mid = (start_id + end_id) / 2;
        if (point_start_id < start_address[mid])
        {
            end_id = mid;
        }
        else if (point_start_id >= start_address[mid])
        {
            start_id = mid;
            if (start_address[mid + 1] > point_start_id)
            {
                break;
            }
            else if (start_address[mid + 1] <= point_start_id)
            {
                start_id = mid + 1;
            }
        }
    }

    int offset = start_address[start_id];

    RenderBackwardImpl(nodes[start_id].point_cloud, nodes[start_id].texture, out_gradient_textures[start_id],
                       out_gradient_points[start_id], out_gradient_points_count[start_id], dropout_p, cam, layer, batch,
                       offset, nodes[start_id].screen_size);
}
__device__ float my_clamp(float v, float mi, float ma)
{
    return min(max(v, mi), ma);
}

// TODO: clipped color should maybe skip pixels that are the background color? (so where the weight == 0)
__device__ float clamp_to_color_box(int ci, int yi, int xi, StaticDeviceTensor<float, 3> out_neural_image, float color,
                                    int radius = 1)
{
    float min_col = 1e10;
    float max_col = -1e10;

    int max_y = out_neural_image.sizes[1] - 1;
    int max_x = out_neural_image.sizes[2] - 1;
    for (int y = max(0, yi - radius); y <= min(yi + radius, max_y); ++y)
    {
        for (int x = max(0, xi - radius); x <= min(xi + radius, max_x); ++x)
        {
            float col = out_neural_image(ci, y, x);
            min_col   = min(min_col, col);
            max_col   = max(max_col, col);
        }
    }
    return my_clamp(color, min_col, max_col);
}

__device__ float clamp_to_color_box(int batch, int ci, int yi, int xi, StaticDeviceTensor<float, 4> out_neural_image,
                                    float color, int radius = 1)
{
    float min_col = 1e10;
    float max_col = -1e10;

    int max_y = out_neural_image.Image().height - 1;
    int max_x = out_neural_image.Image().width - 1;
    for (int y = max(0, yi - radius); y <= min(yi + radius, max_y); ++y)
    {
        for (int x = max(0, xi - radius); x <= min(xi + radius, max_x); ++x)
        {
            float col = out_neural_image(batch, ci, y, x);
            min_col   = min(min_col, col);
            max_col   = max(max_col, col);
        }
    }
    float clamped = my_clamp(color, min_col, max_col);
    if (!is_close(clamped, color))
    {
        //        printf("color: %.4f, clamped: %.4f, min_col: %.4f, max_col: %.4f, max_x: %4d, max_y: %4d\n", color,
        //        clamped,
        //               min_col, max_col, max_x, max_y);
    }
    return clamped;
}
__global__ void TAA_before_combine(ImageView<float> weight, StaticDeviceTensor<float, 3> out_neural_image,
                                   StaticDeviceTensor<float, 3> last_neural_image, float mix_factor = 0.5)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;

    auto& w               = weight(gy, gx);
    auto texture_channels = out_neural_image.sizes[0];

    // only use pixel if the last color in that pixel was not empty
    bool last_was_empty = true;
    for (int ci = 0; ci < texture_channels; ++ci)
    {
        last_was_empty = last_was_empty && last_neural_image(ci, gy, gx) == 0;
    }

    if (last_was_empty) return;

    // else write the colors of the last image into the current image, weighted with a mix factor
    for (int ci = 0; ci < texture_channels; ++ci)
    {
        out_neural_image(ci, gy, gx) += last_neural_image(ci, gy, gx) * mix_factor;
    }
    w += mix_factor;
}

__global__ void TAA_after_combine(ImageView<float> weight, StaticDeviceTensor<float, 3> out_neural_image,
                                  StaticDeviceTensor<float, 3> last_neural_image, float* background_color,
                                  float mix_factor = 0.5)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;

    auto& w               = weight(gy, gx);
    auto texture_channels = out_neural_image.sizes[0];

    // only use pixel if the last color in that pixel was not the background color
    bool last_was_background = true;
    for (int ci = 0; ci < texture_channels; ++ci)
    {
        last_was_background = last_was_background && abs(last_neural_image(ci, gy, gx) - background_color[ci]) < 1e-2;
    }

    if (last_was_background) return;

    if (w == 0)
    {
        for (int ci = 0; ci < texture_channels; ++ci)
        {
            out_neural_image(ci, gy, gx) = last_neural_image(ci, gy, gx) * (1 - mix_factor);
        }
        return;
    }
    // else write the colors of the last image into the current image, weighted with a mix factor
    for (int ci = 0; ci < texture_channels; ++ci)
    {
        float clamped_color = clamp_to_color_box(ci, gy, gx, out_neural_image, last_neural_image(ci, gy, gx), 1);
        //        out_neural_image(ci, gy, gx) = (out_neural_image(ci, gy, gx) + clamped_color * mix_factor) / (1 +
        //        mix_factor);
        out_neural_image(ci, gy, gx) = (out_neural_image(ci, gy, gx) * mix_factor + clamped_color * (1 - mix_factor));
    }
}

template <int num_layers>
__global__ void TAA_reproj_forward(ImageView<float> weight, StaticDeviceTensor<float, 3> last_neural_image,
                                   StaticDeviceTensor<float, 3> last_depth,
                                   ArrayView<StaticDeviceTensor<float, 4>> tmp_neural_image, float* background_color,
                                   ReducedImageInfo cam, ReducedImageInfo last_cam, float mix_factor = 0.5,
                                   int batch = 0, int source_layer = 0)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= last_neural_image.sizes[2] || gy >= last_neural_image.sizes[1]) return;

    vec2 ip;
    float z;

    vec3 position;
    vec3 normal = vec3(0, 0, -1);
    vec2 image_p_a;
    vec2 uip;
    vec2 cip;
    float drop_out_radius;



    // Todo: unproject depth with last camera (maybe write the cam to image_index = 1 or something like that)
    Sophus::SE3f last_V = d_render_params.Pose(last_cam.image_index);

    float last_d = last_depth(0, gy, gx);
    if (last_d > 99999 || last_d < 1e-6)
    {
        return;
    }

    ip = vec2(gx, gy);  // + vec2(0.5, 0.5); <- this is apparently a bad idea because the position is rounded to the
                        // nearest integer so the integer positions *are* the centers of the pixel
    int scale_factor = 1 << source_layer;
    ip *= scale_factor;
    if (last_cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
    {
        auto [last_K, last_distortion] = d_render_params.PinholeIntrinsics(last_cam.camera_index);
        position = UnprojectPointPinhole(ip, last_d, last_cam.crop_transform, last_V, last_K, last_distortion);

        // debug
        //        if (gx % 700 == 0 && gy % 700 == 0)
        //        {
        //            thrust::tie(image_p_a, z) = ProjectPointPinhole(position, normal, last_V, last_K, last_distortion,
        //            false,
        //                                                            d_render_params.dist_cutoff);
        //            printf(
        //                "ip = (%f, %f), image_p_a = (%f, %f), ld = %f, z = %f\n"
        //                "last_K = (%f, %f, %f, %f, %f), last_distortion = (%f, %f, %f, %f, %f, %f, %f, %f)\n",
        //                ip.x(), ip.y(), image_p_a.x(), image_p_a.y(), last_d, z, last_K.fx, last_K.fy, last_K.cx,
        //                last_K.cy, last_K.s, last_distortion.k1, last_distortion.k2, last_distortion.k3,
        //                last_distortion.k4, last_distortion.k5, last_distortion.k6, last_distortion.p1,
        //                last_distortion.p2);
        //        }
    }
    else if (last_cam.camera_model_type == CameraModel::OCAM)
    {
        auto [aff, poly] = d_render_params.OcamIntrinsics(cam.camera_index);
        position         = UnprojectOCam(ip, last_d, aff, poly);
        // todo: do we need last_V?
    }

    Sophus::SE3f V = d_render_params.Pose(cam.image_index);

    if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
    {
        auto [K, distortion] = d_render_params.PinholeIntrinsics(cam.camera_index);
        thrust::tie(image_p_a, z) =
            ProjectPointPinhole(position, normal, V, K, distortion, false, d_render_params.dist_cutoff);
    }
    else if (cam.camera_model_type == CameraModel::OCAM)
    {
        auto [aff, poly] = d_render_params.OcamIntrinsics(cam.camera_index);
        thrust::tie(image_p_a, z) =
            ProjectPointOcam(position, normal, V, aff, poly, d_render_params.check_normal, d_render_params.dist_cutoff);
    }

    if (z == 0) return;
    // why is this here and why does it create an issue for taa but not for normal rendering?
    // Answer: this is usually to project the points into an image if the render scale is set to something other than 1.
    // But we don't need it here because we only project the pixels that are on the screen into the other frame, so we
    // don't have to scale anything. In future we will have to use it because i think the different layers might have a
    // different crop transform? Or at least we should set a different crop transform for the layers because then we can
    // use every layer in every other layer.
    ip = cam.crop_transform.normalizedToImage(image_p_a);


    auto texture_channels = d_forward_params.neural_out[0].sizes[1];

    int mix_inverse      = ceil(1 / max(mix_factor, 0.05));
    int taa_amount       = mix_inverse - 1;
    float new_mix_factor = 1.0 / mix_inverse;

#pragma unroll
    for (int layer = 0; layer < num_layers; ++layer, ip *= 0.5f)
    {
        //        if (layer != source_layer) continue;

        ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

        // Check in image
        if (!d_render_params.depth[layer].Image().inImage2(p_imgi(1), p_imgi(0))) continue;


        float image_depth = d_render_params.depth[layer](batch, 0, p_imgi(1), p_imgi(0));
        if (z > image_depth * (d_render_params.depth_accept + 1)) continue;

        for (int ci = 0; ci < texture_channels; ++ci)
        {
            float t             = last_neural_image(ci, gy, gx);
            float clamped_color = clamp_to_color_box(batch, ci, p_imgi(1), p_imgi(0), tmp_neural_image[layer], t, 1);
            // clamped_color       = t;
            atomicAdd(&d_forward_params.neural_out[layer](batch, ci, p_imgi(1), p_imgi(0)), clamped_color * taa_amount);
        }

        auto* dst_pos_weight = &(d_render_params.weight[layer](batch, 0, p_imgi(1), p_imgi(0)));
        atomicAdd(dst_pos_weight, taa_amount);
    }
}

template <int num_layers>
__global__ void TAA_reproj_backward(ImageView<float> weight, StaticDeviceTensor<float, 3> last_neural_image,
                                    StaticDeviceTensor<float, 3> last_depth,
                                    ArrayView<StaticDeviceTensor<float, 4>> tmp_neural_image, float* background_color,
                                    ReducedImageInfo cam, ReducedImageInfo last_cam, float mix_factor = 0.5,
                                    int batch = 0, int source_layer = 0)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= last_neural_image.sizes[2] || gy >= last_neural_image.sizes[1]) return;

    vec2 ip;
    float z;

    vec3 position;
    vec3 normal = vec3(0, 0, -1);
    vec2 image_p_a;
    vec2 uip;
    vec2 cip;
    float drop_out_radius;



    // Todo: unproject depth with last camera (maybe write the cam to image_index = 1 or something like that)
    Sophus::SE3f last_V = d_render_params.Pose(last_cam.image_index);
    Sophus::SE3f V      = d_render_params.Pose(cam.image_index);

    float image_depth = d_render_params.depth[source_layer](batch, 0, gy, gx);

    if (image_depth > 99999 || image_depth < 1e-6)
    {
        return;
    }

    ip = vec2(gx, gy);
    //    int scale_factor = 1 << source_layer;
    //    ip *= scale_factor;
    if (last_cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
    {
        auto [last_K, last_distortion] = d_render_params.PinholeIntrinsics(last_cam.camera_index);
        auto [K, distortion]           = d_render_params.PinholeIntrinsics(cam.camera_index);

        position = UnprojectPointPinhole(ip, image_depth, cam.crop_transform, V, K, distortion);

        thrust::tie(image_p_a, z) =
            ProjectPointPinhole(position, normal, last_V, last_K, last_distortion, false, d_render_params.dist_cutoff);
    }
    else if (last_cam.camera_model_type == CameraModel::OCAM)
    {
        auto [last_aff, last_poly] = d_render_params.OcamIntrinsics(last_cam.camera_index);
        auto [aff, poly]           = d_render_params.OcamIntrinsics(cam.camera_index);

        position = UnprojectOCam(ip, image_depth, aff, poly);

        thrust::tie(image_p_a, z) = ProjectPointOcam(position, normal, last_V, last_aff, last_poly,
                                                     d_render_params.check_normal, d_render_params.dist_cutoff);
    }

    if (z == 0) return;

    ip = last_cam.crop_transform.normalizedToImage(image_p_a);


    auto texture_channels = d_forward_params.neural_out[0].sizes[1];

    int mix_inverse      = ceil(1 / max(mix_factor, 0.05));
    int taa_amount       = mix_inverse - 1;
    float new_mix_factor = 1.0 / mix_inverse;

    ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

    // Check in image
    if (!d_render_params.depth[source_layer].Image().inImage2(p_imgi(1), p_imgi(0))) return;

    float last_d = last_depth(0, p_imgi(1), p_imgi(0));
    if (last_d > 99999 || last_d < 1e-6)
    {
        return;
    }

    if (z > last_d * (d_render_params.depth_accept + 1)) return;

    for (int ci = 0; ci < texture_channels; ++ci)
    {
        float t             = last_neural_image(ci, p_imgi(1), p_imgi(0));
        float clamped_color = clamp_to_color_box(batch, ci, gy, gx, tmp_neural_image[source_layer], t, 1);
        auto& col           = d_forward_params.neural_out[source_layer](batch, ci, gy, gx);
        col                 = col * mix_factor + clamped_color * (1 - mix_factor);
    }
}

__global__ void TAA_reproj_color_backward(ImageView<float> weight, StaticDeviceTensor<float, 4> last_color_image,
                                          StaticDeviceTensor<float, 3> last_depth,
                                          StaticDeviceTensor<float, 3> curr_depth,
                                          StaticDeviceTensor<float, 4> tmp_color_image,
                                          StaticDeviceTensor<float, 4> out_color_image, ReducedImageInfo cam,
                                          ReducedImageInfo last_cam, float mix_factor = 0.5, int batch = 0,
                                          bool clamp_color = true, int clamp_radius = 2)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= last_color_image.Image().width || gy >= last_color_image.Image().height) return;

    vec2 ip;
    float z;

    vec3 position;
    vec3 normal = vec3(0, 0, -1);
    vec2 image_p_a;
    vec2 uip;
    vec2 cip;
    float drop_out_radius;



    // Todo: unproject depth with last camera (maybe write the cam to image_index = 1 or something like that)
    Sophus::SE3f last_V = d_render_params.Pose(last_cam.image_index);
    Sophus::SE3f V      = d_render_params.Pose(cam.image_index);

    float image_depth = curr_depth(0, gy, gx);

    if (image_depth > 99999 || image_depth < 1e-6)
    {
        return;
    }

    ip = vec2(gx, gy);
    //    int scale_factor = 1 << source_layer;
    //    ip *= scale_factor;
    if (last_cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
    {
        auto [last_K, last_distortion] = d_render_params.PinholeIntrinsics(last_cam.camera_index);
        auto [K, distortion]           = d_render_params.PinholeIntrinsics(cam.camera_index);

        position = UnprojectPointPinhole(ip, image_depth, cam.crop_transform, V, K, distortion);

        thrust::tie(image_p_a, z) =
            ProjectPointPinhole(position, normal, last_V, last_K, last_distortion, false, d_render_params.dist_cutoff);
    }
    else if (last_cam.camera_model_type == CameraModel::OCAM)
    {
        auto [last_aff, last_poly] = d_render_params.OcamIntrinsics(last_cam.camera_index);
        auto [aff, poly]           = d_render_params.OcamIntrinsics(cam.camera_index);

        position = UnprojectOCam(ip, image_depth, aff, poly);

        thrust::tie(image_p_a, z) = ProjectPointOcam(position, normal, last_V, last_aff, last_poly,
                                                     d_render_params.check_normal, d_render_params.dist_cutoff);
    }

    if (z == 0) return;

    ip = last_cam.crop_transform.normalizedToImage(image_p_a);


    int mix_inverse      = ceil(1 / max(mix_factor, 0.05));
    int taa_amount       = mix_inverse - 1;
    float new_mix_factor = 1.0 / mix_inverse;

    ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

    // Check in image
    if (!curr_depth.Image().inImage2(p_imgi(1), p_imgi(0))) return;

    float last_d = last_depth(0, p_imgi(1), p_imgi(0));
    // todo: is this check necessary?
    //    if (last_d > 99999 || last_d < 1e-6)
    //    {
    //        return;
    //    }

    //    if (z > last_d * (d_render_params.depth_accept + 1)) return;

    for (int ci = 0; ci < 3; ++ci)
    {
        float t             = last_color_image(batch, ci, p_imgi(1), p_imgi(0));
        float clamped_color = t;
        if (clamp_color)
        {
            clamped_color = clamp_to_color_box(batch, ci, gy, gx, tmp_color_image, t, clamp_radius);
        }
        auto& col = out_color_image(batch, ci, gy, gx);
        col       = col * mix_factor + clamped_color * (1 - mix_factor);
    }
}

__global__ void TAAWeightDivide(ImageView<float> weight, StaticDeviceTensor<float, 3> out_neural_image)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;

    auto cou              = weight(gy, gx);
    auto texture_channels = out_neural_image.sizes[0];

    if (cou == 0)
    {
        return;
    }
    else
    {
        // divide by weight
        for (int ci = 0; ci < texture_channels; ++ci)
        {
            out_neural_image(ci, gy, gx) /= cou;
        }
    }
}

template <typename IndexType>
__global__ void CombineAndFill(float* background_color, ImageView<float> weight,
                               StaticDeviceTensor<float, 3> out_neural_image)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;

    auto cou              = weight(gy, gx);
    auto texture_channels = out_neural_image.sizes[0];

    if (cou == 0)
    {
        // copy background into output
        for (int ci = 0; ci < texture_channels; ++ci)
        {
            out_neural_image(ci, gy, gx) = background_color[ci];
        }
    }
    else
    {
        // divide by weight
        for (int ci = 0; ci < texture_channels; ++ci)
        {
            out_neural_image(ci, gy, gx) /= cou;
        }
    }
    //     todo: mayve this should only happen in the else case above
    //    weight(gy, gx) = 1;
}

__global__ void FillDepth(float fill_value, ImageView<float> weight, StaticDeviceTensor<float, 3> out_depth)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;

    //    d_render_params.depth[layer];

    auto cou = weight(gy, gx);

    if (cou == 0)
    {
        // copy background into output
        out_depth(0, gy, gx) = fill_value;
    }
}


template <int num_layers>
__global__ void FillDepthLayer(int batch, int layer, ImageView<float> weight,
                               ArrayView<StaticDeviceTensor<float, 3>> depth_textures, int combine_num_layers)
{
    if (layer >= num_layers - 1) return;

    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;

    //    if (gx == 0 && gy == 0)
    //    {
    //        printf("dt0: %p, dt1: %p\n", depth_textures[0].data, depth_textures[1].data);
    //        return;
    //    }
    //    return;
    if (gx == 0 || gy == 0 || gx == weight.width - 1 || gy == weight.height - 1)
    {
        // we should probably just fill the values in the holes if we have holes at the edge
        return;
    }

    float d = depth_textures[layer](0, gy, gx);

    float cou            = weight(gy, gx);
    float rendered_depth = d_render_params.depth[layer](batch, 0, gy, gx);
    cou                  = rendered_depth == DEPTH_FILL_VALUE ? 0 : 1;

    //    if (cou == 0) d = DEPTH_FILL_VALUE;



    int down_scale_factor          = 2;
    float cov                      = 0;
    float top_level_bilinear_depth = 0;
    for (int i = layer + 1; i <= layer + combine_num_layers && i < num_layers; ++i)
    {
        int offset = down_scale_factor / 2;
        if (gx < offset || gy < offset || gx > weight.width - 1 - offset || gy > weight.height - 1 - offset)
        {
            // we should probably just fill the values in the holes if we have holes at the edge

            down_scale_factor *= 2;
            continue;
        }
        ivec2 coord = ivec2((gx - offset) / down_scale_factor, (gy - offset) / down_scale_factor);
        //  0------1
        //  |      |
        //  |      |
        //  2------3
        ivec2 c0 = coord;
        ivec2 c1 = coord + ivec2(1, 0);
        ivec2 c2 = coord + ivec2(0, 1);
        ivec2 c3 = coord + ivec2(1, 1);
        // this happens if something is wrong OR if the higher-resolution image had an odd number of pixels in w or h
        // (in this case it is not a wrong calculation)
        if (c0.x() < 0 || c0.y() < 0 || c3.x() >= depth_textures[i].Image().width ||
            c3.y() >= depth_textures[i].Image().height)
        {
            if (c3.x() != depth_textures[i].Image().width && c3.y() != depth_textures[i].Image().height)
            {
                printf("Out of bounds! c0: (%d, %d), c3: (%d, %d), g: (%d, %d), wh: (%d, %d), dsf: %d\n", c0.x(),
                       c0.y(), c3.x(), c3.y(), gx, gy, depth_textures[i].Image().width,
                       depth_textures[i].Image().height, down_scale_factor);
            }
            return;
        }

        float d0 = depth_textures[i](0, c0.y(), c0.x());
        float d1 = depth_textures[i](0, c1.y(), c1.x());
        float d2 = depth_textures[i](0, c2.y(), c2.x());
        float d3 = depth_textures[i](0, c3.y(), c3.x());

        // NOTE: this crashed for some reason, but now it seems to work...
        // DESCRIPTION: it basically fills holes better but also extends the edges of objects (which should not be a
        // problem for inside-out scenes)
        if (d_render_params.depth[i](batch, 0, c0.y(), c0.x()) == DEPTH_FILL_VALUE)
        {
            d0 = min(min(d1, d2), d3);
        }
        if (d_render_params.depth[i](batch, 0, c1.y(), c1.x()) == DEPTH_FILL_VALUE)
        {
            d1 = min(min(d0, d2), d3);
        }
        if (d_render_params.depth[i](batch, 0, c2.y(), c2.x()) == DEPTH_FILL_VALUE)
        {
            d2 = min(min(d1, d0), d3);
        }
        if (d_render_params.depth[i](batch, 0, c3.y(), c3.x()) == DEPTH_FILL_VALUE)
        {
            d3 = min(min(d1, d2), d0);
        }

        //        float d0 = below_depth(batch, 0, gy, gx);
        //        float d1 = below_depth(batch, 0, gy, gx);
        //        float d2 = below_depth(batch, 0, gy, gx);
        //        float d3 = below_depth(batch, 0, gy, gx);

        //        depth_tex(0, gy, gx) = 0;
        //        return;

        int cov0 = d0 < d;
        int cov1 = d1 < d;
        int cov2 = d2 < d;
        int cov3 = d3 < d;
        //        if (cov0 >0 || cov1 >0 || cov2  >0|| cov3 >0)
        //        {
        //            printf("covs: %d %d %d %d\n", cov0, cov1, cov2, cov3);
        //        }

        //                return;
        vec2 location_in_block =
            vec2((gx - offset) % down_scale_factor + 0.5f, (gy - offset) % down_scale_factor + 0.5f);

        // original:
        //        float w0 = (down_scale_factor - location_in_block.x()) / down_scale_factor * cov0 +
        //        location_in_block.x() / down_scale_factor * cov1;
        // theoretically optimized because we could precalculate stuff:
        //        float w0 =
        //            (1 - location_in_block.x() / down_scale_factor) * cov0 + location_in_block.x() / down_scale_factor
        //            * cov1;
        //        float w1 =
        //            (1 - location_in_block.x() / down_scale_factor) * cov2 + location_in_block.x() / down_scale_factor
        //            * cov3;
        //
        //        float w = (1 - location_in_block.y() / down_scale_factor) * w0 + location_in_block.y() /
        //        down_scale_factor * w1;

        // optimized and can be used for both depth and coverage
        mat2 cm;
        cm(0, 0)     = cov0;
        cm(1, 0)     = cov1;
        cm(0, 1)     = cov2;
        cm(1, 1)     = cov3;
        float fac    = 1.0f / (down_scale_factor * down_scale_factor);
        vec2 x_dists = vec2(down_scale_factor - location_in_block.x(), location_in_block.x());
        vec2 y_dists = vec2(down_scale_factor - location_in_block.y(), location_in_block.y());
        float ww     = fac * dot(x_dists, cm * y_dists);

        if (i == layer + 1)
        {
            mat2 dm;
            dm(0, 0)                 = d0;
            dm(1, 0)                 = d1;
            dm(0, 1)                 = d2;
            dm(1, 1)                 = d3;
            top_level_bilinear_depth = fac * dot(x_dists, dm * y_dists);
        }

        //        if (w != ww)
        //        {
        //            printf("w and ww are different: %f, %f\n", w, ww);  // turns out: they are the same
        //        }

        cov += ww;


        down_scale_factor *= 2;
    }
    cov     = min(cov, 1.0f);
    float w = 1 - cov;


    if (cou == 0) w = 0;
    float res_depth                  = w * d + (1 - w) * top_level_bilinear_depth;
    depth_textures[layer](0, gy, gx) = res_depth;
}

__global__ void CopyDepthLayer(int batch, int layer, ImageView<float> weight,
                               ArrayView<StaticDeviceTensor<float, 3>> depth_textures, float epsilon_push_back,
                               float depth_accept_influence_factor)
{
    const int gx = blockIdx.x * blockDim.x + threadIdx.x;
    const int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;


    float d_filled = depth_textures[layer](0, gy, gx);
    if (gx < weight.width - 1 && gy < weight.height - 1 && gx > 0 && gy > 0)
    {
        float d_filled_1 = depth_textures[layer](0, gy + 1, gx);
        float d_filled_2 = depth_textures[layer](0, gy, gx + 1);
        float d_filled_3 = depth_textures[layer](0, gy - 1, gx);
        float d_filled_4 = depth_textures[layer](0, gy, gx - 1);
        d_filled         = max(d_filled, max(d_filled_1, max(d_filled_2, max(d_filled_3, d_filled_4))));
    };

    float d_original = d_render_params.depth[layer](batch, 0, gy, gx);

    d_filled = d_filled * (d_render_params.depth_accept * depth_accept_influence_factor + 1);

    d_render_params.depth[layer](batch, 0, gy, gx) = min(d_filled + epsilon_push_back, d_original);
}


__global__ void DebugWeightToColor(ImageView<float> weight, StaticDeviceTensor<float, 3> out_neural_image,
                                   float debug_max_weight)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= weight.width || gy >= weight.height) return;

    auto cou = weight(gy, gx);
    CUDA_DEBUG_ASSERT(out_neural_image.sizes[0] == 4);

    if (cou == 0)
    {
        // copy background into output
        for (int ci = 0; ci < 3; ++ci)
        {
            out_neural_image(ci, gy, gx) = 0;
        }
        out_neural_image(3, gy, gx) = 1;
    }
    else
    {
        float x = cou / debug_max_weight;
        // float t = ::saturate(x);
        // vec3 c  = saturate(vec3(sqrt(t), t * t * t, std::max(sin(3.1415 * 1.75 * t), pow(t, 12.0))));

        vec3 c = colorizeTurbo(x);

        // divide by weight
        for (int ci = 0; ci < 3; ++ci)
        {
            out_neural_image(ci, gy, gx) = c(ci);
        }
        out_neural_image(3, gy, gx) = 1;
    }
}


__global__ void DebugDepthToColor(ImageView<float> depth, StaticDeviceTensor<float, 3> out_neural_image,
                                  float debug_max_weight)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;

    if (gx >= depth.width || gy >= depth.height) return;

    auto cou = depth(gy, gx);
    CUDA_DEBUG_ASSERT(out_neural_image.sizes[0] == 4);

    if (cou == 0)
    {
        // copy background into output
        for (int ci = 0; ci < 3; ++ci)
        {
            out_neural_image(ci, gy, gx) = 0;
        }
        out_neural_image(3, gy, gx) = 1;
    }
    else
    {
        float x = cou / debug_max_weight;
        vec3 c  = vec3(x, x, x);
        // divide by weight
        for (int ci = 0; ci < 3; ++ci)
        {
            out_neural_image(ci, gy, gx) = c(ci);
        }
        out_neural_image(3, gy, gx) = 1;
    }
}

__global__ void CreateMask(StaticDeviceTensor<float, 4> in_weight, StaticDeviceTensor<float, 4> out_mask,
                           float background_value, int b)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;


    if (!in_weight.Image().template inImage(gy, gx)) return;

    auto w = in_weight.At({b, 0, gy, gx});

    if (w == 0)
    {
        out_mask.At({b, 0, gy, gx}) = background_value;
    }
    else
    {
        out_mask(b, 0, gy, gx) = 1;
    }
}



template <typename IndexType>
__global__ void CombineAndFillBackward(StaticDeviceTensor<float, 3> image_gradient, ImageView<float> weight,
                                       float* out_background_gradient)
{
    int gx        = blockIdx.x * blockDim.x + threadIdx.x;
    int gy        = blockIdx.y * blockDim.y + threadIdx.y;
    int local_tid = threadIdx.y * blockDim.x + threadIdx.x;

    bool in_image = gx < weight.width && gy < weight.height;
    // if (!in_image) return;

    gx = min(gx, weight.width - 1);
    gy = min(gy, weight.height - 1);

    __shared__ float bg_grad[20];

    int num_channels = image_gradient.sizes[0];

    if (local_tid < num_channels)
    {
        bg_grad[local_tid] = 0;
    }
    __syncthreads();


    auto w = weight(gy, gx);

    float factor = (w == 0 & in_image);

    // if (w == 0)
    {
        for (int ci = 0; ci < num_channels; ++ci)
        {
            float g = factor * image_gradient(ci, gy, gx);

            g = CUDA::warpReduceSum<float>(g);
            if (local_tid % 32 == 0)
            {
                atomicAdd(&bg_grad[ci], g);
            }
        }
    }

    __syncthreads();

    if (local_tid < num_channels)
    {
        atomicAdd(&out_background_gradient[local_tid], bg_grad[local_tid]);
    }
}

void PointRendererCache::Build(NeuralRenderInfo* info, bool forward)
{
    this->info        = info;
    this->num_batches = info->images.size();
    //    SAIGA_OPTIONAL_TIME_MEASURE("Build Cache", info->timer_system);
    static_assert(sizeof(Packtype) == 8);

    SAIGA_ASSERT(num_batches > 0);


    {
        SAIGA_OPTIONAL_TIME_MEASURE("Allocate", info->timer_system);
        Allocate(info, forward);
    }

    if (forward)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Initialize", info->timer_system);
        InitializeData(forward);
    }
    else
    {
        output_gradient_texture    = torch::zeros_like(info->scene->texture->texture);
        output_gradient_background = torch::zeros_like(info->scene->texture->background_color);


        if (info->scene->point_cloud_cuda->t_position.requires_grad())
        {
            output_gradient_points = torch::zeros_like(info->scene->point_cloud_cuda->t_position);
            output_gradient_point_count =
                torch::zeros({output_gradient_points.size(0)}, output_gradient_points.options());
        }

        if (info->scene->poses->tangent_poses.requires_grad())
        {
            output_gradient_pose_tangent = torch::zeros_like(info->scene->poses->tangent_poses);
            output_gradient_pose_tangent_count =
                torch::zeros({info->scene->poses->tangent_poses.size(0)},
                             info->scene->poses->tangent_poses.options().dtype(torch::kFloat32));
        }

        if (info->scene->intrinsics->intrinsics.requires_grad())
        {
            output_gradient_intrinsics       = torch::zeros_like(info->scene->intrinsics->intrinsics);
            output_gradient_intrinsics_count = torch::zeros({info->scene->intrinsics->intrinsics.size(0)},
                                                            info->scene->intrinsics->intrinsics.options());
        }
    }
}

void PointRendererCache::BuildSceneIndependent(NeuralRenderInfo* info, bool forward)
{
    this->info        = info;
    this->num_batches = info->images.size();
    SAIGA_OPTIONAL_TIME_MEASURE("Build Cache SceneIndependent", info->timer_system);
    static_assert(sizeof(Packtype) == 8);

    SAIGA_ASSERT(num_batches > 0);


    {
        SAIGA_OPTIONAL_TIME_MEASURE("Allocate SceneIndependent", info->timer_system);
        AllocateSceneIndependent(info, forward);
    }

    if (forward)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Initialize SceneIndependent", info->timer_system);
        InitializeDataSceneIndependent(forward);
    }
    else
    {
        output_gradient_background = torch::zeros_like(info->scene->texture->background_color);

        if (info->scene->poses->tangent_poses.requires_grad())
        {
            output_gradient_pose_tangent = torch::zeros_like(info->scene->poses->tangent_poses);
            output_gradient_pose_tangent_count =
                torch::zeros({info->scene->poses->tangent_poses.size(0)},
                             info->scene->poses->tangent_poses.options().dtype(torch::kFloat32));
        }

        if (info->scene->intrinsics->intrinsics.requires_grad())
        {
            output_gradient_intrinsics       = torch::zeros_like(info->scene->intrinsics->intrinsics);
            output_gradient_intrinsics_count = torch::zeros({info->scene->intrinsics->intrinsics.size(0)},
                                                            info->scene->intrinsics->intrinsics.options());
        }
    }
}

void PointRendererCache::BuildSceneDependent(NeuralRenderInfo* info, bool forward)
{
    this->info        = info;
    this->num_batches = info->images.size();
    //    SAIGA_OPTIONAL_TIME_MEASURE("Build Cache SceneDependent", info->timer_system);
    static_assert(sizeof(Packtype) == 8);

    SAIGA_ASSERT(num_batches > 0);


    {
        //        SAIGA_OPTIONAL_TIME_MEASURE("Allocate SceneDependent", info->timer_system);
        AllocateSceneDependent(info, forward);
    }

    if (forward)
    {
        //        SAIGA_OPTIONAL_TIME_MEASURE("Initialize SceneDependent", info->timer_system);
        InitializeDataSceneDependent(forward);
    }
    else
    {
        output_gradient_texture = torch::zeros_like(info->scene->texture->texture);

        if (info->scene->point_cloud_cuda->t_position.requires_grad())
        {
            output_gradient_points = torch::zeros_like(info->scene->point_cloud_cuda->t_position);
            output_gradient_point_count =
                torch::zeros({output_gradient_points.size(0)}, output_gradient_points.options());
        }
    }
}

void PointRendererCache::Allocate(NeuralRenderInfo* info, bool forward)
{
    auto& fd = info->images.front();
    int h    = fd.h;
    int w    = fd.w;

    SAIGA_ASSERT(info->scene->point_cloud_cuda);
    SAIGA_ASSERT(info->scene->texture);

    std::vector<int> new_cache_size = {(int)info->scene->texture->texture.size(0),
                                       info->scene->point_cloud_cuda->Size(),
                                       info->num_layers,
                                       num_batches,
                                       h,
                                       w};


    bool size_changed = new_cache_size != cache_size;

    if (size_changed)
    {
        cache_has_forward  = false;
        cache_has_backward = false;
    }

    bool need_allocate_forward  = !cache_has_forward && forward;
    bool need_allocate_backward = !cache_has_backward && !forward;

    if (!need_allocate_forward && !need_allocate_backward)
    {
        // std::cout << "skip allocate" << std::endl;

        if (info->params.enable_taa)
        {
            if (last_frame.empty() || size_changed)
            {
                //            dealloc_taa();
                init_taa();
            }
        }
        return;
    }

    // std::cout << "allocate render cache " << need_allocate_forward << " " << need_allocate_backward << " "
    //          << size_changed << std::endl;



    if (size_changed)
    {
        layers_cuda.resize(info->num_layers);
        depths.resize(info->num_layers);
    }

    float scale = 1;
    for (int i = 0; i < info->num_layers; ++i)
    {
        SAIGA_ASSERT(w > 0 && h > 0);
        auto& l = layers_cuda[i];

        if (need_allocate_forward || need_allocate_backward)
        {
            l.depth  = torch::empty({num_batches, 1, h, w},
                                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
            l.weight = torch::empty({num_batches, 1, h, w},
                                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
        }



        l.size  = {w, h};
        l.scale = scale;

        h /= 2;
        w /= 2;
        scale *= 0.5f;
    }



    if (need_allocate_forward)
    {
        dropout_points = torch::empty({num_batches, info->scene->point_cloud_cuda->Size()},
                                      torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
    }

    if (info->params.enable_taa)
    {
        if (last_frame.empty() || size_changed)
        {
            //            dealloc_taa();
            init_taa();
        }
    }

    cache_size = new_cache_size;
    if (forward)
    {
        cache_has_forward = true;
    }
    else
    {
        cache_has_backward = true;
    }
}

void PointRendererCache::AllocateSceneIndependent(NeuralRenderInfo* info, bool forward)
{
    auto& fd = info->images.front();
    int h    = fd.h;
    int w    = fd.w;

    SAIGA_ASSERT(info->scene->point_cloud_cuda);
    SAIGA_ASSERT(info->scene->texture);

    std::vector<int> new_cache_size = {(int)info->scene->texture->texture.size(0),
                                       info->scene->point_cloud_cuda->Size(),
                                       info->num_layers,
                                       num_batches,
                                       h,
                                       w};


    bool size_changed = new_cache_size != cache_size;

    if (size_changed)
    {
        cache_has_forward  = false;
        cache_has_backward = false;
    }

    bool need_allocate_forward  = !cache_has_forward && forward;
    bool need_allocate_backward = !cache_has_backward && !forward;

    if (!need_allocate_forward && !need_allocate_backward)
    {
        // std::cout << "skip allocate" << std::endl;
        return;
    }

    // std::cout << "allocate render cache " << need_allocate_forward << " " << need_allocate_backward << " "
    //          << size_changed << std::endl;



    if (size_changed)
    {
        layers_cuda.resize(info->num_layers);
        depths.resize(info->num_layers);
    }

    float scale = 1;
    for (int i = 0; i < info->num_layers; ++i)
    {
        SAIGA_ASSERT(w > 0 && h > 0);
        auto& l = layers_cuda[i];

        if (need_allocate_forward || need_allocate_backward)
        {
            l.depth  = torch::empty({num_batches, 1, h, w},
                                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
            l.weight = torch::empty({num_batches, 1, h, w},
                                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
        }



        l.size  = {w, h};
        l.scale = scale;

        h /= 2;
        w /= 2;
        scale *= 0.5f;
    }

    if (forward)
    {
        cache_has_forward = true;
    }
    else
    {
        cache_has_backward = true;
    }
}

void PointRendererCache::AllocateSceneDependent(NeuralRenderInfo* info, bool forward)
{
    auto& fd = info->images.front();
    int h    = fd.h;
    int w    = fd.w;

    SAIGA_ASSERT(info->scene->point_cloud_cuda);
    SAIGA_ASSERT(info->scene->texture);

    std::vector<int> new_cache_size = {(int)info->scene->texture->texture.size(0),
                                       info->scene->point_cloud_cuda->Size(),
                                       info->num_layers,
                                       num_batches,
                                       h,
                                       w};


    bool size_changed = new_cache_size != cache_size;

    if (size_changed)
    {
        cache_has_forward  = false;
        cache_has_backward = false;
    }

    bool need_allocate_forward  = !cache_has_forward && forward;
    bool need_allocate_backward = !cache_has_backward && !forward;

    if (!need_allocate_forward && !need_allocate_backward)
    {
        return;
    }

    static bool first = true;
    if (need_allocate_forward || first)
    {
        //        dropout_points = torch::empty({num_batches, info->scene->point_cloud_cuda->Size()},
        //                                      torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
        dropout_points =
            torch::empty({num_batches, 1}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
        first = false;
    }

    cache_size = new_cache_size;
    if (forward)
    {
        cache_has_forward = true;
    }
    else
    {
        cache_has_backward = true;
    }
}

void PointRendererCache::InitializeData(bool forward)
{
    if (forward)
    {
        for (auto& l : layers_cuda)
        {
            l.depth.fill_(DEPTH_FILL_VALUE);
            l.weight.zero_();
        }


        // This is created every frame, because we 'move' it to the output
        output_forward.resize(info->num_layers);
        for (int i = 0; i < info->num_layers; ++i)
        {
            int w                = layers_cuda[i].size(0);
            int h                = layers_cuda[i].size(1);
            int texture_channels = info->scene->texture->texture.size(0);
            output_forward[i]    = torch::zeros({num_batches, texture_channels, h, w},
                                                torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
        }


        if (info->params.output_background_mask)
        {
            output_forward_background_mask.resize(info->num_layers);
            for (int i = 0; i < info->num_layers; ++i)
            {
                auto& l = layers_cuda[i];
                output_forward_background_mask[i] =
                    torch::zeros({num_batches, 1, l.size.y(), l.size.x()},
                                 torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
            }
        }

#if 0
        for (auto& t : output_forward)
        {
            t.zero_();
        }
#endif

        if (info->params.dropout > 0)
        {
            dropout_points.bernoulli_(info->params.dropout);
        }
        else
        {
            dropout_points.zero_();
        }
    }
}

void PointRendererCache::InitializeDataSceneIndependent(bool forward)
{
    if (forward)
    {
        for (auto& l : layers_cuda)
        {
            l.depth.fill_(DEPTH_FILL_VALUE);
            l.weight.zero_();
        }


        // This is created every frame, because we 'move' it to the output
        output_forward.resize(info->num_layers);
        for (int i = 0; i < info->num_layers; ++i)
        {
            int w                = layers_cuda[i].size(0);
            int h                = layers_cuda[i].size(1);
            int texture_channels = info->scene->texture->texture.size(0);
            output_forward[i]    = torch::zeros({num_batches, texture_channels, h, w},
                                                torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
        }


        if (info->params.output_background_mask)
        {
            output_forward_background_mask.resize(info->num_layers);
            for (int i = 0; i < info->num_layers; ++i)
            {
                auto& l = layers_cuda[i];
                output_forward_background_mask[i] =
                    torch::zeros({num_batches, 1, l.size.y(), l.size.x()},
                                 torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
            }
        }

#if 0
        for (auto& t : output_forward)
        {
            t.zero_();
        }
#endif
    }
}

void PointRendererCache::InitializeDataSceneDependent(bool forward)
{
    if (forward)
    {
        static bool first = true;
        if (first)
        {
            dropout_points.zero_();
            first = false;
        }
        //        if (info->params.dropout > 0)
        //        {
        //            dropout_points.bernoulli_(info->params.dropout);
        //        }
        //        else
        //        {
        //            dropout_points.zero_();
        //        }
    }
}

void PointRendererCache::PushParameters(bool forward)
{
    //    SAIGA_OPTIONAL_TIME_MEASURE("Param Upload", info->timer_system);
    if (forward)
    {
        static DeviceForwardParams dfp;
        for (int i = 0; i < info->num_layers; ++i)
        {
            dfp.neural_out[i] = output_forward[i];
        }
        CHECK_CUDA_ERROR(cudaMemcpyToSymbolAsync(d_forward_params, &dfp, sizeof(dfp)));
    }

    if (!forward)
    {
        DeviceBackwardParams dbp = {0};

        if (output_gradient_pose_tangent.defined())
        {
            SAIGA_ASSERT(output_gradient_pose_tangent.size(1) == 6);
            dbp.out_gradient_pose       = (Vec6*)output_gradient_pose_tangent.data_ptr<double>();
            dbp.out_gradient_pose_count = output_gradient_pose_tangent_count.data_ptr<float>();
        }

        if (output_gradient_points.defined())
        {
            SAIGA_ASSERT(output_gradient_points.size(1) == 4);
            dbp.out_gradient_points       = (vec4*)output_gradient_points.data_ptr<float>();
            dbp.out_gradient_points_count = output_gradient_point_count.data_ptr<float>();
        }

        if (output_gradient_intrinsics.defined())
        {
            dbp.out_gradient_intrinsics       = output_gradient_intrinsics;
            dbp.out_gradient_intrinsics_count = output_gradient_intrinsics_count.data_ptr<float>();
        }

        //        dbp.out_gradient_texture = output_gradient_texture;
        SAIGA_ASSERT(image_gradients.size() == info->num_layers);
        for (int i = 0; i < info->num_layers; ++i)
        {
            SAIGA_ASSERT(image_gradients[i].dim() == 4);
            dbp.in_gradient_image[i] = image_gradients[i];
        }

        CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_backward_params, &dbp, sizeof(dbp)));
    }


    {
        static DeviceRenderParams drp;

        drp            = DeviceRenderParams(info->params);
        drp._poses     = (Sophus::SE3d*)info->scene->poses->poses_se3.data_ptr<double>();
        drp.intrinsics = info->scene->intrinsics->intrinsics;
        drp.num_layers = info->num_layers;

        for (int i = 0; i < info->num_layers; ++i)
        {
            drp.depth[i]  = layers_cuda[i].depth;
            drp.weight[i] = layers_cuda[i].weight;
        }
        //        drp.in_texture = info->scene->texture->texture;



        CHECK_CUDA_ERROR(cudaMemcpyToSymbolAsync(d_render_params, &drp, sizeof(drp)));
        CUDA_SYNC_CHECK_ERROR();
    }
}

void PointRendererCache::PushParametersSceneIndependent(bool forward)
{
    SAIGA_OPTIONAL_TIME_MEASURE("Param Upload SceneIndependent", info->timer_system);
    if (forward)
    {
        static DeviceForwardParams dfp;
        for (int i = 0; i < info->num_layers; ++i)
        {
            dfp.neural_out[i] = output_forward[i];
        }
        CHECK_CUDA_ERROR(cudaMemcpyToSymbolAsync(d_forward_params, &dfp, sizeof(dfp)));
    }

    if (!forward)
    {
        DeviceBackwardParams dbp = {0};

        if (output_gradient_pose_tangent.defined())
        {
            SAIGA_ASSERT(output_gradient_pose_tangent.size(1) == 6);
            dbp.out_gradient_pose       = (Vec6*)output_gradient_pose_tangent.data_ptr<double>();
            dbp.out_gradient_pose_count = output_gradient_pose_tangent_count.data_ptr<float>();
        }

        if (output_gradient_intrinsics.defined())
        {
            dbp.out_gradient_intrinsics       = output_gradient_intrinsics;
            dbp.out_gradient_intrinsics_count = output_gradient_intrinsics_count.data_ptr<float>();
        }

        dbp.out_gradient_texture = output_gradient_texture;
        SAIGA_ASSERT(image_gradients.size() == info->num_layers);
        for (int i = 0; i < info->num_layers; ++i)
        {
            SAIGA_ASSERT(image_gradients[i].dim() == 4);
            dbp.in_gradient_image[i] = image_gradients[i];
        }

        CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_backward_params, &dbp, sizeof(dbp)));
    }


    {
        static DeviceRenderParams drp;

        drp            = DeviceRenderParams(info->params);
        drp._poses     = (Sophus::SE3d*)info->scene->poses->poses_se3.data_ptr<double>();
        drp.intrinsics = info->scene->intrinsics->intrinsics;
        drp.num_layers = info->num_layers;

        for (int i = 0; i < info->num_layers; ++i)
        {
            drp.depth[i]  = layers_cuda[i].depth;
            drp.weight[i] = layers_cuda[i].weight;
        }

        CHECK_CUDA_ERROR(cudaMemcpyToSymbolAsync(d_render_params, &drp, sizeof(drp)));
        CUDA_SYNC_CHECK_ERROR();
    }
}

void PointRendererCache::PushParametersSceneDependent(bool forward)
{
    SAIGA_OPTIONAL_TIME_MEASURE("Param Upload SceneDependent", info->timer_system);

    if (!forward)
    {
        DeviceBackwardParams dbp = {0};

        if (output_gradient_points.defined())
        {
            SAIGA_ASSERT(output_gradient_points.size(1) == 4);
            dbp.out_gradient_points       = (vec4*)output_gradient_points.data_ptr<float>();
            dbp.out_gradient_points_count = output_gradient_point_count.data_ptr<float>();
        }

        dbp.out_gradient_texture = output_gradient_texture;
        CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d_backward_params, &dbp, sizeof(dbp)));
    }

    {
        static DeviceRenderParams drp;

        drp = DeviceRenderParams(info->params);

        drp.in_texture = info->scene->texture->texture;

        CHECK_CUDA_ERROR(cudaMemcpyToSymbolAsync(d_render_params, &drp, sizeof(drp)));
        CUDA_SYNC_CHECK_ERROR();
    }
}



void PointRendererCache::DepthPrepassMulti(int batch, NeuralPointCloudCuda point_cloud)
{
    SAIGA_ASSERT(point_cloud);

    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    {
        auto cam = info->images[batch];
        SAIGA_ASSERT(cam.camera_index >= 0 && cam.image_index >= 0);


        int c = iDivUp(point_cloud->Size(), default_block_size);

        if (info->num_layers == 1)
        {
            ::DepthPrepassMulti<1, false, false, true><<<c, default_block_size>>>(point_cloud, cam, batch);
        }
        else if (info->num_layers == 2)
        {
            ::DepthPrepassMulti<2, false, false, true><<<c, default_block_size>>>(point_cloud, cam, batch);
        }
        else if (info->num_layers == 3)
        {
            ::DepthPrepassMulti<3, false, false, true><<<c, default_block_size>>>(point_cloud, cam, batch);
        }
        else if (info->num_layers == 4)
        {
            ::DepthPrepassMulti<4, false, false, true><<<c, default_block_size>>>(point_cloud, cam, batch);
        }
        else if (info->num_layers == 5)
        {
            ::DepthPrepassMulti<5, false, false, true><<<c, default_block_size>>>(point_cloud, cam, batch);
        }
        else
        {
            SAIGA_EXIT_ERROR("invalid number of layers");
        }
        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
    }
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
}

void PointRendererCache::DepthPrepassMultiOctree(int batch, int node_id)
{
    {
        cudaStream_t stream = streams[node_id % streams.size()];

        auto cam = info->images[batch];
        SAIGA_ASSERT(cam.camera_index >= 0 && cam.image_index >= 0);

        auto& nodes = info->scene->octree_cuda->d_nodes;
        int c       = iDivUp(info->scene->octree_cuda->hv_visible_particle_counts[node_id], default_block_size);

        if (info->num_layers == 1)
        {
            ::DepthPrepassMultiOctree<1, false, false, true>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, cam, batch);
        }
        else if (info->num_layers == 2)
        {
            ::DepthPrepassMultiOctree<2, false, false, true>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, cam, batch);
        }
        else if (info->num_layers == 3)
        {
            ::DepthPrepassMultiOctree<3, false, false, true>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, cam, batch);
        }
        else if (info->num_layers == 4)
        {
            ::DepthPrepassMultiOctree<4, false, false, true>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, cam, batch);
        }
        else if (info->num_layers == 5)
        {
            ::DepthPrepassMultiOctree<5, false, false, true>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, cam, batch);
        }
        else
        {
            SAIGA_EXIT_ERROR("invalid number of layers");
        }
    }
}

void PointRendererCache::DepthPrepassMultiTotalOctree(int batch)
{
    {
        auto cam = info->images[batch];
        SAIGA_ASSERT(cam.camera_index >= 0 && cam.image_index >= 0);

        auto& nodes = info->scene->octree_cuda->d_nodes;
        int c       = iDivUp(info->scene->octree_cuda->visible_num_particles, default_block_size);

        if (info->num_layers == 1)
        {
            ::DepthPrepassMultiTotalOctree<1, false, false, true>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, cam, batch);
        }
        else if (info->num_layers == 2)
        {
            ::DepthPrepassMultiTotalOctree<2, false, false, true>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, cam, batch);
        }
        else if (info->num_layers == 3)
        {
            ::DepthPrepassMultiTotalOctree<3, false, false, true>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, cam, batch);
        }
        else if (info->num_layers == 4)
        {
            ::DepthPrepassMultiTotalOctree<4, false, false, true>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, cam, batch);
        }
        else if (info->num_layers == 5)
        {
            ::DepthPrepassMultiTotalOctree<5, false, false, true>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, cam, batch);
        }
        else
        {
            SAIGA_EXIT_ERROR("invalid number of layers");
        }
    }
}

#if 0


void PointRendererCache::ProjectPoints(int batch, NeuralPointCloudCuda point_cloud)
{
    SAIGA_ASSERT(point_cloud);
    int c = iDivUp(point_cloud->Size(), default_block_size);
    ::ComputeProjections<<<c, default_block_size>>>(point_cloud, info->images[batch], batch);
    CUDA_SYNC_CHECK_ERROR();
}

void PointRendererCache::CombinedForward(int batch, NeuralPointCloudCuda point_cloud)
{
    SAIGA_ASSERT(point_cloud);
    CUDA_SYNC_CHECK_ERROR();


    auto cam = info->images[batch];

    int device = 0;

    const int block_size = default_block_size;

    int c = iDivUp(point_cloud->Size(), block_size);

    int numBlocksPerSm = 0;
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, ::CombinedDepthColor<true>, block_size, 0);
    int max_active_blocks = numBlocksPerSm * deviceProp.multiProcessorCount;


    c = std::min(c, max_active_blocks);
    // std::cout << "active " << numBlocksPerSm << " mps " << deviceProp.multiProcessorCount << " total " << c
    //           << std::endl;



    float* dropout = dropout_points.data_ptr<float>() + dropout_points.stride(0) * batch;
    DevicePointCloud dpc(point_cloud);

    std::array<void*, 4> args;
    args[0] = &dpc;
    args[1] = &dropout;
    args[2] = &cam;
    args[3] = &batch;
    // initialize, then launch
    CHECK_CUDA_ERROR(cudaLaunchCooperativeKernel((void*)::CombinedDepthColor<true>, c, block_size, args.data()));

    //    if (info->params.cuda_use_ballot)
    //    {
    //        ::CombinedDepthColor<true><<<c, block_size>>>(point_cloud, cam, batch);
    //    }
    //    else
    //    {
    //        ::CombinedDepthColor<false><<<c, block_size>>>(point_cloud, cam, batch);
    //    }

    CUDA_SYNC_CHECK_ERROR();
}
#endif

void PointRendererCache::init_taa()
{
    if (info->num_layers <= last_frame.size())
    {
        return;
    }

    last_frame.resize(std::max(last_frame.size(), (size_t)info->num_layers));
    tmp_frame.resize(std::max(tmp_frame.size(), (size_t)info->num_layers));
    last_depth.resize(std::max(last_depth.size(), (size_t)info->num_layers));

    for (int i = 0; i < info->num_layers; ++i)
    {
        int w                = layers_cuda[i].size(0);
        int h                = layers_cuda[i].size(1);
        int texture_channels = info->scene->texture->texture.size(0);
        if (num_batches != last_frame[i].size(0) || texture_channels != last_frame[i].size(1) ||
            h != last_frame[i].size(2) || w != last_frame[i].size(3))
        {
            last_frame[i] = torch::zeros({num_batches, texture_channels, h, w},
                                         torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
            tmp_frame[i]  = torch::zeros({num_batches, texture_channels, h, w},
                                         torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
            last_depth[i] = torch::empty({num_batches, 1, h, w},
                                         torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
        }
    }
}

void PointRendererCache::dealloc_taa()
{
    last_frame.clear();
    tmp_frame.clear();
    last_depth.clear();
    last_color_image.reset();
    last_depth_image.reset();
}

void PointRendererCache::TAA_before_combine(int batch, torch::Tensor background_color)
{
    SAIGA_ASSERT(output_forward.size() == info->num_layers);
    auto& cam                        = info->images[batch];
    static ReducedImageInfo last_cam = cam;
    last_cam.camera_index            = 1;
    last_cam.image_index             = 1;

    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < output_forward[i].size(0));
        auto in_out_neural_image = output_forward[i][batch];
        auto last_neural_image   = last_frame[i][batch];

        auto weights = l.BatchViewWeights(batch);
        //        ::TAA_before_combine<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, in_out_neural_image,
        //        last_neural_image,
        //                                                                   info->params.taa_mix_factor);

        float* background = background_color.data_ptr<float>();
        ::TAA_before_combine<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, in_out_neural_image, last_neural_image,
                                                                   info->params.taa_mix_factor);
    }
    CUDA_SYNC_CHECK_ERROR();

    for (int i = 0; i < info->num_layers; ++i)
    {
        last_frame[i][batch] = output_forward[i][batch].detach().clone();
        last_depth[i][batch] = layers_cuda[i].depth[batch].detach().clone();
    }
    last_cam = cam;
}

void PointRendererCache::TAA_after_combine(int batch, torch::Tensor background_color)
{
    SAIGA_ASSERT(output_forward.size() == info->num_layers);
    auto& cam                        = info->images[batch];
    static ReducedImageInfo last_cam = cam;
    last_cam.camera_index            = 1;
    last_cam.image_index             = 1;

    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < output_forward[i].size(0));
        auto in_out_neural_image = output_forward[i][batch];
        auto last_neural_image   = last_frame[i][batch];

        auto weights = l.BatchViewWeights(batch);
        //        ::TAA_before_combine<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, in_out_neural_image,
        //        last_neural_image,
        //                                                                   info->params.taa_mix_factor);

        float* background = background_color.data_ptr<float>();
        ::TAA_after_combine<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, in_out_neural_image, last_neural_image,
                                                                  background, info->params.taa_mix_factor);
    }
    CUDA_SYNC_CHECK_ERROR();

    for (int i = 0; i < info->num_layers; ++i)
    {
        last_frame[i][batch] = output_forward[i][batch].detach().clone();
        last_depth[i][batch] = layers_cuda[i].depth[batch].detach().clone();
    }
    last_cam = cam;
}

void PointRendererCache::TAA_reproj_forward(int batch, torch::Tensor background_color)
{
    SAIGA_ASSERT(output_forward.size() == info->num_layers);
    auto& cam                        = info->images[batch];
    static ReducedImageInfo last_cam = cam;
    last_cam.camera_index            = 1;
    last_cam.image_index             = 1;

    std::vector<StaticDeviceTensor<float, 4>> tmp_neural_image(info->num_layers);
    for (int i = 0; i < info->num_layers; ++i)
    {
        tmp_frame[i]        = output_forward[i].detach().clone();
        tmp_neural_image[i] = tmp_frame[i];
    }
    thrust::device_vector<StaticDeviceTensor<float, 4>> d_tmp_neural_image(tmp_neural_image);
    CUDA_SYNC_CHECK_ERROR();
    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < output_forward[i].size(0));
        auto in_out_neural_image = output_forward[i][batch];
        auto last_neural_image   = last_frame[i][batch];
        auto last_depth_image    = last_depth[i][batch];

        auto weights      = l.BatchViewWeights(batch);
        float* background = background_color.data_ptr<float>();
        if (info->num_layers == 1)
        {
            ::TAA_reproj_forward<1><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, last_neural_image, last_depth_image,
                                                                          d_tmp_neural_image, background, cam, last_cam,
                                                                          info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 2)
        {
            ::TAA_reproj_forward<2><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, last_neural_image, last_depth_image,
                                                                          d_tmp_neural_image, background, cam, last_cam,
                                                                          info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 3)
        {
            ::TAA_reproj_forward<3><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, last_neural_image, last_depth_image,
                                                                          d_tmp_neural_image, background, cam, last_cam,
                                                                          info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 4)
        {
            ::TAA_reproj_forward<4><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, last_neural_image, last_depth_image,
                                                                          d_tmp_neural_image, background, cam, last_cam,
                                                                          info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 5)
        {
            ::TAA_reproj_forward<5><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, last_neural_image, last_depth_image,
                                                                          d_tmp_neural_image, background, cam, last_cam,
                                                                          info->params.taa_mix_factor, batch, i);
        }
        else
        {
            SAIGA_EXIT_ERROR("invalid number of layers");
        }
    }
    CUDA_SYNC_CHECK_ERROR();

    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);

        auto in_out_neural_image = output_forward[i][batch];

        auto weights = l.BatchViewWeights(batch);

        TAAWeightDivide<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, in_out_neural_image);
    }
    CUDA_SYNC_CHECK_ERROR();

    for (int i = 0; i < info->num_layers; ++i)
    {
        last_frame[i][batch] = output_forward[i][batch].detach().clone();
        last_depth[i][batch] = layers_cuda[i].depth[batch].detach().clone();
    }
    last_cam = cam;
}

void PointRendererCache::TAA_reproj_backward(int batch, torch::Tensor background_color)
{
    SAIGA_ASSERT(output_forward.size() == info->num_layers);
    auto& cam                        = info->images[batch];
    static ReducedImageInfo last_cam = cam;
    last_cam.camera_index            = 1;
    last_cam.image_index             = 1;

    std::vector<StaticDeviceTensor<float, 4>> tmp_neural_image(info->num_layers);
    for (int i = 0; i < info->num_layers; ++i)
    {
        tmp_frame[i]        = output_forward[i].detach().clone();
        tmp_neural_image[i] = tmp_frame[i];
    }
    thrust::device_vector<StaticDeviceTensor<float, 4>> d_tmp_neural_image(tmp_neural_image);
    CUDA_SYNC_CHECK_ERROR();
    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < output_forward[i].size(0));
        auto in_out_neural_image = output_forward[i][batch];
        auto last_neural_image   = last_frame[i][batch];
        auto last_depth_image    = last_depth[i][batch];

        auto weights      = l.BatchViewWeights(batch);
        float* background = background_color.data_ptr<float>();
        if (info->num_layers == 1)
        {
            ::TAA_reproj_backward<1><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(
                weights, last_neural_image, last_depth_image, d_tmp_neural_image, background, cam, last_cam,
                info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 2)
        {
            ::TAA_reproj_backward<2><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(
                weights, last_neural_image, last_depth_image, d_tmp_neural_image, background, cam, last_cam,
                info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 3)
        {
            ::TAA_reproj_backward<3><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(
                weights, last_neural_image, last_depth_image, d_tmp_neural_image, background, cam, last_cam,
                info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 4)
        {
            ::TAA_reproj_backward<4><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(
                weights, last_neural_image, last_depth_image, d_tmp_neural_image, background, cam, last_cam,
                info->params.taa_mix_factor, batch, i);
        }
        else if (info->num_layers == 5)
        {
            ::TAA_reproj_backward<5><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(
                weights, last_neural_image, last_depth_image, d_tmp_neural_image, background, cam, last_cam,
                info->params.taa_mix_factor, batch, i);
        }
        else
        {
            SAIGA_EXIT_ERROR("invalid number of layers");
        }
    }
    CUDA_SYNC_CHECK_ERROR();

    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);

        auto in_out_neural_image = output_forward[i][batch];

        auto weights = l.BatchViewWeights(batch);

        TAAWeightDivide<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, in_out_neural_image);
    }
    CUDA_SYNC_CHECK_ERROR();

    for (int i = 0; i < info->num_layers; ++i)
    {
        last_frame[i][batch] = output_forward[i][batch].detach().clone();
        last_depth[i][batch] = layers_cuda[i].depth[batch].detach().clone();
    }
    last_cam = cam;
}

void PointRendererCache::TAA_reproj_color_backward(int batch, torch::Tensor color)
{
    SAIGA_OPTIONAL_TIME_MEASURE("TAAReprojColorBackward " + std::to_string(batch), info->timer_system);
    auto& cam                        = info->images[batch];
    static ReducedImageInfo last_cam = cam;
    last_cam.camera_index            = 1;
    last_cam.image_index             = 1;

    torch::Tensor tmp_color_image = color.detach().clone();
    CUDA_SYNC_CHECK_ERROR();

    // Allocate result tensor
    auto& l = layers_cuda[0];
    int bx  = iDivUp(l.size.x(), 16);
    int by  = iDivUp(l.size.y(), 16);
    SAIGA_ASSERT(bx > 0 && by > 0);
    SAIGA_ASSERT(batch < depths[0].size(0));
    if (!last_color_image.defined() || color.size(0) != last_color_image.size(0) ||
        color.size(1) != last_color_image.size(1) || color.size(2) != last_color_image.size(2) ||
        color.size(3) != last_color_image.size(3))
    {
        last_color_image = color.detach().clone();
    }
    if (!last_depth_image.defined() || color.size(0) != last_depth_image.size(0) ||
        color.size(1) != last_depth_image.size(1) || color.size(2) != last_depth_image.size(2) ||
        color.size(3) != last_depth_image.size(3))
    {
        last_depth_image = depths[0].detach().clone();
    }
    float min  = last_color_image.min().item().toFloat();
    float max  = last_color_image.max().item().toFloat();
    float mind = last_depth_image.min().item().toFloat();
    float maxd = last_depth_image.max().item().toFloat();

    auto weights = l.BatchViewWeights(batch);
    ::TAA_reproj_color_backward<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(
        weights, last_color_image, last_depth_image[batch], depths[0][batch], tmp_color_image, color, cam, last_cam,
        info->params.taa_mix_factor, batch, info->params.taa_clamp_color, info->params.taa_clamp_radius);

    CUDA_SYNC_CHECK_ERROR();

    last_color_image = color.detach().clone();
    last_depth[0]    = depths[0].detach().clone();
    last_cam         = cam;
}

void PointRendererCache::CombineAndFill(int batch, torch::Tensor background_color)
{
    float* background = background_color.data_ptr<float>();
    SAIGA_ASSERT(background);
    SAIGA_ASSERT(background_color.is_cuda());

    SAIGA_ASSERT(output_forward.size() == info->num_layers);


    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < output_forward[i].size(0));
        auto in_out_neural_image = output_forward[i][batch];

        auto weights = l.BatchViewWeights(batch);
        ::CombineAndFill<unsigned int><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(background, weights, in_out_neural_image);
    }
    CUDA_SYNC_CHECK_ERROR();
}

void PointRendererCache::FillDepth(int batch, float fill_value)
{
    SAIGA_ASSERT(output_forward.size() == info->num_layers);


    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < l.size(0));
        auto in_out_neural_image = depths[i][batch];

        auto weights = l.BatchViewWeights(batch);
        ::FillDepth<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(fill_value, weights, in_out_neural_image);
    }
    CUDA_SYNC_CHECK_ERROR();
}


void PointRendererCache::FillDepthLayers(int batch)
{
    SAIGA_ASSERT(output_forward.size() == info->num_layers);

    std::vector<StaticDeviceTensor<float, 3>> hv_depth;
    for (int j = 0; j < info->num_layers; ++j)
    {
        hv_depth.emplace_back(depths[j][batch]);
    }
    thrust::device_vector<StaticDeviceTensor<float, 3>> dv_depths(hv_depth);

    for (int i = info->num_layers - 2; i >= 0; --i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < l.size(0));
        auto current_depth_layer = depths[i][batch];
        //        auto coverage      = torch::zeros_like(depths[i][batch]);
        //        auto lower_layer   = depths[i + 1][batch];

        auto weights = l.BatchViewWeights(batch);
        if (info->num_layers == 1)
        {
            ::FillDepthLayer<1><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(batch, i, weights, dv_depths,
                                                                      info->params.num_depth_layers_to_combine);
        }
        else if (info->num_layers == 2)
        {
            ::FillDepthLayer<2><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(batch, i, weights, dv_depths,
                                                                      info->params.num_depth_layers_to_combine);
        }
        else if (info->num_layers == 3)
        {
            ::FillDepthLayer<3><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(batch, i, weights, dv_depths,
                                                                      info->params.num_depth_layers_to_combine);
        }
        else if (info->num_layers == 4)
        {
            ::FillDepthLayer<4><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(batch, i, weights, dv_depths,
                                                                      info->params.num_depth_layers_to_combine);
        }
        else if (info->num_layers == 5)
        {
            ::FillDepthLayer<5><<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(batch, i, weights, dv_depths,
                                                                      info->params.num_depth_layers_to_combine);
        }
        else
        {
            SAIGA_EXIT_ERROR("FillDepthLayer: info->num_layers was outside defined ranges [1,5]");
        }
        CUDA_SYNC_CHECK_ERROR();
    }
    CUDA_SYNC_CHECK_ERROR();
}

void PointRendererCache::CopyDepthLayers(int batch, float epsilon_push_back, float depth_accept_influence_factor)
{
    SAIGA_ASSERT(output_forward.size() == info->num_layers);

    std::vector<StaticDeviceTensor<float, 3>> hv_depth;
    for (int j = 0; j < info->num_layers; ++j)
    {
        hv_depth.emplace_back(depths[j][batch]);
    }
    thrust::device_vector<StaticDeviceTensor<float, 3>> dv_depths(hv_depth);

    for (int i = info->num_layers - 2; i >= 0; --i)
    {
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);
        SAIGA_ASSERT(batch < l.size(0));
        auto current_depth_layer = depths[i][batch];

        auto weights = l.BatchViewWeights(batch);
        ::CopyDepthLayer<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(batch, i, weights, dv_depths, epsilon_push_back,
                                                               depth_accept_influence_factor);

        CUDA_SYNC_CHECK_ERROR();
    }
    CUDA_SYNC_CHECK_ERROR();
}



void PointRendererCache::RenderForwardMulti(int batch, NeuralPointCloudCuda point_cloud)
{
    SAIGA_ASSERT(point_cloud);
    auto& cam = info->images[batch];

    SAIGA_ASSERT(info->scene->texture->texture.is_cuda());


    // std::cout << "render forwrad " << cam.w << "x" << cam.h << " " << cam.camera_index << " " << cam.image_index << "
    // "
    //           << cam.crop_transform << std::endl;

    {
        float* dropout = dropout_points.data_ptr<float>() + dropout_points.stride(0) * batch;
        int c          = iDivUp(point_cloud->Size(), default_block_size);
        if (info->num_layers == 1)
        {
            ::RenderForwardMulti<1, false><<<c, default_block_size>>>(point_cloud, dropout, cam, batch);
        }
        else if (info->num_layers == 2)
        {
            ::RenderForwardMulti<2, false><<<c, default_block_size>>>(point_cloud, dropout, cam, batch);
        }
        else if (info->num_layers == 3)
        {
            ::RenderForwardMulti<3, false><<<c, default_block_size>>>(point_cloud, dropout, cam, batch);
        }
        else if (info->num_layers == 4)
        {
            ::RenderForwardMulti<4, false><<<c, default_block_size>>>(point_cloud, dropout, cam, batch);
        }
        else if (info->num_layers == 5)
        {
            ::RenderForwardMulti<5, false><<<c, default_block_size>>>(point_cloud, dropout, cam, batch);
        }
        else
        {
            SAIGA_EXIT_ERROR("sdf");
        }
    }
    CUDA_SYNC_CHECK_ERROR();
}

void PointRendererCache::RenderForwardMultiOctree(int batch, int node_id)
{
    cudaStream_t stream = streams[node_id % streams.size()];
    auto& cam           = info->images[batch];

    SAIGA_ASSERT(info->scene->texture->texture.is_cuda());


    // std::cout << "render forwrad " << cam.w << "x" << cam.h << " " << cam.camera_index << " " << cam.image_index << "
    // "
    //           << cam.crop_transform << std::endl;

    {
        //        PrintTensorInfo(dropout_points);

        float* dropout = dropout_points.data_ptr<float>() + dropout_points.stride(0) * batch;

        auto& nodes = info->scene->octree_cuda->d_nodes;
        int c       = iDivUp(info->scene->octree_cuda->hv_visible_particle_counts[node_id], default_block_size);

        if (info->num_layers == 1)
        {
            ::RenderForwardMultiOctree<1, false>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, dropout, cam, batch);
        }
        else if (info->num_layers == 2)
        {
            ::RenderForwardMultiOctree<2, false>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, dropout, cam, batch);
        }
        else if (info->num_layers == 3)
        {
            ::RenderForwardMultiOctree<3, false>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, dropout, cam, batch);
        }
        else if (info->num_layers == 4)
        {
            ::RenderForwardMultiOctree<4, false>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, dropout, cam, batch);
        }
        else if (info->num_layers == 5)
        {
            ::RenderForwardMultiOctree<5, false>
                <<<c, default_block_size, 0, stream>>>(nodes, node_id, dropout, cam, batch);
        }
        else
        {
            SAIGA_EXIT_ERROR("sdf");
        }
    }
}

void PointRendererCache::RenderForwardMultiTotalOctree(int batch)
{
    auto& cam = info->images[batch];

    SAIGA_ASSERT(info->scene->texture->texture.is_cuda());


    // std::cout << "render forwrad " << cam.w << "x" << cam.h << " " << cam.camera_index << " " << cam.image_index << "
    // "
    //           << cam.crop_transform << std::endl;

    {
        float* dropout = dropout_points.data_ptr<float>() + dropout_points.stride(0) * batch;

        auto& nodes = info->scene->octree_cuda->d_nodes;
        int c       = iDivUp(info->scene->octree_cuda->visible_num_particles, default_block_size);

        if (info->num_layers == 1)
        {
            ::RenderForwardMultiTotalOctree<1, false>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, dropout, cam, batch);
        }
        else if (info->num_layers == 2)
        {
            ::RenderForwardMultiTotalOctree<2, false>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, dropout, cam, batch);
        }
        else if (info->num_layers == 3)
        {
            ::RenderForwardMultiTotalOctree<3, false>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, dropout, cam, batch);
        }
        else if (info->num_layers == 4)
        {
            ::RenderForwardMultiTotalOctree<4, false>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, dropout, cam, batch);
        }
        else if (info->num_layers == 5)
        {
            ::RenderForwardMultiTotalOctree<5, false>
                <<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address, dropout, cam, batch);
        }
        else
        {
            SAIGA_EXIT_ERROR("sdf");
        }
    }
}

void PointRendererCache::RenderBackward(int batch, NeuralPointCloudCuda point_cloud)
{
    SAIGA_ASSERT(point_cloud);

    {
        auto cam       = info->images[batch];
        float* dropout = dropout_points.data_ptr<float>() + dropout_points.stride(0) * batch;
        int c          = iDivUp(point_cloud->Size(), default_block_size);
        ::RenderBackward<<<c, default_block_size>>>(point_cloud, dropout, cam, 0, batch);
    }
    CUDA_SYNC_CHECK_ERROR();
}

void PointRendererCache::RenderBackwardOctree(int batch,
                                              ArrayView<StaticDeviceTensor<float, 2>>& d_output_gradient_textures,
                                              ArrayView<vec4*> d_output_gradient_points,
                                              ArrayView<float*> d_output_gradient_points_count)
{
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    for (int n = 0; n < info->scene->octree_cuda->num_nodes; ++n)
    {
        if (info->scene->octree_cuda->hv_visible_particle_counts[n] == 0) continue;
        //        CUDA_SYNC_CHECK_ERROR();
        //        CHECK_CUDA_ERROR(cudaGetLastError());
        {
            auto cam       = info->images[batch];
            float* dropout = dropout_points.data_ptr<float>() + dropout_points.stride(0) * batch;
            int c          = iDivUp(info->scene->octree_cuda->hv_visible_particle_counts[n], default_block_size);
            auto& nodes    = info->scene->octree_cuda->d_nodes;
            ::RenderBackwardOctree<<<c, default_block_size>>>(nodes, n, d_output_gradient_textures,
                                                              d_output_gradient_points, d_output_gradient_points_count,
                                                              dropout, cam, 0, batch);
        }
        //        CUDA_SYNC_CHECK_ERROR();
        //        CHECK_CUDA_ERROR(cudaGetLastError());
    }
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
}

void PointRendererCache::RenderBackwardTotalOctree(int batch,
                                                   ArrayView<StaticDeviceTensor<float, 2>>& d_output_gradient_textures,
                                                   ArrayView<vec4*> d_output_gradient_points,
                                                   ArrayView<float*> d_output_gradient_points_count)
{
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    {
        auto cam       = info->images[batch];
        float* dropout = dropout_points.data_ptr<float>() + dropout_points.stride(0) * batch;
        int c          = iDivUp(info->scene->octree_cuda->visible_num_particles, default_block_size);
        auto& nodes    = info->scene->octree_cuda->d_nodes;
        ::RenderBackwardTotalOctree<<<c, default_block_size>>>(nodes, info->scene->octree_cuda->dv_start_address,
                                                               d_output_gradient_textures, d_output_gradient_points,
                                                               d_output_gradient_points_count, dropout, cam, 0, batch);
    }
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
}

void PointRendererCache::CombineAndFillBackward(int batch, torch::Tensor background_color,
                                                std::vector<torch::Tensor> image_gradient)
{
    for (int i = 0; i < info->num_layers; ++i)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("CombineAndFillBackward " + std::to_string(i), info->timer_system);
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);

        auto out_info            = output_gradient_background.data_ptr<float>();
        auto image_gradient_info = image_gradient[i][batch];

        ::CombineAndFillBackward<unsigned int>
            <<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(image_gradient_info, l.BatchViewWeights(batch), out_info);
    }
    CUDA_SYNC_CHECK_ERROR();
}


void PointRendererCache::CreateMask(int batch, float background_value)
{
    SAIGA_ASSERT(output_forward_background_mask.size() == info->num_layers);
    for (int i = 0; i < info->num_layers; ++i)
    {
        // Allocate result tensor
        auto& l = layers_cuda[i];
        int bx  = iDivUp(l.size.x(), 16);
        int by  = iDivUp(l.size.y(), 16);
        SAIGA_ASSERT(bx > 0 && by > 0);

        SAIGA_ASSERT(output_forward_background_mask[i].size(2) == l.size.y());
        ::CreateMask<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(l.weight, output_forward_background_mask[i],
                                                           background_value, batch);
    }
    CUDA_SYNC_CHECK_ERROR();
}

void PushCacheParameters(NeuralRenderInfo* info)
{
    SAIGA_ASSERT(info->cache);

    PointRendererCache& cache = *info->cache;
    cache.Build(info, true);
    cache.PushParameters(true);
}

void PushCacheParametersSceneDependent(NeuralRenderInfo* info)
{
    SAIGA_ASSERT(info->cache);

    PointRendererCache& cache = *info->cache;
    cache.BuildSceneDependent(info, true);
    cache.PushParameters(true);
}

void PushCacheParametersSceneIndependent(NeuralRenderInfo* info)
{
    SAIGA_ASSERT(info->cache);

    PointRendererCache& cache = *info->cache;
    cache.BuildSceneIndependent(info, true);
    cache.PushParametersSceneIndependent(true);
}

std::pair<std::vector<torch::Tensor>, std::vector<torch::Tensor>> BlendPointCloudForward(
    torch::autograd::AutogradContext* ctx, NeuralRenderInfo* info)
{
    SAIGA_ASSERT(info->cache);
    int num_batches     = info->images.size();
    NeuralScene& scene  = *info->scene;
    RenderParams params = info->params;

    PointRendererCache& cache = *info->cache;
    PushCacheParameters(info);

    if (params.render_outliers)
    {
        if (!scene.outlier_point_cloud_cuda)
        {
            scene.BuildOutlierCloud(params.outlier_count);
        }
    }



    {
        {
            SAIGA_OPTIONAL_TIME_MEASURE("DepthPrepass", info->timer_system);
            for (int b = 0; b < num_batches; ++b)
            {
                if (params.render_points)
                {
                    cache.DepthPrepassMulti(b, scene.point_cloud_cuda);
                }
                if (params.render_outliers)
                {
                    cache.DepthPrepassMulti(b, scene.outlier_point_cloud_cuda);
                }
            }
        }

        int formatting;  // this is only here because otherwise the indentation breaks

        {
            SAIGA_OPTIONAL_TIME_MEASURE("RenderForward", info->timer_system);
            for (int b = 0; b < num_batches; ++b)
            {
                if (params.render_points)
                {
                    cache.RenderForwardMulti(b, scene.point_cloud_cuda);
                }
                if (params.render_outliers)
                {
                    cache.RenderForwardMulti(b, scene.outlier_point_cloud_cuda);
                }
            }
        }
    }


    {
        SAIGA_OPTIONAL_TIME_MEASURE("CombineAndFill", info->timer_system);
        for (int b = 0; b < num_batches; ++b)
        {
            cache.CombineAndFill(b, scene.texture->background_color);
        }
    }

    if (info->params.output_background_mask)
    {
        for (int b = 0; b < num_batches; ++b)
        {
            cache.CreateMask(b, info->params.output_background_mask_value);
        }
    }

    if (info->params.debug_weight_color && info->params.num_texture_channels == 4)
    {
        for (int b = 0; b < num_batches; ++b)
        {
            for (int i = 0; i < info->num_layers; ++i)
            {
                // Allocate result tensor
                auto& l = cache.layers_cuda[i];
                int bx  = iDivUp(l.size.x(), 16);
                int by  = iDivUp(l.size.y(), 16);
                SAIGA_ASSERT(bx > 0 && by > 0);
                auto in_out_neural_image = cache.output_forward[i][b];

                auto weights = l.BatchViewWeights(b);
                ::DebugWeightToColor<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(weights, in_out_neural_image,
                                                                           info->params.debug_max_weight);
            }
        }
    }

    if (info->params.debug_depth_color && info->params.num_texture_channels == 4)
    {
        for (int b = 0; b < num_batches; ++b)
        {
            for (int i = 0; i < info->num_layers; ++i)
            {
                // Allocate result tensor
                auto& l = cache.layers_cuda[i];
                int bx  = iDivUp(l.size.x(), 16);
                int by  = iDivUp(l.size.y(), 16);
                SAIGA_ASSERT(bx > 0 && by > 0);
                auto in_out_neural_image = cache.output_forward[i][b];

                auto depths = l.BatchViewDepth(b);
                ::DebugDepthToColor<<<dim3(bx, by, 1), dim3(16, 16, 1)>>>(depths, in_out_neural_image,
                                                                          info->params.debug_max_weight);
            }
        }
    }

    if (info->params.debug_print_num_rendered_points)
    {
        double weight_sum = 0;
        for (int i = 0; i < info->num_layers; ++i)
        {
            // Allocate result tensor
            auto& l = cache.layers_cuda[i];
            weight_sum += l.weight.sum().item().toFloat();
        }
        std::cout << "# Rasterized Points = " << (int)weight_sum << std::endl;
    }

    if (ctx)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Save in Graph", info->timer_system);
        std::vector<torch::Tensor> save_variables;
        for (auto l : cache.layers_cuda)
        {
            save_variables.push_back(l.depth);
            save_variables.push_back(l.weight);
        }
        save_variables.insert(save_variables.end(), cache.output_forward.begin(), cache.output_forward.end());
        save_variables.push_back(cache.dropout_points);
        ctx->save_for_backward(save_variables);
        CUDA_SYNC_CHECK_ERROR();
    }

    // cudaDeviceSynchronize();
    return {std::move(cache.output_forward), std::move(cache.output_forward_background_mask)};
}

void FillDepth(NeuralRenderInfo* info, int batch)
{
    PointRendererCache& cache = *info->cache;
    if (info->scene->params->render_params.show_depth || info->scene->params->render_params.enable_taa ||
        info->scene->params->train_params.fill_depth_images || info->scene->params->render_params.fill_depth_layers)
    {
        // multiply with the depth scale factor
        for (int i = 0; i < info->num_layers; ++i)
        {
            cache.depths[i] = cache.layers_cuda[i].depth.detach().clone();

            CUDA_SYNC_CHECK_ERROR();
            torch::cuda::synchronize();
            //                cache.depths[i] = cache.layers_cuda[i].depth;

            // cache.layers_cuda[i].depth.detach().clone() *
            // info->scene->params->train_params.depth_scale_factor;
        }
    }

    if (info->scene->params->train_params.fill_depth_images || info->scene->params->render_params.fill_depth_layers)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("DepthFilling" + std::to_string(batch), info->timer_system);

        // cache.FillDepth(b, info->scene->params->train_params.depth_fill_value);

        cache.FillDepthLayers(batch);

        if (info->scene->params->train_params.fill_depth_images || info->scene->params->render_params.copy_depth_layers)
        {
            cache.CopyDepthLayers(batch, info->scene->params->render_params.depth_epsilon_push_back,
                                  info->scene->params->render_params.depth_accept_influence_factor);
        }
    }
}

std::pair<std::vector<torch::Tensor>, std::vector<torch::Tensor>> BlendPointCloudForwardOctree(
    torch::autograd::AutogradContext* ctx, NeuralRenderInfo* info)
{
    //    static int iteration = 0;
    //    std::cout << std::endl << "ITERATION: " << iteration++ << std::endl;
    bool speedup      = true;  // 14.4, 16.6; 15.4, 16.8
    bool double_speed = speedup && true;
    SAIGA_ASSERT(info->cache);
    int num_batches     = info->images.size();
    NeuralScene& scene  = *info->scene;
    RenderParams params = info->params;

    PointRendererCache& cache = *info->cache;

    for (int b = 0; b < num_batches; ++b)
    {
        PushCacheParametersSceneIndependent(info);
        scene.octree_cuda->getVisible(b, info);
        scene.octree_cuda->getVisibleParticleCountsTimed(info);
        cache.manageNodeMemoryDevice();
        int num_visible_nodes = 0;


        if (speedup)
        {
            SAIGA_OPTIONAL_TIME_MEASURE("PushCacheParameters", info->timer_system);
            scene.texture->texture = scene.octree->bfs_tree[0].second->texture->texture;
            scene.point_cloud_cuda = scene.octree->bfs_tree[0].second->point_cloud_cuda;
            //            PushCacheParametersSceneDependent(info);
            PushCacheParameters(info);
        }
        else
        {
            PushCacheParametersSceneIndependent(info);
        }

        {
            SAIGA_OPTIONAL_TIME_MEASURE("DepthPrepass" + std::to_string(b), info->timer_system);
            if (!double_speed)
            {
                for (int n = 0; n < scene.octree_cuda->hv_visible_particle_counts.size(); ++n)
                {
                    SAIGA_OPTIONAL_TIME_MEASURE("DepthPrepass_node_" + std::to_string(n), info->timer_system);
                    //                if(num_visible_nodes > 24) {
                    //                    scene.octree_cuda->hv_visible_particle_counts[n] = 0;
                    //                }

                    // this only renders the first 3 octree layers but remember to also enable it below!
                    // it should probably also ba set in the backward pass if it is used here.
                    // The Problem is that the edges are more dense because of the combination of nodes.
                    // And this also does not provide the ability to differentiate between tele and wide images
                    //                    if (scene.octree->bfs_tree[n].first > 3)
                    //                    {
                    //                        continue;
                    //                    }

                    if (scene.octree_cuda->hv_visible_particle_counts[n] > 0)
                    {
                        num_visible_nodes++;
                        if (!speedup)
                        {
                            scene.texture->texture = scene.octree->bfs_tree[n].second->texture->texture;
                            scene.point_cloud_cuda = scene.octree->bfs_tree[n].second->point_cloud_cuda;

                            SAIGA_ASSERT(scene.texture->NumPoints() == scene.point_cloud_cuda->Size());
                            SAIGA_ASSERT(scene.texture->NumPoints() == scene.point_cloud_cuda->t_position.size(0));
                            SAIGA_ASSERT(scene.texture->NumPoints() == scene.point_cloud_cuda->t_index.size(0));
                            SAIGA_ASSERT(scene.texture->NumPoints() == scene.point_cloud_cuda->t_normal.size(0));

                            SAIGA_ASSERT(scene.point_cloud_cuda->t_index.max().item().toInt() <
                                         scene.texture->NumPoints());
                        }

                        //                    std::cout << scene.texture->NumPoints() << " " <<
                        //                    scene.point_cloud_cuda->Size() << " "
                        //                              << scene.point_cloud_cuda->t_position.size(0) << " "
                        //                              << scene.point_cloud_cuda->t_index.size(0) << " "
                        //                              << scene.point_cloud_cuda->t_normal.size(0) << " "
                        //                              << scene.point_cloud_cuda->t_index.max().item().toInt() << " "
                        //                              << std::endl;

                        //                    if (n >= scene.octree_cuda->hv_visible_particle_counts.size() - 1)
                        //                    {
                        //                        PrintTensorInfo(scene.octree->bfs_tree[n].second->texture->texture);
                        //                    }

                        // TODO: should not be needed here because nothing scene dependent is used for the depth prepass
                        if (!speedup) PushCacheParametersSceneDependent(info);

                        if (params.render_points)
                        {
                            if (!speedup) cache.DepthPrepassMulti(b, scene.point_cloud_cuda);
                            if (speedup && !double_speed) cache.DepthPrepassMultiOctree(b, n);
                        }
                    }
                }
            }


            if (speedup && double_speed) cache.DepthPrepassMultiTotalOctree(b);

            CUDA_SYNC_CHECK_ERROR();
            CHECK_CUDA_ERROR(cudaGetLastError());

            torch::Tensor mask = cache.layers_cuda[0].depth < cache.layers_cuda[0].depth.max().item().toFloat();
            torch::Tensor filtered_depth = cache.layers_cuda[0].depth.masked_select(mask);
            if (filtered_depth.numel() != 0)
            {
                scene.params->render_params.min_recorded_depth = filtered_depth.min().item().toFloat();
                scene.params->render_params.max_recorded_depth = filtered_depth.max().item().toFloat();
            }
        }

        if (false)
        {
            std::cout << num_visible_nodes << std::endl;
        }

        if (scene.params->render_params.fill_depth_before_render)
        {
            FillDepth(info, b);
        }

        {
            SAIGA_OPTIONAL_TIME_MEASURE("RenderForward" + std::to_string(b), info->timer_system);
            if (!double_speed)
            {
                for (int n = scene.octree_cuda->hv_visible_particle_counts.size() - 1; n >= 0; --n)
                {
                    //                    if (scene.octree->bfs_tree[n].first > 3)
                    //                    {
                    //                        continue;
                    //                    }
                    if (scene.octree_cuda->hv_visible_particle_counts[n] > 0)
                    {
                        if (!speedup)
                        {
                            scene.texture->texture = scene.octree->bfs_tree[n].second->texture->texture;
                            scene.point_cloud_cuda = scene.octree->bfs_tree[n].second->point_cloud_cuda;

                            // TODO we can probably also skip this here because we dont need to push the texture
                            // individually if we use the new functions
                            PushCacheParametersSceneDependent(info);
                        }
                        if (params.render_points)
                        {
                            if (!speedup) cache.RenderForwardMulti(b, scene.point_cloud_cuda);
                            if (speedup) cache.RenderForwardMultiOctree(b, n);
                        }
                    }
                }
            }


            //            PrintTensorInfo(scene.octree->bfs_tree[0].second->point_cloud_cuda->t_index);
            if (speedup && double_speed) cache.RenderForwardMultiTotalOctree(b);

            CUDA_SYNC_CHECK_ERROR();
            CHECK_CUDA_ERROR(cudaGetLastError());
        }

        if (!scene.params->render_params.fill_depth_before_render)
        {
            FillDepth(info, b);
        }

        //        if (params.enable_taa && params.taa_mode == RenderParams::TAA_BEFORE_COMBINE)
        //        {
        //            SAIGA_OPTIONAL_TIME_MEASURE("TAA" + std::to_string(b), info->timer_system);
        //            cache.TAA_before_combine(b, scene.texture->background_color);
        //        }

        {
            SAIGA_OPTIONAL_TIME_MEASURE("CombineAndFill" + std::to_string(b), info->timer_system);
            cache.CombineAndFill(b, scene.texture->background_color);
        }

        //        if (params.enable_taa && params.taa_mode == RenderParams::TAA_AFTER_COMBINE)
        //        {
        //            SAIGA_OPTIONAL_TIME_MEASURE("TAA" + std::to_string(b), info->timer_system);
        //            cache.TAA_after_combine(b, scene.texture->background_color);
        //        }
        //
        //        if (params.enable_taa && params.taa_mode == RenderParams::TAA_FORWARD_REPROJ_AFTER_COMBINE)
        //        {
        //            SAIGA_OPTIONAL_TIME_MEASURE("TAA" + std::to_string(b), info->timer_system);
        //            cache.TAA_reproj_forward(b, scene.texture->background_color);
        //        }
        //
        //        if (params.enable_taa && params.taa_mode == RenderParams::TAA_BACKWARD_REPROJ_AFTER_COMBINE)
        //        {
        //            SAIGA_OPTIONAL_TIME_MEASURE("TAA" + std::to_string(b), info->timer_system);
        //            cache.TAA_reproj_backward(b, scene.texture->background_color);
        //        }

        if (info->params.output_background_mask)
        {
            cache.CreateMask(b, info->params.output_background_mask_value);
        }
    }

    if (info->params.debug_print_num_rendered_points)
    {
        double weight_sum = 0;
        for (int i = 0; i < info->num_layers; ++i)
        {
            // Allocate result tensor
            auto& l = cache.layers_cuda[i];
            weight_sum += l.weight.sum().item().toFloat();
        }
        std::cout << "# Rasterized Points = " << (int)weight_sum << std::endl;
    }

    if (info->scene->params->train_params.network_input_depth_images)
    {
        // merge depth into output tensor
        for (int i = 0; i < info->num_layers; ++i)
        {
            cache.output_forward[i] = torch::cat({cache.output_forward[i], cache.depths[i]}, 1);
            //            cache.output_forward[i] =
            //                torch::cat({cache.output_forward[i], torch::zeros_like(cache.layers_cuda[i].depth)}, 1);
        }
    }

    if (ctx)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Save in Graph", info->timer_system);
        std::vector<torch::Tensor> save_variables;
        for (auto l : cache.layers_cuda)
        {
            save_variables.push_back(l.depth);
            save_variables.push_back(l.weight);
        }
        save_variables.insert(save_variables.end(), cache.output_forward.begin(), cache.output_forward.end());
        ctx->save_for_backward(save_variables);
        CUDA_SYNC_CHECK_ERROR();
    }

    // cudaDeviceSynchronize();
    return {std::move(cache.output_forward), std::move(cache.output_forward_background_mask)};
}


template <typename T, int N>
__global__ void NormalizeGradient(Vector<T, N>* tangent, float* tangent_count, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    Vector<T, N> t = tangent[tid];
    float c        = tangent_count[tid];

    if (c > 0)
    {
        tangent[tid] = t / c;
    }
}

torch::autograd::variable_list BlendPointCloudBackward(torch::autograd::AutogradContext* ctx, NeuralRenderInfo* info,
                                                       torch::autograd::variable_list _image_gradients)
{
    SAIGA_ASSERT(info->cache);
    for (auto& ig : _image_gradients)
    {
        SAIGA_ASSERT(ig.dtype() == torch::kFloat32);
    }

    int num_batches     = info->images.size();
    NeuralScene& scene  = *info->scene;
    RenderParams params = info->params;

    // PointRendererCache cache;
    PointRendererCache& cache = *info->cache;
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Prepare Backward", info->timer_system);
        cache.Build(info, false);

        // The first [num_layers] gradients are the actual neural image gradients. After that we get the gradients of
        // the mask which does not help us much
        cache.image_gradients =
            std::vector<torch::Tensor>(_image_gradients.begin(), _image_gradients.begin() + info->num_layers);


        auto save_variables = ctx->get_saved_variables();
        SAIGA_ASSERT(save_variables.size() == info->num_layers * 3 + 1);

        cache.output_forward.resize(info->num_layers);
        for (int i = 0; i < info->num_layers; ++i)
        {
            cache.layers_cuda[i].depth  = save_variables[i * 2 + 0];
            cache.layers_cuda[i].weight = save_variables[i * 2 + 1];

            cache.output_forward[i] = save_variables[info->num_layers * 2 + i];
        }
        cache.dropout_points = save_variables.back();



        SAIGA_ASSERT(cache.image_gradients.size() == info->num_layers);

        cache.PushParameters(false);
    }
    {
        SAIGA_OPTIONAL_TIME_MEASURE("CombineAndFillBackward", info->timer_system);
        for (int b = 0; b < num_batches; ++b)
        {
            cache.CombineAndFillBackward(b, scene.texture->background_color, cache.image_gradients);
        }
    }

    {
        SAIGA_OPTIONAL_TIME_MEASURE("RenderBackward", info->timer_system);
        for (int b = 0; b < num_batches; ++b)
        {
            cache.RenderBackward(b, scene.point_cloud_cuda);
        }
    }

    {
        SAIGA_OPTIONAL_TIME_MEASURE("Post Process Gradient", info->timer_system);
        if (cache.output_gradient_pose_tangent.defined())
        {
            // Average pose gradient over all measurements
            int n = cache.output_gradient_pose_tangent.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<double, 6><<<c, 128>>>((Vec6*)cache.output_gradient_pose_tangent.data_ptr<double>(),
                                                     cache.output_gradient_pose_tangent_count.data_ptr<float>(), n);
        }

        if (cache.output_gradient_points.defined())
        {
            // Average point gradient over all measurements
            int n = cache.output_gradient_points.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<float, 3><<<c, 128>>>((vec3*)cache.output_gradient_points.data_ptr<float>(),
                                                    cache.output_gradient_point_count.data_ptr<float>(), n);
        }
        if (cache.output_gradient_intrinsics.defined())
        {
            // Average intrinsics/distortion gradient over all measurements
            int n = cache.output_gradient_intrinsics.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<float, 13>
                <<<c, 128>>>((Vector<float, 13>*)cache.output_gradient_intrinsics.data_ptr<float>(),
                             cache.output_gradient_intrinsics_count.data_ptr<float>(), n);
        }
    }

    CUDA_SYNC_CHECK_ERROR();

    return {std::move(cache.output_gradient_texture), std::move(cache.output_gradient_background),
            std::move(cache.output_gradient_points), std::move(cache.output_gradient_pose_tangent),
            std::move(cache.output_gradient_intrinsics)};
}

std::shared_ptr<torch::optim::SGD> texture_optimizer(torch::Tensor texture, float lr)
{
    std::vector<torch::optim::OptimizerParamGroup> g;
    using TexOpt   = torch::optim::SGDOptions;
    using TexOptim = torch::optim::SGD;

    auto opt_t = std::make_unique<TexOpt>(lr);
    std::vector<torch::Tensor> ts;
    ts.push_back(texture);
    g.emplace_back(ts, std::move(opt_t));

    return std::make_shared<TexOptim>(g, TexOpt(1));
}

std::shared_ptr<torch::optim::SGD> point_optimizer(torch::Tensor t, float lr)
{
    std::vector<torch::optim::OptimizerParamGroup> g;
    using PointOpt   = torch::optim::SGDOptions;
    using PointOptim = torch::optim::SGD;

    auto opt = std::make_unique<PointOpt>(lr);
    std::vector<torch::Tensor> ts;
    ts.push_back(t);
    g.emplace_back(ts, std::move(opt));

    return std::make_shared<PointOptim>(g, PointOpt(1e-10));
    //    return std::make_shared<PointOptim>(g, PointOpt(1));
}


torch::autograd::variable_list BlendPointCloudBackwardOctree(torch::autograd::AutogradContext* ctx,
                                                             NeuralRenderInfo* info,
                                                             torch::autograd::variable_list _image_gradients)
{
    SAIGA_ASSERT(info->cache);
    for (auto& ig : _image_gradients)
    {
        SAIGA_ASSERT(ig.dtype() == torch::kFloat32);
    }

    int num_batches     = info->images.size();
    NeuralScene& scene  = *info->scene;
    RenderParams params = info->params;

    PointRendererCache& cache = *info->cache;
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Prepare Backward", info->timer_system);
        cache.BuildSceneIndependent(info, false);

        // The first [num_layers] gradients are the actual neural image gradients. After that we get the gradients
        // of the mask which does not help us much
        cache.image_gradients =
            std::vector<torch::Tensor>(_image_gradients.begin(), _image_gradients.begin() + info->num_layers);


        auto save_variables = ctx->get_saved_variables();
        SAIGA_ASSERT(save_variables.size() == info->num_layers * 3);

        cache.output_forward.resize(info->num_layers);
        for (int i = 0; i < info->num_layers; ++i)
        {
            cache.layers_cuda[i].depth  = save_variables[i * 2 + 0];
            cache.layers_cuda[i].weight = save_variables[i * 2 + 1];

            cache.output_forward[i] = save_variables[info->num_layers * 2 + i];
        }

        SAIGA_ASSERT(cache.image_gradients.size() == info->num_layers);

        cache.PushParameters(false);
    }


    for (int b = 0; b < num_batches; ++b)
    {
        cache.CombineAndFillBackward(b, scene.texture->background_color, cache.image_gradients);
    }

    float max_grad = 0;
    for (int n = scene.octree->bfs_tree.size() - 1; n >= 0; --n)
    {
        scene.texture->texture = scene.octree->bfs_tree[n].second->texture->texture;
        scene.point_cloud_cuda = scene.octree->bfs_tree[n].second->point_cloud_cuda;

        {
            SAIGA_OPTIONAL_TIME_MEASURE("Prepare Backward", info->timer_system);
            cache.BuildSceneDependent(info, false);

            // cache.dropout_points = save_variables.back();

            cache.PushParameters(false);
        }

        for (int b = 0; b < num_batches; ++b)
        {
            if (scene.octree_cuda->getNodeVisible(b, n, info))
            {
                cache.RenderBackward(b, scene.point_cloud_cuda);
            }
        }

        if (cache.output_gradient_points.defined())
        {
            // Average point gradient over all measurements
            int n = cache.output_gradient_points.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<float, 3><<<c, 128>>>((vec3*)cache.output_gradient_points.data_ptr<float>(),
                                                    cache.output_gradient_point_count.data_ptr<float>(), n);
            // TODO: add optimizer step
        }
        auto t_opt = texture_optimizer(scene.octree->bfs_tree[n].second->texture->texture,
                                       scene.octree->params->optimizer_params.lr_texture);
        if (false)
        {
            if (n == 0)
            {
                std::cout << std::endl << "tex:  ";
                PrintTensorInfo(scene.octree->bfs_tree[n].second->texture->texture);
                std::cout << "grad: ";
                PrintTensorInfo(cache.output_gradient_texture);
            }
            max_grad = std::max(max_grad, cache.output_gradient_texture.abs().max().item().toFloat());
            if (n == 0)
            {
                std::cout << "max_grad: " << max_grad << std::endl;
            }
        }

        if (cache.output_gradient_texture.mean().item().toDouble() != 0)
        {
            //            PrintTensorInfo(cache.output_gradient_texture);
        }
        t_opt->zero_grad();
        scene.octree->bfs_tree[n].second->texture->texture.mutable_grad() = cache.output_gradient_texture;
        t_opt->step();

        //        if (n == 0)
        //        {
        //            std::cout << std::endl << "tex:  ";
        //            PrintTensorInfo(scene.octree->bfs_tree[n].second->texture->texture);
        //        }

        // If we want to save and load the optimizer for every node we could do something like this:
        // SAVE:
        //        torch::serialize::OutputArchive out_arch;
        //        t_opt->save(out_arch);
        //        out_arch.save_to("path_to_saved_optimizer.pt");
        // LOAD (t_opt has to be initialized beforehand):
        //        torch::serialize::InputArchive optimizer_input_archive;
        //        optimizer_input_archive.load_from("path_to_saved_optimizer.pt");
        //        t_opt->load(optimizer_input_archive);
    }

    {
        SAIGA_OPTIONAL_TIME_MEASURE("Post Process Gradient", info->timer_system);
        if (cache.output_gradient_pose_tangent.defined())
        {
            // Average pose gradient over all measurements
            int n = cache.output_gradient_pose_tangent.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<double, 6><<<c, 128>>>((Vec6*)cache.output_gradient_pose_tangent.data_ptr<double>(),
                                                     cache.output_gradient_pose_tangent_count.data_ptr<float>(), n);
        }

        if (cache.output_gradient_intrinsics.defined())
        {
            // Average intrinsics/distortion gradient over all measurements
            int n = cache.output_gradient_intrinsics.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<float, 13>
                <<<c, 128>>>((Vector<float, 13>*)cache.output_gradient_intrinsics.data_ptr<float>(),
                             cache.output_gradient_intrinsics_count.data_ptr<float>(), n);
        }
    }

    CUDA_SYNC_CHECK_ERROR();

    return {std::move(cache.output_gradient_background), std::move(cache.output_gradient_pose_tangent),
            std::move(cache.output_gradient_intrinsics)};
}


torch::autograd::variable_list BlendPointCloudBackwardOctreeFast(torch::autograd::AutogradContext* ctx,
                                                                 NeuralRenderInfo* info,
                                                                 torch::autograd::variable_list _image_gradients)
{
    SAIGA_ASSERT(info->cache);
    for (auto& ig : _image_gradients)
    {
        SAIGA_ASSERT(ig.dtype() == torch::kFloat32);
    }

    int num_batches     = info->images.size();
    NeuralScene& scene  = *info->scene;
    RenderParams params = info->params;

    if (!scene.octree->has_loaded_optimizers)
    {
        scene.octree->load_optimizers3();
    }

    PointRendererCache& cache = *info->cache;
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Prepare Backward", info->timer_system);
        //        cache.BuildSceneIndependent(info, false);
        cache.Build(info, false);

        // The first [num_layers] gradients are the actual neural image gradients. After that we get the gradients
        // of the mask which does not help us much
        cache.image_gradients =
            std::vector<torch::Tensor>(_image_gradients.begin(), _image_gradients.begin() + info->num_layers);


        auto save_variables = ctx->get_saved_variables();
        SAIGA_ASSERT(save_variables.size() == info->num_layers * 3);

        cache.output_forward.resize(info->num_layers);
        for (int i = 0; i < info->num_layers; ++i)
        {
            cache.layers_cuda[i].depth  = save_variables[i * 2 + 0];
            cache.layers_cuda[i].weight = save_variables[i * 2 + 1];

            cache.output_forward[i] = save_variables[info->num_layers * 2 + i];
        }

        SAIGA_ASSERT(cache.image_gradients.size() == info->num_layers);

        cache.PushParameters(false);
    }


    for (int b = 0; b < num_batches; ++b)
    {
        cache.CombineAndFillBackward(b, scene.texture->background_color, cache.image_gradients);
    }


    int num_nodes = scene.octree_cuda->num_nodes;
    std::vector<torch::Tensor> output_gradient_textures(num_nodes);
    std::vector<StaticDeviceTensor<float, 2>> output_gradient_textures_cuda(num_nodes);
    for (int b = 0; b < num_batches; ++b)
    {
        scene.octree_cuda->getVisible(b, info);
        scene.octree_cuda->getVisibleParticleCounts();
        cache.manageNodeMemoryDevice();
#pragma omp parallel for
        for (int i = 0; i < num_nodes; ++i)
        {
            if (scene.octree_cuda->hv_visible_particle_counts[i] == 0) continue;

            if (output_gradient_textures[i].defined())
            {
                continue;
            }
            output_gradient_textures[i]      = torch::zeros_like(scene.octree->bfs_tree[i].second->texture->texture);
            output_gradient_textures_cuda[i] = output_gradient_textures[i];
        }
    }
    thrust::device_vector<StaticDeviceTensor<float, 2>> dv_output_gradient_textures(output_gradient_textures_cuda);
    ArrayView<StaticDeviceTensor<float, 2>> d_output_gradient_textures(dv_output_gradient_textures);



    std::vector<torch::Tensor> output_gradient_points(num_nodes);
    std::vector<vec4*> output_gradient_points_cuda(num_nodes);
    std::vector<torch::Tensor> output_gradient_points_count(num_nodes);
    std::vector<float*> output_gradient_points_count_cuda(num_nodes);

    if (!scene.octree->params->optimizer_params.fix_points &&
        PointRendererCache::epoch > scene.octree->params->train_params.lock_structure_params_epochs)
    {
        for (int b = 0; b < num_batches; ++b)
        {
            scene.octree_cuda->getVisible(b, info);
            scene.octree_cuda->getVisibleParticleCounts();
            cache.manageNodeMemoryDevice();
#pragma omp parallel for
            for (int i = 0; i < num_nodes; ++i)
            {
                if (scene.octree_cuda->hv_visible_particle_counts[i] == 0) continue;

                if (output_gradient_points[i].defined())
                {
                    continue;
                }
                output_gradient_points[i] =
                    torch::zeros_like(scene.octree->bfs_tree[i].second->point_cloud_cuda->t_position);
                output_gradient_points_cuda[i] = (vec4*)output_gradient_points[i].data_ptr<float>();

                output_gradient_points_count[i] =
                    torch::zeros({output_gradient_points[i].size(0)}, output_gradient_points[i].options());
                output_gradient_points_count_cuda[i] = output_gradient_points_count[i].data_ptr<float>();
            }
        }
    }
    thrust::device_vector<vec4*> dv_output_gradient_points(output_gradient_points_cuda);
    thrust::device_vector<float*> dv_output_gradient_points_count(output_gradient_points_count_cuda);
    ArrayView<vec4*> d_output_gradient_points(dv_output_gradient_points);
    ArrayView<float*> d_output_gradient_points_count(dv_output_gradient_points_count);

    //    {
    //        SAIGA_OPTIONAL_TIME_MEASURE("Prepare Backward", info->timer_system);
    ////        cache.BuildSceneDependent(info, false);
    //        cache.Build(info, false);
    //
    //        // cache.dropout_points = save_variables.back();
    //
    //        cache.PushParameters(false);
    //    }

    for (int b = 0; b < num_batches; ++b)
    {
        scene.octree_cuda->getVisible(b, info);
        scene.octree_cuda->getVisibleParticleCounts();
        cache.manageNodeMemoryDevice();
        //        cache.RenderBackwardOctree(b, d_output_gradient_textures);
        cache.RenderBackwardTotalOctree(b, d_output_gradient_textures, d_output_gradient_points,
                                        d_output_gradient_points_count);
        //        PrintTensorInfo(cache.layers_cuda[0].weight);
        //        PrintTensorInfo(cache.layers_cuda[0].depth);
    }

    auto& opt_p = scene.octree->params->optimizer_params;
    int curr_epoch_mode =
        (PointRendererCache::epoch - scene.octree->params->train_params.lock_structure_params_epochs) %
        (opt_p.grow_points_accumulate + opt_p.grow_points_stabilize);

    static bool prev_is_dup_epoch = false;
    bool is_dup_epoch             = !scene.octree->params->optimizer_params.fix_points &&
                        scene.octree->params->optimizer_params.grow_points && curr_epoch_mode == 0 &&
                        PointRendererCache::epoch > scene.octree->params->train_params.lock_structure_params_epochs &&
                        PointRendererCache::epoch <= scene.octree->params->optimizer_params.grow_points_until_epoch;
    bool rising_edge_dup = !prev_is_dup_epoch && is_dup_epoch;

    int curr_epoch_since_lock =
        PointRendererCache::epoch - scene.octree->params->train_params.lock_structure_params_epochs;

    static bool prev_is_remove_bg_points_epoch = false;
    bool is_remove_bg_points_epoch =
        !scene.octree->params->optimizer_params.fix_points &&
        scene.octree->params->optimizer_params.remove_background_points &&
        PointRendererCache::epoch > scene.octree->params->train_params.lock_structure_params_epochs &&
        PointRendererCache::epoch <=
            (scene.octree->params->optimizer_params.remove_background_push_points_until_epoch +
             scene.octree->params->optimizer_params.remove_background_points_every_nth_epoch) &&
        curr_epoch_since_lock % scene.octree->params->optimizer_params.remove_background_points_every_nth_epoch == 0;
    bool rising_edge_remove_bg_points = !prev_is_remove_bg_points_epoch && is_remove_bg_points_epoch;
    prev_is_remove_bg_points_epoch    = is_remove_bg_points_epoch;

    static int prev_rising_edge_push_points_to_bg_epoch = -1;
    bool is_push_points_to_bg_epoch =
        !scene.octree->params->optimizer_params.fix_points &&
        scene.octree->params->optimizer_params.remove_background_points &&
        PointRendererCache::epoch > scene.octree->params->train_params.lock_structure_params_epochs &&
        PointRendererCache::epoch <= scene.octree->params->optimizer_params.remove_background_push_points_until_epoch &&
        curr_epoch_since_lock %
                scene.octree->params->optimizer_params.remove_background_push_points_to_bg_every_nth_epoch ==
            0;
    bool rising_edge_push_points_to_bg =
        is_push_points_to_bg_epoch && prev_rising_edge_push_points_to_bg_epoch != PointRendererCache::epoch;
    if (rising_edge_push_points_to_bg)
    {
        //        std::cout << "pushing points to background" << std::endl;
        prev_rising_edge_push_points_to_bg_epoch = PointRendererCache::epoch;
    }

    bool remove_bg_points_push =
        !scene.octree->params->optimizer_params.fix_points &&
        scene.octree->params->optimizer_params.remove_background_points &&
        PointRendererCache::epoch > scene.octree->params->train_params.lock_structure_params_epochs;

    if (!scene.octree->params->optimizer_params.fix_points &&
        PointRendererCache::epoch > scene.octree->params->train_params.lock_structure_params_epochs)
    {
#pragma omp parallel for
        for (int i = 0; i < num_nodes; ++i)
        {
            if (scene.octree_cuda->hv_visible_particle_counts[i] == 0)
            {
                if (rising_edge_push_points_to_bg && !info->scene->params->pipeline_params.enable_environment_map)
                {
#pragma omp critical
                    {
                        cache.push_descriptors_to_background(i);
                    }
                }
                continue;
            }
#pragma omp critical
            {
                if (scene.octree->params->optimizer_params.grow_points &&
                    curr_epoch_mode >= opt_p.grow_points_stabilize)
                {
                    cache.accumulate_gradient(i, output_gradient_textures[i]);
                }
                if (rising_edge_push_points_to_bg && !info->scene->params->pipeline_params.enable_environment_map)
                {
                    cache.push_descriptors_to_background(i);
                }
            }

            if (!scene.octree->params->train_params.structure_only)
            {
                // Average point gradient over all measurements
                int n = output_gradient_points[i].size(0);
                int c = iDivUp(n, 128);
                NormalizeGradient<float, 3><<<c, 128>>>((vec3*)output_gradient_points[i].data_ptr<float>(),
                                                        output_gradient_points_count[i].data_ptr<float>(), n);
                auto p_opt = point_optimizer(scene.octree->bfs_tree[i].second->point_cloud_cuda->t_position,
                                             scene.octree->params->optimizer_params.lr_points);
                p_opt->zero_grad();
                scene.octree->bfs_tree[i].second->point_cloud_cuda->t_position.mutable_grad() =
                    output_gradient_points[i];
                p_opt->step();
            }
        }
    }

    if (!scene.octree->params->train_params.structure_only)
    {
        for (int i = 0; i < num_nodes; ++i)
        {
            if (scene.octree_cuda->hv_visible_particle_counts[i] == 0) continue;

            //        if (output_gradient_textures[i].mean().item().toDouble() != 0)
            //        {
            //            PrintTensorInfo(output_gradient_textures[i]);
            //        }
            if (scene.octree->params->optimizer_params.texture_optimizer == "adam")
            {
                auto t_opt = scene.octree->bfs_tree[i].second->optimizer3();

                t_opt->zero_grad();
                scene.octree->bfs_tree[i].second->texture->texture.mutable_grad() = output_gradient_textures[i];
                t_opt->step();
            }
            else
            {
                auto t_opt = texture_optimizer(scene.octree->bfs_tree[i].second->texture->texture,
                                               scene.octree->params->optimizer_params.lr_texture);
                t_opt->zero_grad();
                scene.octree->bfs_tree[i].second->texture->texture.mutable_grad() = output_gradient_textures[i];
                t_opt->step();
            }
        }
    }

    if (rising_edge_remove_bg_points)
    {
        cache.remove_background_points();
    }

    if (rising_edge_dup)
    {
        cache.duplicate_bad_points();
        // old method. don't use both at the same time...
        //        for (int i = 0; i < num_nodes; ++i)
        //        {
        //            cache.duplicate_bad_points(i);
        //        }
    }
    prev_is_dup_epoch = is_dup_epoch;

    {
        SAIGA_OPTIONAL_TIME_MEASURE("Post Process Gradient", info->timer_system);
        if (cache.output_gradient_pose_tangent.defined())
        {
            // Average pose gradient over all measurements
            int n = cache.output_gradient_pose_tangent.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<double, 6><<<c, 128>>>((Vec6*)cache.output_gradient_pose_tangent.data_ptr<double>(),
                                                     cache.output_gradient_pose_tangent_count.data_ptr<float>(), n);
        }

        if (cache.output_gradient_intrinsics.defined())
        {
            // Average intrinsics/distortion gradient over all measurements
            int n = cache.output_gradient_intrinsics.size(0);
            int c = iDivUp(n, 128);
            NormalizeGradient<float, 13>
                <<<c, 128>>>((Vector<float, 13>*)cache.output_gradient_intrinsics.data_ptr<float>(),
                             cache.output_gradient_intrinsics_count.data_ptr<float>(), n);
        }
    }

    CUDA_SYNC_CHECK_ERROR();

    return {std::move(cache.output_gradient_background), std::move(cache.output_gradient_pose_tangent),
            std::move(cache.output_gradient_intrinsics)};
}

__global__ void ApplyTangent(Vec6* tangent, Sophus::SE3d* pose, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    Vec6 t = tangent[tid];
    auto p = pose[tid];
    p      = Sophus::se3_expd(t) * p;

    pose[tid]    = p;
    tangent[tid] = Vec6::Zero();
}

void ApplyTangentToPose(torch::Tensor tangent, torch::Tensor pose)
{
    SAIGA_ASSERT(tangent.is_contiguous() && pose.is_contiguous());
    int n = tangent.size(0);
    int c = iDivUp(n, 128);
    ApplyTangent<<<c, 128>>>((Vec6*)tangent.data_ptr<double>(), (Sophus::SE3d*)pose.data_ptr<double>(), n);
}

__device__ void update_octree_cuda_tensors_impl(ArrayView<OctreeNodeCuda>& nodes, int node_id,
                                                StaticDeviceTensor<float, 2>& tex, int4* pos_ptr, int* norm_ptr,
                                                int* idx_ptr, int k)
{
    nodes[node_id].point_cloud.position = pos_ptr;
    nodes[node_id].point_cloud.normal   = norm_ptr;
    nodes[node_id].point_cloud.index    = idx_ptr;
    nodes[node_id].point_cloud.n += k;

    nodes[node_id].texture.data       = tex.data;
    nodes[node_id].texture.sizes[0]   = tex.sizes[0];
    nodes[node_id].texture.sizes[1]   = tex.sizes[1];
    nodes[node_id].texture.strides[0] = tex.strides[0];
    nodes[node_id].texture.strides[1] = tex.strides[1];
}

__global__ void update_octree_cuda_tensors(ArrayView<OctreeNodeCuda> nodes, ArrayView<int> node_ids,
                                           ArrayView<StaticDeviceTensor<float, 2>> tex, ArrayView<int4*> pos_ptr,
                                           ArrayView<int*> norm_ptr, ArrayView<int*> idx_ptr, int k)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= node_ids.size()) return;
    update_octree_cuda_tensors_impl(nodes, node_ids[id], tex[id], pos_ptr[id], norm_ptr[id], idx_ptr[id], k);
}

__global__ void update_octree_cuda_tensors(ArrayView<OctreeNodeCuda> nodes, int node_id,
                                           StaticDeviceTensor<float, 2> tex, int4* pos_ptr, int* norm_ptr, int* idx_ptr,
                                           int k)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 1) return;
    //    printf("pp:  %p, ip: %p, np: %p, n: %d, tp: %p\n", pos_ptr, idx_ptr, norm_ptr, nodes[node_id].point_cloud.n,
    //           tex.data);
    update_octree_cuda_tensors_impl(nodes, node_id, tex, pos_ptr, norm_ptr, idx_ptr, k);
}

__global__ void correct_indices(ArrayView<OctreeNodeCuda> nodes, int node_id, int k)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= k) return;

    //    if (node_id < 10 && id == 0)
    //    {
    //        printf("ptr: %p, index: %d\n", nodes[node_id].point_cloud.index, nodes[node_id].point_cloud.n - k + id);
    //    }

    int index                               = nodes[node_id].point_cloud.n - k + id;  // 200 - 100 + id -> [100, 199]
    nodes[node_id].point_cloud.index[index] = index;
}

__global__ void correct_all_indices(ArrayView<OctreeNodeCuda> nodes, int node_id)
{
    auto& node = nodes[node_id];

    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= node.point_cloud.Size()) return;

    //    if (node_id < 10 && id == 0)
    //    {
    //        printf("ptr: %p, index: %d\n", nodes[node_id].point_cloud.index, nodes[node_id].point_cloud.n - k + id);
    //    }

    nodes[node_id].point_cloud.index[id] = id;
}

// dis is set to 1 in preprocessing but i think 0.5 might be better for us to keep it closer to the original point
__global__ void jitter_positions(ArrayView<OctreeNodeCuda> nodes, int node_id, int k, ArrayView<float> point_radius,
                                 ArrayView<vec3> random_vecs, float dis = 0.5f)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= k) return;

    int point_index = nodes[node_id].point_cloud.n - k + id;  // 200 - 100 + id -> [100, 199]
    CUDA_KERNEL_ASSERT(point_index < nodes[node_id].point_cloud.Size());
    vec3 p;
    vec3 n;
    float drop_out_radius;
    //    printf("nid: %d, point_index: %d, pcn: %d, k: %d, id: %d\n", node_id, point_index,
    //    nodes[node_id].point_cloud.n, k,
    //           id);
    thrust::tie(p, n, drop_out_radius) = nodes[node_id].point_cloud.GetPoint(point_index);

    vec3 best_p    = vec3(0, 0, 0);
    float best_dis = 0;

    mat3 T = onb(n);

    // p += T.col(0) * Random::sampleDouble(0, r * 0.25) + T.col(1) * Random::sampleDouble(0, r * 0.25);

    vec2 rand = vec2(random_vecs[id].x(), random_vecs[id].y());
    vec3 t    = T.col(0) * rand.x() + T.col(1) * rand.y();
    // TODO: i should update the point radius of the old and new points to a feasible value.
    //  for point radius calculation, see SceneData.cpp:483
    vec3 p2                                          = p + dis * point_radius[id] * t * random_vecs[id].z();
    vec4 new_pos                                     = vec4(p2.x(), p2.y(), p2.z(), drop_out_radius);
    nodes[node_id].point_cloud.position[point_index] = *reinterpret_cast<int4*>(&new_pos);
}

void PointRendererCache::accumulate_gradient(int node_id, torch::Tensor& grad)
{
    auto& node          = info->scene->octree->bfs_tree[node_id].second;
    auto grad_per_point = torch::sum(torch::abs(grad), 0);
    if (!node->gradient_sum.defined())
    {
        node->gradient_sum = torch::zeros_like(grad_per_point, c10::requires_grad(false));
    }
    node->gradient_sum += grad_per_point / info->scene->params->optimizer_params.grow_points_accumulate;
}

void PointRendererCache::duplicate_bad_points()
{
    //    auto& frame = info->scene->scene->frames[0];
    //    auto& frame = info->images[0];
    auto& frame = info->scene->scene->frames[info->scene->params->train_params.frame_id_for_rendering_duplicates];
    std::cout << "rendering duplicated points from position of: " << frame.target_file << std::endl;
    //    auto& fd     = info->images.front();
    int h        = frame.h;
    int w        = frame.w;
    auto out_tex = torch::zeros({3, h, w}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));

    for (int i = 0; i < info->scene->octree_cuda->num_nodes; ++i)
    {
        int k = duplicate_bad_points(i);
        if (k == 0)
        {
            continue;
        }
        render_duplicated_points(out_tex, i, k, frame);
    }

    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    auto img         = Saiga::TensorToImage<ucvec3>(out_tex);
    std::string path = info->scene->octree->params->train_params.full_experiment_dir + "/duplications/";
    if (!std::filesystem::exists(path))
    {
        std::filesystem::create_directory(path);
    }
    std::stringstream ss;
    ss << std::setw(4) << std::setfill('0') << epoch;
    std::string ep        = ss.str();
    std::string file_path = path + "/" + ep + ".png";
    img.save(file_path);
}

int PointRendererCache::duplicate_bad_points(int node_id)
{
    auto& node = info->scene->octree->bfs_tree[node_id].second;
    //    int k      = std::max(1, std::min(128, node->point_cloud_cuda->Size() / 100));
    int point_count_to_consider = node->point_cloud_cuda->Size();
    if (node->point_count_at_epoch.size() > 0)
    {
        point_count_to_consider = node->point_count_at_epoch[0].second;
    }
    for (int i = 1; i < node->point_count_at_epoch.size(); ++i)
    {
        if (PointRendererCache::epoch - 10000 > node->point_count_at_epoch[i].first)
        {
            point_count_to_consider = node->point_count_at_epoch[i].second;
        }
        else
        {
            break;
        }
    }
    int k = std::max(1.0f, point_count_to_consider * info->scene->params->optimizer_params.grow_points_factor);
    if (!node->gradient_sum.defined())
    {
        return 0;
    }
    auto grad_per_point                    = node->gradient_sum;
    torch::Tensor selected_point_gradients = grad_per_point.index({torch::indexing::Slice(0, point_count_to_consider)});

    // TODO: accumulate grad_per_point over 5 epochs, evaluate, wait 20 epochs to stabilize and repeat by accumulating,
    //  evaluating,...
    auto top_k              = torch::topk(selected_point_gradients, k, 0);
    torch::Tensor indices   = std::get<1>(top_k);
    torch::Tensor grad_sums = std::get<0>(top_k);

    bool discard_all = false;
    if (discard_all)
    {
        float largest_grad_sum = grad_sums[0].item<float>();
        float kth_grad_sum     = grad_sums[k - 1].item<float>();
        if (largest_grad_sum < 1e-8 || kth_grad_sum < 1e-8)
        {
            // TODO: maybe dont reset so after the next accumulation, we may reach the threshold? But the threshold is
            // so
            //  low that we don't really care to duplicate the points with such a small grad, do we?
            node->gradient_sum = torch::zeros({node->texture->texture.size(1)}, c10::requires_grad(false)).cuda();
            return 0;
        }
    }
    else
    {
        float largest_grad_sum = grad_sums[0].item<float>();
        float kth_grad_sum     = grad_sums[k - 1].item<float>();
        if (kth_grad_sum <= info->scene->params->optimizer_params.grow_points_min_grad_sum)
        {
            torch::Tensor mask = grad_sums > info->scene->params->optimizer_params.grow_points_min_grad_sum;
            torch::Tensor filtered_grad_sums = grad_sums.masked_select(mask);
            torch::Tensor filtered_indices   = indices.masked_select(mask);
            if (filtered_grad_sums.size(0) == 0)
            {
                node->gradient_sum = torch::zeros({node->texture->texture.size(1)}, c10::requires_grad(false)).cuda();
                return 0;
            }
            grad_sums = filtered_grad_sums;
            indices   = filtered_indices;
            k         = grad_sums.size(0);
        }
    }

    if (node->params->optimizer_params.texture_optimizer == "adam")
    {
        if (node->optim)
        {
            node->optim->appendToInternalState(0, node->point_cloud_cuda->Size() + k);
        }
    }


    //    auto top_grad                      = grad.index_select(1, indices); // not needed i think
    auto top_tex  = node->texture->texture.index_select(1, indices);
    auto top_pos  = node->point_cloud_cuda->t_position.index_select(0, indices);
    auto top_norm = node->point_cloud_cuda->t_normal.index_select(0, indices);
    auto top_idx  = node->point_cloud_cuda->t_index.index_select(0, indices);

    auto new_tex  = torch::cat({node->texture->texture, top_tex}, 1);
    auto new_pos  = torch::cat({node->point_cloud_cuda->t_position, top_pos}, 0);
    auto new_norm = torch::cat({node->point_cloud_cuda->t_normal, top_norm}, 0);
    auto new_idx  = torch::cat({node->point_cloud_cuda->t_index, top_idx}, 0);

    //    if (node_id == 0)
    //    {
    //        std::cout << std::endl << node_id << std::endl;
    //        PrintTensorInfo(node->point_cloud_cuda->t_index);
    //        std::cout << node->point_cloud_cuda->t_index.data_ptr<int>() << std::endl;
    //    }

    {
        torch::NoGradGuard no_grad;
        node->texture->texture.set_(new_tex);
        node->point_cloud_cuda->t_position.set_(new_pos);
        node->point_cloud_cuda->t_normal.set_(new_norm);
        node->point_cloud_cuda->t_index.set_(new_idx);
    }

    std::vector<float> hv_point_radius_data;
    std::vector<vec3> hv_random_vec3;
    for (int i = 0; i < k; ++i)
    {
        int index = indices[i].item<int>();
        node->point_cloud.data.push_back(node->point_cloud.data[index]);
        node->point_cloud.color.push_back(node->point_cloud.color[index]);
        hv_point_radius_data.push_back(node->point_cloud.data[index][0]);
        vec2 pos_offset = vec2(Random::sampleDouble(-1, 1), Random::sampleDouble(-1, 1)).normalized();
        hv_random_vec3.emplace_back(pos_offset.x(), pos_offset.y(), Random::sampleDouble(0.25f, 1));
    }
    thrust::device_vector<float> dv_point_radius_data(hv_point_radius_data);
    thrust::device_vector<vec3> dv_random_vec3(hv_random_vec3);


    bool node_was_cpu = false;
    if (node->device.is_cpu())
    {
        node_was_cpu = true;
        node->to(torch::kCUDA);
    }

    int4* pos_ptr = (int4*)node->point_cloud_cuda->t_position.data_ptr<float>();
    int* norm_ptr = (int*)node->point_cloud_cuda->t_normal.data_ptr<int>();
    int* idx_ptr  = (int*)node->point_cloud_cuda->t_index.data_ptr<int>();

    //    if (node_id == 0)
    //    {
    //        std::cout << std::endl << node_id << std::endl;
    //        PrintTensorInfo(node->point_cloud_cuda->t_index);
    //        std::cout << node->point_cloud_cuda->t_index.data_ptr<int>() << std::endl;
    //    }

    if (node->device.is_cuda())
    {
        update_octree_cuda_tensors<<<1, 1>>>(info->scene->octree_cuda->d_nodes, node_id, node->texture->texture,
                                             pos_ptr, norm_ptr, idx_ptr, k);
        //        std::cout << "updated pointers" << std::endl;
        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
    }

    //    if (node_id == 0)
    //    {
    //        std::cout << std::endl << node_id << std::endl;
    //        PrintTensorInfo(node->point_cloud_cuda->t_index);
    //        std::cout << node->point_cloud_cuda->t_index.data_ptr<int>() << std::endl;
    //    }

    int c = iDivUp(k, default_block_size);
    correct_indices<<<c, default_block_size>>>(info->scene->octree_cuda->d_nodes, node_id, k);
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    //    if (node_id == 0)
    //    {
    //        std::cout << std::endl << node_id << std::endl;
    //        PrintTensorInfo(node->point_cloud_cuda->t_index);
    //        std::cout << node->point_cloud_cuda->t_index.data_ptr<int>() << std::endl;
    //    }

    jitter_positions<<<c, default_block_size>>>(info->scene->octree_cuda->d_nodes, node_id, k, dv_point_radius_data,
                                                dv_random_vec3);

    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    //    if (node_id == 0)
    //    {
    //        std::cout << std::endl << node_id << std::endl;
    //        PrintTensorInfo(node->point_cloud_cuda->t_index);
    //        std::cout << node->point_cloud_cuda->t_index.data_ptr<int>() << std::endl;
    //    }

    //    c = iDivUp(node->point_cloud_cuda->t_index.size(0), default_block_size);
    //    correct_indices<<<c, default_block_size>>>(info->scene->octree_cuda->d_nodes, node_id,
    //                                               node->point_cloud_cuda->t_index.size(0));
    //
    //    CUDA_SYNC_CHECK_ERROR();
    //    CHECK_CUDA_ERROR(cudaGetLastError());
    if (node_was_cpu)
    {
        node->to(torch::kCPU);
    }

    //    if (node_id == 0)
    //    {
    //        std::cout << std::endl << node_id << std::endl;
    //        PrintTensorInfo(node->point_cloud_cuda->t_index);
    //        std::cout << node->point_cloud_cuda->t_index.data_ptr<int>() << std::endl;
    //    }

    node->gradient_sum = torch::zeros({node->texture->texture.size(1)}, c10::requires_grad(false)).cuda();

    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    return k;
}


void PointRendererCache::push_descriptors_to_background(int node_id, float push_modifier)
{
    auto& node        = info->scene->octree->bfs_tree[node_id].second;
    bool node_was_cpu = false;
    if (node->device.is_cpu())
    {
        node_was_cpu = true;
        node->to(torch::kCUDA);
    }

    torch::cuda::synchronize();

    auto& bg        = info->scene->texture->background_color;
    float threshold = info->scene->params->optimizer_params.remove_background_points_threshold;
    //    std::cout << "texture: ";
    //    PrintTensorInfo(node->texture->texture);
    //    std::cout << "bg: ";
    //    PrintTensorInfo(bg);
    // Compute distances between each point and the given value
    torch::Tensor directions = node->texture->texture.t() - bg;
    //    std::cout << "directions: ";
    //    PrintTensorInfo(directions);
    torch::Tensor distances = torch::clamp_min(torch::sqrt(torch::sum(torch::pow(directions, 2), 1)), 1);
    //    std::cout << "distances: ";
    //    PrintTensorInfo(distances);
    torch::Tensor dir_normalized = directions.t() / distances;
    //    std::cout << "dir_normalized: ";
    //    PrintTensorInfo(dir_normalized);

    torch::Tensor new_texture_color =
        node->texture->texture -
        info->scene->params->optimizer_params.remove_background_points_push_factor * push_modifier * dir_normalized;
    //    std::cout << "new_texture_color: ";
    //    PrintTensorInfo(new_texture_color);

    {
        torch::NoGradGuard no_grad;
        node->texture->texture.set_(new_texture_color);
    }
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    torch::cuda::synchronize();
    //    node->to(torch::kCPU);
    //    node->to(torch::kCUDA);
    //    torch::cuda::synchronize();
    //    CUDA_SYNC_CHECK_ERROR();
    //    CHECK_CUDA_ERROR(cudaGetLastError());

    int4* pos_ptr = (int4*)node->point_cloud_cuda->t_position.data_ptr<float>();
    int* norm_ptr = (int*)node->point_cloud_cuda->t_normal.data_ptr<int>();
    int* idx_ptr  = (int*)node->point_cloud_cuda->t_index.data_ptr<int>();


    if (node->device.is_cuda())
    {
        update_octree_cuda_tensors<<<1, 1>>>(info->scene->octree_cuda->d_nodes, node_id, node->texture->texture,
                                             pos_ptr, norm_ptr, idx_ptr, 0);
        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
    }

    torch::cuda::synchronize();
    if (node_was_cpu)
    {
        node->to(torch::kCPU);
    }
    else
    {
        //        node->to(torch::kCPU);
        //        node->to(torch::kCUDA);
    }

    torch::cuda::synchronize();
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
}

void PointRendererCache::remove_background_points()
{
    if (info->scene->params->pipeline_params.enable_environment_map)
    {
        return;
    }
    for (int i = 0; i < info->scene->octree_cuda->num_nodes; ++i)
    {
        int k = remove_background_points(i);
    }
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
}

int PointRendererCache::remove_background_points(int node_id)
{
    auto& node        = info->scene->octree->bfs_tree[node_id].second;
    bool node_was_cpu = false;
    if (node->device.is_cpu())
    {
        node_was_cpu = true;
        node->to(torch::kCUDA);
    }

    torch::cuda::synchronize();

    auto& bg        = info->scene->texture->background_color;
    float threshold = info->scene->params->optimizer_params.remove_background_points_threshold;
    // Compute distances between each point and the given value
    torch::Tensor distances = torch::sqrt(torch::sum(torch::pow(node->texture->texture.t() - bg, 2), 1));

    // Create a mask based on the distances
    torch::Tensor mask = distances >= threshold;
    bool all_false     = mask.eq(0).all().item<bool>();
    if (all_false)
    {
        if (node_was_cpu)
        {
            node->to(torch::kCPU);
        }
        return 0;
    }
    torch::Tensor indices_to_keep = torch::nonzero(mask).squeeze();

    if (indices_to_keep.sizes().empty() || indices_to_keep.sizes().size() == 0)
    {
        if (node_was_cpu)
        {
            node->to(torch::kCPU);
        }
        return 0;
    }

    int num_previous_points = node->texture->texture.size(1);
    int num_new_points      = indices_to_keep.size(0);
    int num_removed_points  = num_previous_points - num_new_points;

    if (num_new_points == 0)
    {
        if (node_was_cpu)
        {
            node->to(torch::kCPU);
        }
        return 0;
    }
    if (num_removed_points == 0)
    {
        if (node_was_cpu)
        {
            node->to(torch::kCPU);
        }
        return 0;
    }

    {
        torch::NoGradGuard no_grad;
        // Filter out points based on the mask
        auto remove_selected = [&](torch::Tensor& t, int dim)
        {
            auto values_keep = t.index_select(dim, indices_to_keep.squeeze().to(t.device()));
            t.set_(values_keep);
        };

        if (node->params->optimizer_params.texture_optimizer == "adam")
        {
            if (node->optim)
            {
                node->optim->shrinkInternalState(0, indices_to_keep);
            }
        }

        if (node->texture->texture.defined())
        {
            remove_selected(node->texture->texture, 1);
        }
        else
        {
            std::cerr << "TENSOR NOT DEFINED? texture" << std::endl;
            return 0;
        }
        if (node->point_cloud_cuda->t_position.defined())
        {
            remove_selected(node->point_cloud_cuda->t_position, 0);
        }
        else
        {
            std::cerr << "TENSOR NOT DEFINED? t_position" << std::endl;
            return 0;
        }
        if (node->point_cloud_cuda->t_normal.defined())
        {
            remove_selected(node->point_cloud_cuda->t_normal, 0);
        }
        else
        {
            std::cerr << "TENSOR NOT DEFINED? t_normal" << std::endl;
            return 0;
        }
        if (node->point_cloud_cuda->t_index.defined())
        {
            remove_selected(node->point_cloud_cuda->t_index, 0);
        }
        else
        {
            std::cerr << "TENSOR NOT DEFINED? t_index" << std::endl;
            return 0;
        }
        if (info->scene->params->optimizer_params.grow_points)
        {
            if (node->gradient_sum.defined())
            {
                remove_selected(node->gradient_sum, 0);
            }
            else
            {
                std::cerr << "TENSOR NOT DEFINED? gradient_sum" << std::endl;
                return 0;
            }
        }
    }

    std::vector<vec4> new_data;
    std::vector<vec4> new_color;
    for (int i = 0; i < num_new_points; ++i)
    {
        int index = indices_to_keep[i].item<int>();
        new_data.push_back(node->point_cloud.data[index]);
        new_color.push_back(node->point_cloud.color[index]);
        if (index != i)
        {
            int p = 0;
        }
    }
    node->point_cloud.data  = new_data;
    node->point_cloud.color = new_color;

    SAIGA_ASSERT(node->point_cloud.data.size() == node->point_cloud.color.size());
    SAIGA_ASSERT(node->texture->texture.size(1) == node->point_cloud_cuda->t_position.size(0));
    SAIGA_ASSERT(node->texture->texture.size(1) == node->point_cloud_cuda->t_normal.size(0));
    SAIGA_ASSERT(node->texture->texture.size(1) == node->point_cloud_cuda->t_index.size(0));

    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    torch::cuda::synchronize();
    node->to(torch::kCPU);
    node->to(torch::kCUDA);
    torch::cuda::synchronize();
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    int4* pos_ptr = (int4*)node->point_cloud_cuda->t_position.data_ptr<float>();
    int* norm_ptr = (int*)node->point_cloud_cuda->t_normal.data_ptr<int>();
    int* idx_ptr  = (int*)node->point_cloud_cuda->t_index.data_ptr<int>();


    if (node->device.is_cuda())
    {
        update_octree_cuda_tensors<<<1, 1>>>(info->scene->octree_cuda->d_nodes, node_id, node->texture->texture,
                                             pos_ptr, norm_ptr, idx_ptr, -num_removed_points);
        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
    }


    int c = iDivUp(num_new_points, default_block_size);
    correct_all_indices<<<c, default_block_size>>>(info->scene->octree_cuda->d_nodes, node_id);
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    torch::cuda::synchronize();
    if (node_was_cpu)
    {
        node->to(torch::kCPU);
    }
    else
    {
        //        node->to(torch::kCPU);
        //        node->to(torch::kCUDA);
    }

    torch::cuda::synchronize();
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    return num_removed_points;
}

__global__ void RenderGradientToImage(StaticDeviceTensor<float, 3> out_texture, ArrayView<OctreeNodeCuda> nodes,
                                      int node_id, ReducedImageInfo cam, int k)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= k) return;
    int point_index = nodes[node_id].point_cloud.n - k + id;

    vec2 ip;
    float z;
    float radius_pixels;

    vec3 position;
    vec3 normal;
    vec2 image_p_a;
    vec2 uip;
    vec2 cip;
    float drop_out_radius;

    Sophus::SE3f V                                 = d_render_params.Pose(cam.image_index);
    thrust::tie(position, normal, drop_out_radius) = nodes[node_id].point_cloud.GetPoint(point_index);

    if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
    {
        auto [K, distortion]      = d_render_params.PinholeIntrinsics(cam.camera_index);
        thrust::tie(image_p_a, z) = ProjectPointPinhole(position, normal, V, K, distortion,
                                                        d_render_params.check_normal, d_render_params.dist_cutoff);
    }
    else if (cam.camera_model_type == CameraModel::OCAM)
    {
        auto [aff, poly] = d_render_params.OcamIntrinsics(cam.camera_index);
        thrust::tie(image_p_a, z) =
            ProjectPointOcam(position, normal, V, aff, poly, d_render_params.check_normal, d_render_params.dist_cutoff);
    }

    if (z == 0) return;
    ip = cam.crop_transform.normalizedToImage(image_p_a);


    ivec2 p_imgi = ivec2(__float2int_rn(ip(0)), __float2int_rn(ip(1)));

    // Check in image
    if (!out_texture.Image().inImage2(p_imgi(1), p_imgi(0))) return;


    out_texture(0, p_imgi(1), p_imgi(0)) = 1;
    out_texture(1, p_imgi(1), p_imgi(0)) = 1;
    out_texture(2, p_imgi(1), p_imgi(0)) = 1;
}

void PointRendererCache::render_duplicated_points(torch::Tensor out_tex, int node_id, int k, ReducedImageInfo& cam)
{
    int c = iDivUp(k, default_block_size);
    RenderGradientToImage<<<c, default_block_size>>>(out_tex, info->scene->octree_cuda->d_nodes, node_id, cam, k);
}

void PointRendererCache::manageNodeMemoryDevice()
{
    SAIGA_OPTIONAL_TIME_MEASURE("manageNodeMemoryDevice", info->timer_system);
    std::vector<bool> was_uploaded;
    was_uploaded.reserve(info->scene->octree->bfs_tree.size());
    std::atomic_int counter            = 0;
    std::atomic_int counter_downloaded = 0;
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Move data", info->timer_system);
        // #pragma omp parallel for
        for (int i = 0; i < info->scene->octree->bfs_tree.size(); ++i)
        {
            auto& on = info->scene->octree->bfs_tree[i].second;
            //        if (i == 0)
            //        {
            //            int4* pos_ptr                 = (int4*)on->point_cloud_cuda->t_position.data_ptr<float>();
            //            int* norm_ptr                 = (int*)on->point_cloud_cuda->t_normal.data_ptr<int>();
            //            int* idx_ptr                  = (int*)on->point_cloud_cuda->t_index.data_ptr();
            //            int* idx_ptr_int              = (int*)on->point_cloud_cuda->t_index.data_ptr<int>();
            //            on->point_cloud_cuda->t_index = on->point_cloud_cuda->t_index.to(torch::kCUDA);
            //            std::cout << std::endl
            //                      << "pos_ptr: " << pos_ptr << ", norm_ptr: " << norm_ptr << ", idx_ptr: " << idx_ptr
            //                      << ", idxi_ptr: " << idx_ptr_int << std::endl;
            //        }
            if (info->scene->octree_cuda->hv_visible_particle_counts[i] > 0)
            {
                if (!on->device.is_cuda())
                {
                    // TODO: replace 0 with proper device id
                    torch::Device device(torch::kCUDA, 0);
                    on->to(device, true);
                    was_uploaded[i] = true;
                    counter++;
                }
                else
                {
                    was_uploaded[i] = false;
                }
            }
            else
            {
                if (!on->device.is_cpu() && !info->scene->params->render_params.keep_nodes_on_gpu)
                {
                    on->to(torch::kCPU, true);
                    counter_downloaded++;
                }
                was_uploaded[i] = false;
            }
        }
    }
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Sync", info->timer_system);
        torch::cuda::synchronize();
        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
    }
    // TODO: do we actually need this or is the cache automatically cleared if we use more memory? ALSO: this is SLOW!!
    if (counter_downloaded > 0)
    {
        //        c10::cuda::CUDACachingAllocator::emptyCache();
    }

    //    std::cout << "counter: " << counter << std::endl;
    //    std::cout << "device node[1]: " << info->scene->octree->bfs_tree[1].second->device << std::endl;
    //    std::cout << "device node[1].texture: " << info->scene->octree->bfs_tree[1].second->texture->texture.device()
    //              << std::endl;
    //    std::cout << "device node[1].point_cloud_cuda: "
    //              << info->scene->octree->bfs_tree[1].second->point_cloud_cuda->t_position.device() << std::endl;
    if (counter == 0)
    {
        return;
    }

    {
        SAIGA_OPTIONAL_TIME_MEASURE("Update Pointers", info->timer_system);
        std::vector<int> node_ids;
        node_ids.reserve(counter);
        std::vector<int4*> pos_ptrs;
        pos_ptrs.reserve(counter);
        std::vector<int*> norm_ptrs;
        norm_ptrs.reserve(counter);
        std::vector<int*> idx_ptrs;
        idx_ptrs.reserve(counter);
        std::vector<StaticDeviceTensor<float, 2>> textures;
        textures.reserve(counter);
#pragma omp parallel for
        for (int i = 0; i < info->scene->octree->bfs_tree.size(); ++i)
        {
            auto& on = info->scene->octree->bfs_tree[i].second;
            if (was_uploaded[i])
            {
                int4* pos_ptr    = (int4*)on->point_cloud_cuda->t_position.data_ptr<float>();
                int* norm_ptr    = (int*)on->point_cloud_cuda->t_normal.data_ptr<int>();
                int* idx_ptr     = (int*)on->point_cloud_cuda->t_index.data_ptr();
                int* idx_ptr_int = (int*)on->point_cloud_cuda->t_index.data_ptr<int>();
#pragma omp critical
                {
                    node_ids.push_back(i);
                    pos_ptrs.push_back(pos_ptr);
                    norm_ptrs.push_back(norm_ptr);
                    idx_ptrs.push_back(idx_ptr_int);
                    textures.push_back(on->texture->texture);
                }
                if (i == 0)
                {
                    std::cout << std::endl
                              << "pos_ptr: " << pos_ptr << ", norm_ptr: " << norm_ptr << ", idx_ptr: " << idx_ptr
                              << ", idxi_ptr: " << idx_ptr_int << std::endl;
                }
            }
        }
        thrust::device_vector<int> dv_node_ids(node_ids);
        thrust::device_vector<int4*> dv_pos_ptrs(pos_ptrs);
        thrust::device_vector<int*> dv_norm_ptrs(norm_ptrs);
        thrust::device_vector<int*> dv_idx_ptrs(idx_ptrs);
        thrust::device_vector<StaticDeviceTensor<float, 2>> dv_textures(textures);

        int c = iDivUp(counter.load(), default_block_size);
        update_octree_cuda_tensors<<<c, default_block_size>>>(info->scene->octree_cuda->d_nodes, dv_node_ids,
                                                              dv_textures, dv_pos_ptrs, dv_norm_ptrs, dv_idx_ptrs, 0);

        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
        //     use this for debugging if anything is on the wrong device
        //        for (int i = 0; i < info->scene->octree->bfs_tree.size(); ++i)
        //        {
        //            auto& on = info->scene->octree->bfs_tree[i].second;
        //            auto d_o = on->device;
        //            auto d_p = on->point_cloud_cuda->t_position.device();
        //            auto d_n = on->point_cloud_cuda->t_normal.device();
        //            auto d_i = on->point_cloud_cuda->t_index.device();
        //            auto d_t = on->texture->texture.device();
        //            if (d_o.type() != d_p.type())
        //            {
        //                std::cerr << std::endl
        //                          << "p: TENSORS ARE NOT ON THE SAME DEVICE FOR NODE " << i << ", d_o: " << d_o.type()
        //                          << ", d_p: " << d_p.type() << std::endl;
        //            }
        //            if (d_o.type() != d_n.type())
        //            {
        //                std::cerr << std::endl
        //                          << "n: TENSORS ARE NOT ON THE SAME DEVICE FOR NODE " << i << ", d_o: " << d_o.type()
        //                          << ", d_n: " << d_n.type() << std::endl;
        //            }
        //            if (d_o.type() != d_i.type())
        //            {
        //                std::cerr << std::endl
        //                          << "i: TENSORS ARE NOT ON THE SAME DEVICE FOR NODE " << i << ", d_o: " << d_o.type()
        //                          << ", d_i: " << d_i.type() << std::endl;
        //            }
        //            if (d_o.type() != d_t.type())
        //            {
        //                std::cerr << std::endl
        //                          << "t: TENSORS ARE NOT ON THE SAME DEVICE FOR NODE " << i << ", d_o: " << d_o.type()
        //                          << ", d_t: " << d_t.type() << std::endl;
        //            }
        //            if (on->point_cloud_cuda->t_index.max().item().toInt() >= on->texture->texture.size(1))
        //            {
        //                std::cout << std::endl
        //                          << i << " " << on->point_cloud_cuda->t_index.size(0) << " " <<
        //                          on->texture->texture.size(1)
        //                          << std::endl;
        //                PrintTensorInfo(on->point_cloud_cuda->t_index);
        //                SAIGA_ASSERT(on->point_cloud_cuda->t_index.max().item().toInt() <
        //                on->texture->texture.size(1));
        //            }
        //        }
    }
}

__device__ bool node_in_frustum(OctreeNodeCuda& node, ReducedImageInfo& cam, ArrayView<float> screen_sizes,
                                int screen_size_cutoff = 10000, int node_id = 0)
{
    float z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    //    vec8 z;
    vec3 normal(0, 1, 0);
    Sophus::SE3f V = d_render_params.Pose(cam.image_index);
    vec3 cam_pos   = V.translation();
    vec2 ic[8];
    float screen_size;

    //    printf("V: %f %f %f %f %f %f %f\n", V.params()[0], V.params()[1], V.params()[2], V.params()[3], V.params()[4],
    //           V.params()[5], V.params()[6]);
    //    printf("cam_pos: %f %f %f \n", cam_pos[0], cam_pos[1], cam_pos[2]);

    ImageDimensions img = d_render_params.depth[0].Image();
    float minx = img.w + 1, miny = img.h + 1, maxx = -1, maxy = -1;

    if (cam.camera_model_type == CameraModel::PINHOLE_DISTORTION)
    {
        auto [K, distortion] = d_render_params.PinholeIntrinsics(cam.camera_index);
        //        if (node.parent == -1)
        //        {
        //            vec8 dis = distortion.Coeffs();
        //            printf("dis: %f %f %f %f %f %f %f %f\n", dis[0], dis[1], dis[2], dis[3], dis[4], dis[5], dis[6],
        //            dis[7]);
        //            // -0.079732 0.088642 -0.023556 0.000000 0.000000 0.000000 -0.000427 -0.000534
        //        }
        for (int i = 0; i < 8; ++i)
        {
            vec3 cp = node.cornerPoint(i);
            thrust::tie(ic[i], z[i]) =
                ProjectPointPinhole(cp, normal, V, K, distortion, false, d_render_params.dist_cutoff, false);

            //            printf("z[%d] = %.4f \t ic[%d] = (%.4f, %.4f) \t cp = (%.4f, %.4f, %.4f) \n", i, z[i], i,
            //            ic[i].x(),
            //                   ic[i].y(), cp.x(), cp.y(), cp.z());
        }
    }
    else if (cam.camera_model_type == CameraModel::OCAM)
    {
        auto [aff, poly] = d_render_params.OcamIntrinsics(cam.camera_index);

        for (int i = 0; i < 8; ++i)
        {
            vec3 cp                  = node.cornerPoint(i);
            thrust::tie(ic[i], z[i]) = ProjectPointOcam(cp, normal, V, aff, poly, false, d_render_params.dist_cutoff);
            minx                     = min(minx, ic[i].x());
            miny                     = min(miny, ic[i].y());
            maxx                     = max(maxx, ic[i].x());
            maxy                     = max(maxy, ic[i].y());
        }
        // TODO: do not just take the bounding box but calculate how far at the egde of the rendered sphere the points
        //  are. if they are too far outside, dont take them => automatic ocam edge LOD
        screen_size = (maxx - minx) * (maxy - miny);
    }
    //    printf("screen_size: %f\n", screen_size);

    bool all_behind_cam = true;
    bool all_left       = true;
    bool all_right      = true;
    bool all_above      = true;
    bool all_below      = true;
    for (int i = 0; i < 8; ++i)
    {
        //        printf("z[%d] = %f, \t %d\n", i, 0.0f, all_behind_cam);
        vec2 ip        = cam.crop_transform.normalizedToImage(ic[i]);
        all_left       = all_left && (ip.x() < 0);
        all_right      = all_right && (ip.x() > img.width);
        all_above      = all_above && (ip.y() > img.height);
        all_below      = all_below && (ip.y() < 0);
        all_behind_cam = all_behind_cam && (z[i] <= 0);

        minx = min(minx, ip.x());
        miny = min(miny, ip.y());
        maxx = max(maxx, ip.x());
        maxy = max(maxy, ip.y());
        //        printf("z[%d] = %.4f \t ip[%d] = (%.4f, %.4f) \t bools: %d %d %d %d %d \n", i, z[i], i, ip.x(),
        //        ip.y(),
        //               all_left, all_right, all_above, all_below, all_behind_cam);
    }
    // this is probably a bad idea because if a node slowly moves off-screen without yet being totally off-screen, this
    // would probably make it disappear:
    //            minx = max(0.0f, minx);
    //            miny = max(0.0f, miny);
    //            maxx = min(float(img.w), maxx);
    //            maxy = min(float(img.h), maxy);

    // TODO: do not just take the bounding box but calculate how far at the egde of the rendered sphere the points are.
    //  if they are too far outside, dont take them => automatic ocam edge LOD
    screen_size = (maxx - minx) * (maxy - miny);

    //    bool intersects_bounds = !all_left && !all_right && !all_above && !all_below && !all_behind_cam;
    bool out_of_view = all_left || all_right || all_above || all_below || all_behind_cam;
    bool big_enough  = screen_size > screen_size_cutoff;
    //    big_enough             = true;

    //    if (out_of_view)
    //    {
    //        printf("bools: %d %d %d %d %d %p\n", all_left, all_right, all_above, all_below, all_behind_cam, &node);
    //    }
    //    if (all_left)
    //    {
    //        printf("all_left: %d %p\n", all_left, &node);
    //    }
    //    if (all_right)
    //    {
    //        printf("all_right: %d %p\n", all_right, &node);
    //    }
    //    if (all_above)
    //    {
    //        printf("all_above: %d %p\n", all_above, &node);
    //    }
    //    if (all_below)
    //    {
    //        printf("all_below: %d %p\n", all_below, &node);
    //    }
    //    if (all_behind_cam)
    //    {
    //        printf("all_behind_cam: %d %p\n", all_behind_cam, &node);
    //    }
    //    if(!big_enough) {
    //        printf("!big_enough: %d %p\n", !big_enough, &node);
    //    }
    bool visible          = !out_of_view && big_enough;
    screen_sizes[node_id] = visible ? screen_size : 0;
    node.screen_size      = visible ? screen_size : 0;
    return visible;
}

__global__ void is_visible_kernel(ArrayView<OctreeNodeCuda> nodes, int layer_start, int node_count,
                                  ReducedImageInfo cam, ArrayView<float> screen_sizes, int screen_size_cutoff = 10000)
{
    uint id  = blockIdx.x * blockDim.x + threadIdx.x;
    uint idx = id + layer_start;
    if (id >= node_count) return;

    OctreeNodeCuda& node = nodes[idx];
    if (node.parent == -1)
    {
        node.is_visible = true;
        //        bool base       = node_in_frustum(node, cam);
    }
    else if (nodes[node.parent].is_visible)
    {
        node.is_visible = node_in_frustum(node, cam, screen_sizes, screen_size_cutoff);
        //        node.is_visible = true;
        //        if (node.is_visible)
        //        {
        //            printf("Node %d is visible and has %d particles.\n", idx, node.point_cloud.Size());
        //        } else {
        //            printf("Node %d is NOT visible and has %d particles.\n", idx, node.point_cloud.Size());
        //        }
    }
    else
    {
        //        printf("parent not visible %p", &node);
        node.is_visible = false;
    }
}

__global__ void is_visible_kernel_no_parent_check(ArrayView<OctreeNodeCuda> nodes, int node_count, ReducedImageInfo cam,
                                                  ArrayView<float> screen_sizes, ArrayView<int> node_ids,
                                                  int screen_size_cutoff = 10000)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= node_count) return;

    OctreeNodeCuda& node = nodes[id];

    node.is_visible = node_in_frustum(node, cam, screen_sizes, screen_size_cutoff, id);
    node_ids[id]    = id;

    if (node.parent == -1)
    {
        node.is_visible  = true;
        node.screen_size = 1e10;
    }
}

__global__ void get_particle_counts_for_sorted_nodes(ArrayView<OctreeNodeCuda> nodes, ArrayView<int> node_ids,
                                                     ArrayView<int> particle_counts)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nodes.size()) return;

    int nid             = node_ids[id];
    particle_counts[id] = nodes[nid].point_cloud.n;
}

__global__ void set_visibility_for_budget(ArrayView<OctreeNodeCuda> nodes, ArrayView<int> node_ids,
                                          ArrayView<int> accumulated_particle_counts, int point_budget)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nodes.size()) return;

    int nid = node_ids[id];
    if (accumulated_particle_counts[id + 1] > point_budget && nid > 0)
    {
        nodes[nid].is_visible = false;
    }
}

__global__ void set_visible(ArrayView<OctreeNodeCuda> nodes, int node_id, bool visible)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 1) return;

    nodes[node_id].is_visible = visible;
}

__global__ void set_screen_size(ArrayView<OctreeNodeCuda> nodes, int node_id, float screen_size)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 1) return;

    nodes[node_id].screen_size = 0;
}

void OctreeCuda::getVisible(int batch, NeuralRenderInfo* info)
{
    SAIGA_OPTIONAL_TIME_MEASURE("getVisible" + std::to_string(batch), info->timer_system);

    auto cam = info->images[batch];
    SAIGA_ASSERT(cam.camera_index >= 0 && cam.image_index >= 0);

    float ssco = info->scene->params->render_params.screen_size_cutoff;

    // The new method does the calculation for all nodes instead of layer by layer.
    // This is faster for a low amount of nodes because only one kernel is called and no synchronization has to be done.
    // However, I think that for a large amount of nodes, it could be faster to use the old method, as that skips some
    // nodes.

    bool new_method = true;
    if (new_method)
    {
        int c = iDivUp(num_nodes, default_block_size);
        is_visible_kernel_no_parent_check<<<c, default_block_size>>>(d_nodes, num_nodes, cam, dv_screen_sizes,
                                                                     dv_node_ids_to_sort, ssco);

        if (point_budget != -1)
        {
            thrust::sort_by_key(dv_screen_sizes.begin(), dv_screen_sizes.end(), dv_node_ids_to_sort.begin(),
                                thrust::greater<int>());
            get_particle_counts_for_sorted_nodes<<<c, default_block_size>>>(d_nodes, dv_node_ids_to_sort,
                                                                            dv_visible_particle_counts);
            thrust::inclusive_scan(thrust::device, dv_visible_particle_counts.begin(), dv_visible_particle_counts.end(),
                                   dv_start_address.begin() + 1);
            set_visibility_for_budget<<<c, default_block_size>>>(d_nodes, dv_node_ids_to_sort, dv_start_address,
                                                                 point_budget);
        }

        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
        if (limit_layers)
        {
            for (int i = 0; i < num_nodes; ++i)
            {
                int layer = info->scene->octree->bfs_tree[i].first;
                if (layer == render_layer)
                {
                    set_visible<<<1, 1>>>(d_nodes, i, true);
                }
                else if (render_layer_and_parents && layer < render_layer)
                {
                    set_visible<<<1, 1>>>(d_nodes, i, true);
                }
                else if (render_layer_and_children && layer > render_layer)
                {
                    set_visible<<<1, 1>>>(d_nodes, i, true);
                }
                else
                {
                    set_visible<<<1, 1>>>(d_nodes, i, false);
                }
                if (i == 0 && render_layer != 0 && !render_layer_and_parents)
                {
                    set_visible<<<1, 1>>>(d_nodes, i, true);
                    set_screen_size<<<1, 1>>>(d_nodes, i, 0);
                }
            }
        }
    }
    else
    {
        for (int i = 0; i < layers; ++i)
        {
            int c = iDivUp(h_nodes_in_layer[i], default_block_size);
            if (c == 0)
            {
                continue;
            }

            is_visible_kernel<<<c, default_block_size>>>(d_nodes, h_layer_start_index[i], h_nodes_in_layer[i], cam,
                                                         dv_screen_sizes, screen_size_cutoff);

            // need to sync because I want the results before I work on the nex layer
            CUDA_SYNC_CHECK_ERROR();
            CHECK_CUDA_ERROR(cudaGetLastError());
        }
    }
}

__global__ void copy_visible_kernel(ArrayView<OctreeNodeCuda> nodes, int node, ArrayView<bool> out_vis)
{
    out_vis[0] = nodes[node].is_visible;
}

bool OctreeCuda::getNodeVisible(int batch, int node, NeuralRenderInfo* info)
{
    auto cam = info->images[batch];
    SAIGA_ASSERT(cam.camera_index >= 0 && cam.image_index >= 0);
    is_visible_kernel<<<1, 1>>>(d_nodes, node, 1, cam, dv_screen_sizes);
    thrust::device_vector<bool> dv_vis(1);
    copy_visible_kernel<<<1, 1>>>(d_nodes, node, dv_vis);
    bool h_vis;
    thrust::copy(dv_vis.begin(), dv_vis.end(), &h_vis);

    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    return h_vis;
}