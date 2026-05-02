/**
 * Copyright (c) 2021 Darius Rückert
 * Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "RenderInfo.h"

#include "PointRenderer.h"

TORCH_LIBRARY(sdfgergsd, m)
{
    std::cout << "register neural render info" << std::endl;
    m.class_<NeuralRenderInfo>("NeuralRenderInfo").def(torch::init());
}



std::vector<torch::Tensor> BlendPointCloud(NeuralRenderInfo* info)
{
    torch::intrusive_ptr<NeuralRenderInfo> render_data = torch::make_intrusive<NeuralRenderInfo>(*info);

    SAIGA_ASSERT(render_data->scene);
    SAIGA_ASSERT(render_data->scene->texture);

    return torch::autograd::PointRender::apply(
        render_data->scene->texture->texture, render_data->scene->texture->background_color,
        render_data->scene->point_cloud_cuda->t_position, render_data->scene->poses->tangent_poses,
        render_data->scene->intrinsics->intrinsics, torch::IValue(render_data));
}

namespace torch::autograd
{
variable_list PointRender::forward(AutogradContext* ctx, Variable texture, Variable background_color, Variable points,
                                   Variable pose_tangents, Variable intrinsics, IValue info)
{
    ctx->saved_data["render_info"] = info;

    auto [color, mask] = BlendPointCloudForward(ctx, info.toCustomClass<NeuralRenderInfo>().get());
    color.insert(color.end(), mask.begin(), mask.end());
    return color;
}

variable_list PointRender::backward(AutogradContext* ctx, variable_list grad_output)
{
    IValue info  = ctx->saved_data["render_info"];
    auto in      = info.toCustomClass<NeuralRenderInfo>().get();
    auto derives = BlendPointCloudBackward(ctx, in, grad_output);

    // With enviroment map we have <num_layers> additonal inputs because we render them first
    // TODO: maybe move env-map computation into rendering kernel
    int expected_output = 5;
    // CHECK_EQ(derives.size(), expected_output);

    // The last empty grad is for the 'IValue info' of the forward function
    derives.push_back(Variable());

    return derives;
}
}  // namespace torch::autograd



std::vector<torch::Tensor> BlendPointCloudOctree(NeuralRenderInfo* info)
{
    torch::intrusive_ptr<NeuralRenderInfo> render_data = torch::make_intrusive<NeuralRenderInfo>(*info);

    SAIGA_ASSERT(render_data->scene);
    SAIGA_ASSERT(render_data->scene->texture);

    return torch::autograd::PointRenderOctree::apply(
        render_data->scene->texture->background_color, render_data->scene->poses->tangent_poses,
        render_data->scene->intrinsics->intrinsics, torch::IValue(render_data));
}


namespace torch::autograd
{
variable_list PointRenderOctree::forward(AutogradContext* ctx, Variable background_color, Variable pose_tangents,
                                         Variable intrinsics, IValue inf)
{
    // Iterate over all batches
    //   Iterate over all visible octree nodes
    //      render scene with points from node

    ctx->saved_data["render_info"] = inf;
    auto info                      = inf.toCustomClass<NeuralRenderInfo>().get();

    if (ImGui::GetCurrentContext())
    {
        auto dis = info->scene->intrinsics->DownloadDistortion()[0];
        auto K   = info->scene->intrinsics->DownloadK()[0];

        if (info->params.cam_offset.ofx == 0 && info->params.cam_offset.ofy == 0 && info->params.cam_offset.ocx == 0 &&
            info->params.cam_offset.ocy == 0 && info->params.cam_offset.os == 0)
        {
            info->params.cam_offset.ofx = K.fx;
            info->params.cam_offset.ofy = K.fy;
            info->params.cam_offset.ocx = K.cx;
            info->params.cam_offset.ocy = K.cy;
            info->params.cam_offset.os  = K.s;
        }

        K.fx = info->params.cam_offset.ofx + info->params.cam_offset.dfx;
        K.fy = info->params.cam_offset.ofy + info->params.cam_offset.dfy;
        K.cx = info->params.cam_offset.ocx + info->params.cam_offset.dcx;
        K.cy = info->params.cam_offset.ocy + info->params.cam_offset.dcy;
        K.s  = info->params.cam_offset.os + info->params.cam_offset.ds;

        info->scene->intrinsics->SetPinholeIntrinsics(0, K, dis);
    }

    auto [color, mask] = BlendPointCloudForwardOctree(ctx, info);

    //    auto color = std::move(cache.output_forward);
    //    auto mask  = std::move(cache.output_forward_background_mask);
    color.insert(color.end(), mask.begin(), mask.end());
    return color;
}

variable_list PointRenderOctree::backward(AutogradContext* ctx, variable_list grad_output)
{
    // Iterate over all visible octree nodes
    //   Iterate over all batches where node is visible
    //      calculate gradient for node
    //      accumulate gradient for other parameters (background, intrinsics, ...)
    //      apply gradient to texture mutable_grad (and maybe the others
    //   do optimizer step

    IValue inf = ctx->saved_data["render_info"];
    auto info  = inf.toCustomClass<NeuralRenderInfo>().get();

    //    auto derives = BlendPointCloudBackwardOctree(ctx, info, grad_output);
    auto derives = BlendPointCloudBackwardOctreeFast(ctx, info, grad_output);

    // With enviroment map we have <num_layers> additonal inputs because we render them first
    int expected_output = 3;
    // CHECK_EQ(derives.size(), expected_output);

    // The last empty grad is for the 'IValue info' of the forward function
    derives.push_back(Variable());

    return derives;
    return std::vector<torch::Tensor>(0);
}
}  // namespace torch::autograd