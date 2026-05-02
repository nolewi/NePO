/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "Pipeline.h"

#include <c10/cuda/CUDACachingAllocator.h>


NeuralPipeline::NeuralPipeline(std::shared_ptr<CombinedParams> _params) : params(_params)
{
    params->Check();
    render_network = RenderNetwork(params->net_params);
    LoadCheckpoint(params->train_params.checkpoint_directory);
    PrintModelParamsCompact(*render_network);

    if (params->net_params.half_float)
    {
        render_network->to(torch::kFloat16);
    }
    else
    {
        render_network->to(torch::kFloat32);
    }


    render_network->train();
    render_network->to(device);


    if (params->pipeline_params.train)
    {
        loss_vgg = std::make_shared<Saiga::PretrainedVGG19Loss>(Saiga::PretrainedVGG19Loss("loss/traced_caffe_vgg.pt"));
        loss_vgg->eval();
        loss_vgg->to(device);

        loss_lpips.module.eval();
        loss_lpips.module.to(device);

        loss_ssim->eval();
        loss_ssim->to(device);

        if (!params->optimizer_params.fix_render_network)
        {
            // In half precision the default eps of 1e-8 is rounded to 0
            double adam_eps = params->net_params.half_float ? 1e-4 : 1e-8;

            std::vector<torch::optim::OptimizerParamGroup> g = {render_network->parameters()};
            render_optimizer                                 = std::make_shared<torch::optim::Adam>(
                g, torch::optim::AdamOptions().lr(params->optimizer_params.lr_render_network).eps(adam_eps));
        }
    }
}


ForwardResult NeuralPipeline::Forward(NeuralScene& scene, std::vector<NeuralTrainData>& batch,
                                      torch::Tensor global_mask, bool loss_statistics, bool keep_image,
                                      float fixed_exposure, vec3 fixed_white_balance)
{
    std::vector<torch::Tensor> neural_images;
    std::vector<torch::Tensor> masks;

    {
        SAIGA_OPTIONAL_TIME_MEASURE("Render", timer_system);
        std::tie(neural_images, masks) = render_module->forward(scene, batch, timer_system);
        SAIGA_ASSERT(neural_images.size() == params->net_params.num_input_layers);
    }

    if (params->net_params.channels_last)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("channels_last", timer_system);
        for (auto& t : neural_images)
        {
            t = t.to(t.options(), false, false, torch::MemoryFormat::ChannelsLast);
        }
    }

    if (params->net_params.half_float)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("half_float", timer_system);
        for (auto& t : neural_images)
        {
            t = t.to(torch::kFloat16);
        }
        for (auto& t : masks)
        {
            t = t.to(torch::kFloat16);
        }
        for (auto& b : batch)
        {
            b->uv = b->uv.to(torch::kFloat16);
        }
    }



#if 0
    {
        std::cout << "> torch forward" << std::endl;
        std::vector<torch::Tensor> render_result = RenderPointCloud(*render_data);
        for (auto i : render_result)
        {
            PrintTensorInfo(i);
        }

        std::cout << "> my forward" << std::endl;
        std::vector<torch::Tensor> input2 = BlendPointCloud(render_data);
        for (auto i : input2)
        {
            PrintTensorInfo(i);
        }

        std::cout << "> diff forward" << std::endl;
        for (int i = 0; i < render_result.size(); ++i)
        {
            PrintTensorInfo(render_result[i] - input2[i]);
            //            SAIGA_ASSERT((render_result[i] - input2[i]).sum().item().toFloat() == 0);
        }

        if (scene.texture->texture.requires_grad() && torch::GradMode::is_enabled())
        {
            std::cout << "> torch backward" << std::endl;
            auto l1 = torch::zeros({1}, render_result.front().options());
            for (auto& i : render_result) l1 += i.sum();
            l1.backward();
            auto grad1 = scene.texture->texture.grad().clone();
            PrintTensorInfo(grad1);
            PrintTensorInfo(grad1.slice(1, 0, 1));
            PrintTensorInfo(grad1.slice(1, 1, 923745934857));
            std::cout << grad1.slice(1, 0, 1) << std::endl;
            scene.texture->texture.mutable_grad().zero_();

            std::cout << "> my backward" << std::endl;
            auto l2 = torch::zeros({1}, input2.front().options());
            for (auto& i : input2) l2 += i.sum();
            l2.backward();
            auto grad2 = scene.texture->texture.grad().clone();
            PrintTensorInfo(grad2);
            PrintTensorInfo(grad2.slice(1, 0, 1));
            PrintTensorInfo(grad2.slice(1, 1, 923745934857));
            std::cout << grad2.slice(1, 0, 1) << std::endl;

            std::cout << "> diff backward" << std::endl;
            PrintTensorInfo(grad1 - grad2);
            //            SAIGA_ASSERT((grad1 - grad2).sum().item().toFloat() == 0);
        }
        exit(0);
    }
#endif


    torch::Tensor local_mask;
    torch::Tensor target_depth;
    torch::Tensor frame_index;
    torch::Tensor full_target;
    torch::Tensor uv;
    torch::Tensor scale;
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Stack", timer_system);

        // 2. Stack into batch
        std::vector<torch::Tensor> mask_list;
        std::vector<torch::Tensor> target_list;
        std::vector<torch::Tensor> depth_list;
        std::vector<torch::Tensor> uv_list;
        std::vector<torch::Tensor> scale_list;
        std::vector<torch::Tensor> frame_index_list;
        for (auto& pd : batch)
        {
            SAIGA_ASSERT(pd->uv.dim() == 3);

            if (pd->target.defined())
            {
                target_list.push_back(std::move(pd->target));
                mask_list.push_back(std::move(pd->target_mask));
            }
            if (pd->target_depth.defined())
            {
                depth_list.push_back(std::move(pd->target_depth));
            }

            if (pd->scale.defined())
            {
                scale_list.push_back(std::move(pd->scale));
            }
            uv_list.push_back(std::move(pd->uv));

            if (pd->camera_index.defined()) frame_index_list.push_back(std::move(pd->camera_index));
        }
        if (!target_list.empty()) full_target = torch::stack(target_list);
        if (!mask_list.empty()) local_mask = torch::stack(mask_list);
        if (!depth_list.empty()) target_depth = torch::stack(depth_list);
        if (!scale_list.empty()) scale = torch::stack(scale_list);
        uv = torch::stack(uv_list);
        if (!frame_index_list.empty()) frame_index = torch::stack(frame_index_list);
    }


    if (params->pipeline_params.log_texture)
    {
        if (params->train_params.network_output_depth_images)
        {
            std::cout << "DO NOT LOG THE TEXTURE IF YOU INTEND ON USING DEPTH IMAGES BECAUSE WE NEED THE ACTUAL VALUES!"
                      << std::endl;
            std::cerr << "DO NOT LOG THE TEXTURE IF YOU INTEND ON USING DEPTH IMAGES BECAUSE WE NEED THE ACTUAL VALUES!"
                      << std::endl;
        }
        for (auto& n : neural_images)
        {
            n = torch::exp(n);
        }
    }

    torch::Tensor x;
    if (params->pipeline_params.skip_neural_render_network)
    {
        x = neural_images.front();
        SAIGA_ASSERT(x.size(1) == 3);
    }
    else
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Unet", timer_system);
        SAIGA_ASSERT(!neural_images.empty());
        SAIGA_ASSERT(neural_images.size() == params->net_params.num_input_layers);
        SAIGA_ASSERT(neural_images.front().size(1) == params->net_params.num_input_channels);

        if (params->render_params.output_background_mask)
        {
            x = render_network->forward(neural_images, masks);
        }
        else
        {
            x = render_network->forward(neural_images);
        }
        SAIGA_ASSERT(x.size(1) == params->net_params.num_output_channels);
        if (params->train_params.network_output_depth_images)
        {
            SAIGA_ASSERT(x.size(1) == 4);
        }
        else
        {
            SAIGA_ASSERT(x.size(1) == 3);
        }
    }

    torch::Tensor target;

    if (x.size(2) != neural_images.front().size(2) || x.size(3) != neural_images.front().size(3))
    {
        // The unet has cropped a few pixels because the input wasn't divisible by 16
        if (uv.defined())
        {
            uv = CenterCrop2D(uv, x.sizes());
        }
        if (full_target.defined())
        {
            target = CenterCrop2D(full_target, x.sizes());
        }
        if (global_mask.defined())
        {
            global_mask = CenterCrop2D(global_mask, x.sizes());
        }

        if (local_mask.defined())
        {
            local_mask = CenterCrop2D(local_mask, x.sizes());
        }

        if (target_depth.defined())
        {
            target_depth = CenterCrop2D(target_depth, x.sizes());
        }
    }
    else
    {
        target = full_target;
        //        target_depth = target_depth;
    }

    torch::Tensor depth;
    if (params->train_params.network_output_depth_images)
    {
        // split x into color and depth
        depth = x.slice(1, x.size(1) - 1, x.size(1));
        x     = x.slice(1, 0, x.size(1) - 1);
    }


    if (params->pipeline_params.log_render)
    {
        x = torch::exp2(x);
    }

    if (params->net_params.half_float)
    {
        SAIGA_ASSERT(x.dtype() == torch::kFloat16);
        if (params->train_params.network_output_depth_images) SAIGA_ASSERT(depth.dtype() == torch::kFloat16);
    }


    if (!params->pipeline_params.skip_sensor_model)
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Sensor Model", timer_system);
        x = scene.camera->forward(x, frame_index, uv, scale, fixed_exposure, fixed_white_balance);
    }

    if (params->net_params.half_float)
    {
        SAIGA_ASSERT(x.dtype() == torch::kFloat16);
        x = x.to(torch::kFloat32);
        if (params->train_params.network_output_depth_images) depth = depth.to(torch::kFloat32);
    }

    if(params->render_params.enable_taa)
    {
        render_module->cache->TAA_reproj_color_backward(0, x);
    }

    ForwardResult fr;
    fr.x = x;
    if (params->train_params.network_output_depth_images) fr.depth = depth;

    // Eval loss only if required
    torch::Tensor lt_vgg, lt_l1, lt_mse, lt_mse_d, lt_l1_d, lt_log_d;

    if (loss_statistics || params->train_params.loss_vgg > 0 || params->train_params.loss_l1 > 0 ||
        params->train_params.loss_mse > 0)
    {
        SAIGA_ASSERT(target.defined());
        fr.loss = torch::zeros({1}, torch::TensorOptions().device(device));
        if (global_mask.defined())
        {
            x      = x * global_mask;
            target = target * global_mask;
            if (params->train_params.network_output_depth_images) depth = depth * global_mask;
        }

        if (local_mask.defined())
        {
            x      = x * local_mask;
            target = target * local_mask;
            if (params->train_params.network_output_depth_images) depth = depth * local_mask;
        }
    }

    fr.float_loss.count = 1;

    if (loss_statistics || params->train_params.loss_vgg > 0)
    {
        SAIGA_ASSERT(fr.loss.defined());
        lt_vgg = loss_vgg->forward(x, target);
        fr.loss += lt_vgg * params->train_params.loss_vgg;
        fr.float_loss.loss_vgg = lt_vgg.item().toFloat();
    }
    if (loss_statistics || params->train_params.loss_l1 > 0)
    {
        lt_l1 = torch::l1_loss(x, target);
        fr.loss += lt_l1 * params->train_params.loss_l1;
        fr.float_loss.loss_l1 = lt_l1.item().toFloat();
    }
    if (loss_statistics || params->train_params.loss_mse > 0)
    {
        lt_mse = torch::mse_loss(x, target);
        fr.loss += lt_mse * params->train_params.loss_mse;
        fr.float_loss.loss_mse = lt_mse.item().toFloat();
    }
    // todo: what are good losses for depth? Mse, l1? VGG seems bad because it is perceptual but i mean... maybe?
    //  SSIM might be good for the structure? Who knows...
    if (params->train_params.compare_gt_depth_images && (loss_statistics || params->train_params.loss_l1_depth > 0))
    {
        lt_l1_d = torch::l1_loss(depth, target_depth);
        fr.loss += lt_l1_d * params->train_params.loss_l1_depth;
        fr.float_loss.loss_l1_d = lt_l1_d.item().toFloat();
    }
    if (params->train_params.compare_gt_depth_images && (loss_statistics || params->train_params.loss_mse_depth > 0))
    {
        lt_mse_d = torch::mse_loss(depth, target_depth);
        fr.loss += lt_mse_d * params->train_params.loss_mse_depth;
        fr.float_loss.loss_mse_d = lt_mse_d.item().toFloat();
    }
    if (params->train_params.compare_gt_depth_images && (loss_statistics || params->train_params.loss_log_depth > 0))
    {
        lt_log_d = torch::l1_loss(torch::log(depth + 1),
                                  torch::log(target_depth * params->train_params.depth_scale_factor + 1));
        fr.loss += lt_log_d * params->train_params.loss_log_depth;
        fr.float_loss.loss_log_d = lt_log_d.item().toFloat();
    }

    if (loss_statistics)
    {
        auto i                  = x.clamp(0, 1);
        auto t                  = target.clamp(0, 1);
        fr.float_loss.loss_psnr = loss_psnr->forward(i, t).item().toFloat();
        fr.float_loss.loss_ssim = loss_ssim->forward(i, t).item().toFloat();

        //        fr.float_loss.loss_lpips = loss_lpips.forward(i, t).item().toFloat();
    }

    if (fr.loss.defined())
    {
        fr.float_loss.loss_float = fr.loss.item().toFloat();

        auto param_loss = params->optimizer_params.response_smoothness * scene.camera->ParamLoss(frame_index);
        fr.float_loss.loss_float_param = param_loss.item().toFloat();
        fr.loss += param_loss;

        if (params->pipeline_params.verbose_eval)
        {
            int index = frame_index.item().toLong();
            std::cout << "frame index " << index << std::endl;
            std::cout << "loss " << fr.float_loss.loss_float << std::endl;
            std::cout << "====" << std::endl;
        }

        if (!std::isfinite(fr.float_loss.loss_float))
        {
            for (auto i : neural_images)
            {
                PrintTensorInfo(i);
            }
            std::cout << std::endl;
            PrintTensorInfo(uv);
            PrintTensorInfo(fr.loss);
            PrintTensorInfo(x);
            PrintTensorInfo(global_mask);
            PrintTensorInfo(target);
            std::cout << std::endl;
            std::cout << "Scene:" << std::endl;
            scene.Log("debug/");
            Log("debug/");
            throw std::runtime_error("Loss not finite :(");
        }
    }

    // 5. Convert to image for visualization and debugging
    if (keep_image)
    {
        auto x_full = CenterEmplace(x, torch::ones_like(full_target));

        torch::Tensor depth_full;
        if (params->train_params.network_output_depth_images)
        {
            depth_full = CenterEmplace(
                depth, torch::ones_like(target_depth) * target_depth.mean() * params->train_params.depth_scale_factor);
        }

        for (int i = 0; i < batch.size(); ++i)
        {
            fr.outputs.push_back(Saiga::TensorToImage<ucvec3>(x_full[i]));
            fr.targets.push_back(Saiga::TensorToImage<ucvec3>(full_target[i]));

            if (params->train_params.network_output_depth_images)
            {
                //                fr.depth_outputs.push_back(Saiga::TensorToImageWithColorMap<ucvec3>(depth_full[i],
                //                "Spectral"));
                //                fr.depth_targets.push_back(Saiga::TensorToImageWithColorMap<ucvec3>(target_depth[i],
                //                "Spectral"));
                fr.depth_outputs.push_back(Saiga::TensorToImageWithColorMapAsTensor<ucvec3>(depth_full[i], "Spectral"));
                fr.depth_targets.push_back(
                    Saiga::TensorToImageWithColorMapAsTensor<ucvec3>(target_depth[i], "Spectral"));
            }

            //            fr.outputs.push_back(Saiga::TensorToImage<ucvec3>(x[i]));
            //            fr.targets.push_back(Saiga::TensorToImage<ucvec3>(target[i]));
            fr.image_ids.push_back(frame_index[i].item().toLong());
        }
    }

    return fr;
}
void NeuralPipeline::OptimizerStep(int epoch_id)
{
    if (render_optimizer)
    {
        render_optimizer->step();
        render_optimizer->zero_grad();
    }
}
void NeuralPipeline::UpdateLearningRate(double factor)
{
    if (render_optimizer)
    {
        UpdateLR(render_optimizer.get(), factor);
    }
}

void NeuralPipeline::Train(bool train)
{
    render_module = nullptr;
    c10::cuda::CUDACachingAllocator::emptyCache();
    render_module = PointRenderModule(params);

    if (render_optimizer)
    {
        render_optimizer->zero_grad();
    }

    render_module->train(train);
    if (params->optimizer_params.fix_render_network)
    {
        render_network->train(train);
    }
    else
    {
        render_network->train(train);
    }
}
void NeuralPipeline::Log(const std::string& dir) {}
