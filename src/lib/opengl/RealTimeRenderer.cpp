/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */


#include "RealTimeRenderer.h"

#include "saiga/colorize.h"
#include "saiga/opengl/imgui/imgui_opengl.h"

RealTimeRenderer::Experiment::Experiment(std::string dir, std::string name, std::string scene_name, bool render_able)
    : dir(dir), name(name)
{
    if (!std::filesystem::exists(dir + "params.ini"))
    {
        return;
    }

    Directory d(dir);
    auto ep_dirs = d.getDirectories();

    ep_dirs.erase(std::remove_if(ep_dirs.begin(), ep_dirs.end(), [](auto str) { return !hasPrefix(str, "ep"); }),
                  ep_dirs.end());

    if (ep_dirs.empty()) return;
    std::sort(ep_dirs.begin(), ep_dirs.end());

    std::cout << "Found experiment " << dir << " with " << ep_dirs.size() << " epochs" << std::endl;



    for (auto ep_dir : ep_dirs)
    {
        EP ep;
        ep.name       = ep_dir;
        ep.dir        = dir + ep_dir;
        ep.scene_name = scene_name;
        if (render_able)
        {
            if (!std::filesystem::exists(ep.dir + "/render_net.pth") ||
                !std::filesystem::exists(ep.dir + "/scene_" + scene_name + "_intrinsics.pth"))
            {
                continue;
            }
        }

        eps.emplace_back(ep);
    }
}

RealTimeRenderer::RealTimeRenderer(std::shared_ptr<SceneData> scene) : scene(scene)
{
    Directory dir(experiments_base);
    auto ex_names = dir.getDirectories();
    std::sort(ex_names.begin(), ex_names.end(), std::greater<std::string>());

    for (auto n : ex_names)
    {
        Experiment e(experiments_base + "/" + n + "/", n, scene->scene_name);
        if (!e.eps.empty())
        {
            experiments.push_back(e);
        }
    }

    current_ex = 0;
    // Load last in list
    if (!experiments.empty())
    {
        current_ep = experiments[current_ex].eps.size() - 1;
    } else
    {
        std::cerr << "NO EXPERIMENT FOUND!" << std::endl;
    }

    LoadNets();
    torch::set_num_threads(4);
}

void RealTimeRenderer::Forward(Camera* cam, ImageInfo fd)
{
    if (experiments.empty()) return;

    timer_system.BeginFrame();

    mouse_on_view = false;
    if (ImGui::Begin("Neural View"))
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Neural View Pass", (&timer_system));
        ImGui::BeginChild("neural_child", ImVec2(0, 0), false, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoMove);
        mouse_on_view |= ImGui::IsWindowHovered();


        Render(fd);

        if (use_gl_tonemapping)
        {
            ImGui::Texture(output_texture_ldr.get(), ImGui::GetWindowContentRegionMax(), false);
        }
        else
        {
            ImGui::Texture(output_texture.get(), ImGui::GetWindowContentRegionMax(), false);
        }

        ImGui::EndChild();
    }
    ImGui::End();

    if (ImGui::Begin("Debug View"))
    {
        SAIGA_OPTIONAL_TIME_MEASURE("Debug View Pass", (&timer_system));
        ImGui::BeginChild("dbg_child", ImVec2(0, 0), false, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoMove);
        mouse_on_view |= ImGui::IsWindowHovered();
        if (render_color)
        {
            RenderColor(fd, color_flags);
            ImGui::Texture(output_color.get(), ImGui::GetWindowContentRegionMax(), false);
        }

        ImGui::EndChild();
    }
    ImGui::End();


    {
        // find closest gt image
        SAIGA_OPTIONAL_TIME_MEASURE("closest gt image", (&timer_system));
        int skip_num_frames     = 300;
        static int skip_counter = 0;
        std::vector<std::pair<double, int>> err_t, err_r, score;

        for (int i = 0; i < scene->frames.size() && skip_counter == 0; ++i)
        {
            auto& f  = scene->frames[i];
            auto err = translationalError(fd.pose, f.pose);

            Vec3 dir1 = fd.pose.so3() * Vec3(0, 0, 1);
            Vec3 dir2 = f.pose.so3() * Vec3(0, 0, 1);

            auto err_angle = degrees(acos(dir1.dot(dir2)));

            err_t.push_back({err, i});
            err_r.push_back({err_angle, i});
        }

        std::sort(err_t.begin(), err_t.end());
        std::sort(err_r.begin(), err_r.end());

        for (int i = 0; i < err_t.size() && skip_counter == 0; ++i)
        {
            score.push_back({0, i});
        }

        for (int i = 0; i < err_t.size() && skip_counter == 0; ++i)
        {
            score[err_t[i].second].first += i;
            score[err_r[i].second].first += i;
        }
        std::sort(score.begin(), score.end());

        int best_idx = current_best_gt;
        if (skip_counter == 0)
        {
            best_idx = score.front().second;
        }



        if (best_idx != current_best_gt)
        {
            if (false && current_best_gt != -1 && best_gt_counter <= skip_num_frames)
            {
                // smooth out a bit so we change only after every 30 frames
                best_gt_counter++;
            }
            else
            {
                auto& f = scene->frames[best_idx];
                console << "Current Best (img,cam) = (" << f.image_index << "," << f.camera_index
                        << ") EV: " << f.exposure_value << std::endl;
                Image img;
                if (img.load(scene->dataset_params.image_dir + "/" + f.target_file))
                {
                    best_gt_texture = std::make_shared<Texture>(img);
                }
                else
                {
                    std::cout << "Failed to load Ground Truth image. Check if 'image_dir' in dataset.ini is correct!"
                              << std::endl;
                }
                current_best_gt = best_idx;
                best_gt_counter = 0;
            }
        }

        if (params->render_params.show_depth)
        {
            if (ImGui::Begin("Closest Ground Truth"))  // Name needs to stay this for the correct layout
            {
                ImGui::BeginChild("gt_child", ImVec2(0, 0), false,
                                  ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoMove);

                if (params->render_params.show_depth_of_points)
                {
                    RenderPointDepth(fd);
                }
                else
                {
                    RenderDepth(fd);
                }
                if (output_texture_depth)
                {
                    ImGui::Texture(output_texture_depth.get(), ImGui::GetWindowContentRegionMax(), false);
                }
                ImGui::EndChild();
            }
            ImGui::End();
        }
        else
        {
            if (ImGui::Begin("Closest Ground Truth"))
            {
                ImGui::BeginChild("gt_child", ImVec2(0, 0), false,
                                  ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoMove);
                if (best_gt_texture)
                {
                    ImGui::Texture(best_gt_texture.get(), ImGui::GetWindowContentRegionMax(), false);
                }
                ImGui::EndChild();
            }
            ImGui::End();
            skip_counter = (skip_counter + 1) % skip_num_frames;
        }
    }


    timer_system.EndFrame();
}
void RealTimeRenderer::imgui()
{
    if (experiments.empty())
    {
        // std::cout << "no experiments :(" << std::endl;
        return;
    }
    if (ImGui::Begin("Neural Renderer"))
    {
        ImGui::SetNextItemWidth(400);
        if (ImGui::ListBoxHeader("###experiments", 10))
        {
            for (int i = 0; i < experiments.size(); ++i)
            {
                if (ImGui::Selectable(experiments[i].name.c_str(), current_ex == i))
                {
                    current_ex = i;
                    current_ep = experiments[i].eps.size() - 1;
                    LoadNets();
                }
            }
            ImGui::ListBoxFooter();
        }
        // ImGui::SameLine();
        ImGui::SetNextItemWidth(400);
        if (ImGui::ListBoxHeader("###Eps", 10))
        {
            auto& ex = experiments[current_ex];
            for (int i = 0; i < ex.eps.size(); ++i)
            {
                if (ImGui::Selectable(ex.eps[i].name.c_str(), current_ep == i))
                {
                    current_ep = i;
                    LoadNets();
                }
            }
            ImGui::ListBoxFooter();
        }

        ImGui::Checkbox("use_center_tensor", &use_center_tensor);
        ImGui::Checkbox("use_custom_camera", &use_custom_camera);

        if (pipeline)
        {
            if (ImGui::CollapsingHeader("Params"))
            {
                pipeline->params->imgui();
            }

            ImGui::SliderInt("color_layer", &color_layer, 1, 5);

            ImGui::Checkbox("enable_response", &ns->camera->params.enable_response);
            ImGui::Checkbox("enable_white_balance", &ns->camera->params.enable_white_balance);
            ImGui::Checkbox("enable_vignette", &ns->camera->params.enable_vignette);
            ImGui::Checkbox("enable_exposure", &ns->camera->params.enable_exposure);

            ImGui::SliderInt("color_flags", &color_flags, 0, 1);
            ImGui::SliderFloat("color_scale", &color_scale, 0, 16);



            if (ImGui::Button("write optimized camera poses"))
            {
                auto poses = ns->poses->Download();
                std::ofstream strm("poses_quat_wxyz_pos_xyz.txt");
                for (auto pf : poses)
                {
                    SE3 p  = pf.cast<double>().inverse();
                    auto q = p.unit_quaternion();
                    auto t = p.translation();

                    strm << std::setprecision(8) << std::scientific << q.w() << " " << q.x() << " " << q.y() << " "
                         << q.z() << " " << t.x() << " " << t.y() << " " << t.z() << "\n";
                }
            }

            static float max_dens = 5;
            ImGui::SetNextItemWidth(100);
            ImGui::InputFloat("###max_dens", &max_dens);
            ImGui::SameLine();
            if (ImGui::Button("Vis. density"))
            {
                auto pc = scene->point_cloud;
                SAIGA_ASSERT(pc.data.size() == pc.color.size());

                for (int i = 0; i < pc.data.size(); ++i)
                {
                    float f               = pc.data[i](0) / max_dens;
                    vec3 c                = colorizeFusion(f);
                    pc.color[i].head<3>() = c;
                    pc.color[i](3)        = 1;
                }

                color_texture = NeuralPointTexture(pc);
                color_texture->to(device);
            }
            if (ImGui::Button("Vis. color"))
            {
                color_texture = NeuralPointTexture(scene->point_cloud);
                color_texture->to(device);
            }

            ImGui::Checkbox("use_gl_tonemapping", &use_gl_tonemapping);
            if (use_gl_tonemapping)
            {
                ImGui::Checkbox("use_bloom", &use_bloom);
                if (use_bloom)
                {
                    bloom.imgui();
                }
            }

            ImGui::Checkbox("channels_last", &pipeline->params->net_params.channels_last);
            if (ImGui::Checkbox("half_float", &pipeline->params->net_params.half_float))
            {
                auto target_type = pipeline->params->net_params.half_float ? torch::kFloat16 : torch::kFloat32;

                pipeline->render_network->to(target_type);
                ns->camera->to(target_type);
            }
            if (ImGui::Button("random shuffle"))
            {
                scene->point_cloud.RandomShuffle();
                pipeline->Train(false);
            }

            if (ImGui::Button("save render gl tonemap"))
            {
                output_texture_ldr->download(output_image_ldr.data());
                output_image_ldr.save("out_render_gl.png");
            }

            if (ImGui::Button("save render"))
            {
                DownloadRender().save("out_render.png");
            }

            if (ImGui::Button("save gt"))
            {
                DownloadGt().save("out_gt.png");
            }


            if (ImGui::Button("save debug"))
            {
                TemplatedImage<ucvec4> tmp(output_color->getHeight(), output_color->getWidth());

                output_color->bind();
                glGetTexImage(output_color->getTarget(), 0, GL_RGBA, GL_UNSIGNED_BYTE, tmp.data());
                assert_no_glerror();
                output_color->unbind();

                tmp.save("out_debug_" + std::to_string(color_layer) + ".png");
            }

            if (ImGui::Button("morton shuffle"))
            {
                scene->point_cloud.ReorderMorton64();
                pipeline->Train(false);
            }

            if (ImGui::Button("RandomBlockShuffle shuffle"))
            {
                scene->point_cloud.RandomBlockShuffle(256);
                pipeline->Train(false);
            }
        }
        if (ImGui::CollapsingHeader("Cam Offset"))
        {
            ImGui::DragFloat("fx", &params->render_params.cam_offset.dfx, 1, -5000, 5000);
            ImGui::DragFloat("fy", &params->render_params.cam_offset.dfy, 1, -5000, 5000);
            ImGui::DragFloat("cx", &params->render_params.cam_offset.dcx, 1, -5000, 5000);
            ImGui::DragFloat("cy", &params->render_params.cam_offset.dcy, 1, -5000, 5000);
            ImGui::DragFloat("s  ", &params->render_params.cam_offset.ds, 1, -5000, 5000);
            ImGui::Text(("ofx " + std::to_string(params->render_params.cam_offset.ofx)).c_str());
            ImGui::Text(("ofy " + std::to_string(params->render_params.cam_offset.ofy)).c_str());
            ImGui::Text(("ocx " + std::to_string(params->render_params.cam_offset.ocx)).c_str());
            ImGui::Text(("ocy " + std::to_string(params->render_params.cam_offset.ocy)).c_str());
            ImGui::Text(("os " + std::to_string(params->render_params.cam_offset.os)).c_str());
            if (ImGui::Button("reset all"))
            {
                params->render_params.cam_offset.dfx = 0;
                params->render_params.cam_offset.dfy = 0;
                params->render_params.cam_offset.dcx = 0;
                params->render_params.cam_offset.dcy = 0;
                params->render_params.cam_offset.ds  = 0;
            }
        }
    }
    ImGui::End();

    timer_system.Imgui();
}

float halton(int index, int base)
{
    // Source Wikipedia Halton Sequence
    // https://en.wikipedia.org/wiki/Halton_sequence
    float f = 1;
    float r = 0;
    while (index > 0)
    {
        f     = f / base;
        r     = r + f * (index % base);
        index = index / base;
    }
    return r;
}

const float HALTON23[64][2] = {
    {0.0f, -0.333333f},     {-0.5f, 0.333333f},       {0.5f, -0.777778f},     {-0.75f, -0.111111f},
    {0.25f, 0.555556f},     {-0.25f, -0.555556f},     {0.75f, 0.111111f},     {-0.875f, 0.777778f},
    {0.125f, -0.925926f},   {-0.375f, -0.259259f},    {0.625f, 0.407407f},    {-0.625f, -0.703704f},
    {0.375f, -0.037037f},   {-0.125f, 0.62963f},      {0.875f, -0.481481f},   {-0.9375f, 0.185185f},
    {0.0625f, 0.851852f},   {-0.4375f, -0.851852f},   {0.5625f, -0.185185f},  {-0.6875f, 0.481481f},
    {0.3125f, -0.62963f},   {-0.1875f, 0.037037f},    {0.8125f, 0.703704f},   {-0.8125f, -0.407407f},
    {0.1875f, 0.259259f},   {-0.3125f, 0.925926f},    {0.6875f, -0.975309f},  {-0.5625f, -0.308642f},
    {0.4375f, 0.358025f},   {-0.0625f, -0.753086f},   {0.9375f, -0.0864198f}, {-0.96875f, 0.580247f},
    {0.03125f, -0.530864f}, {-0.46875f, 0.135802f},   {0.53125f, 0.802469f},  {-0.71875f, -0.901235f},
    {0.28125f, -0.234568f}, {-0.21875f, 0.432099f},   {0.78125f, -0.679012f}, {-0.84375f, -0.0123457f},
    {0.15625f, 0.654321f},  {-0.34375f, -0.45679f},   {0.65625f, 0.209877f},  {-0.59375f, 0.876543f},
    {0.40625f, -0.82716f},  {-0.09375f, -0.160494f},  {0.90625f, 0.506173f},  {-0.90625f, -0.604938f},
    {0.09375f, 0.0617284f}, {-0.40625f, 0.728395f},   {0.59375f, -0.382716f}, {-0.65625f, 0.283951f},
    {0.34375f, 0.950617f},  {-0.15625f, -0.950617f},  {0.84375f, -0.283951f}, {-0.78125f, 0.382716f},
    {0.21875f, -0.728395f}, {-0.28125f, -0.0617284f}, {0.71875f, 0.604938f},  {-0.53125f, -0.506173f},
    {0.46875f, 0.160494f},  {-0.03125f, 0.82716f},    {0.96875f, -0.876543f}, {-0.984375f, -0.209877f}};


void RealTimeRenderer::Render(ImageInfo fd)
{
    SAIGA_ASSERT(pipeline);
    if (!pipeline) return;

    std::vector<NeuralTrainData> batch(1);
    batch.front() = std::make_shared<TorchFrameData>();

    if (params->render_params.enable_taa)
    {
        const float& jr         = params->render_params.taa_jitter_radius;
        static int jitter_index = 0;
        fd.K.cx += HALTON23[jitter_index][0] * params->render_params.taa_jitter_radius;
        fd.K.cy += HALTON23[jitter_index][1] * params->render_params.taa_jitter_radius;
        jitter_index = (jitter_index + 1) % 64;
    }
    static ImageInfo last_image_info = fd;

    batch.front()->img                   = fd;
    batch.front()->img.camera_index      = 0;
    batch.front()->img.image_index       = 0;
    batch.front()->img.camera_model_type = scene->dataset_params.camera_model;

    if (current_best_gt != -1)
    {
        auto& f = scene->frames[current_best_gt];
        SAIGA_ASSERT(current_best_gt == f.image_index);
        batch.front()->img.camera_index = f.camera_index;
        batch.front()->img.image_index  = f.image_index;
    }

    if (!uv_tensor.defined() || uv_tensor.size(1) != fd.h || uv_tensor.size(2) != fd.w)
    {
        auto uv_image    = InitialUVImage(fd.h, fd.w);
        uv_tensor        = ImageViewToTensor(uv_image.getImageView()).to(device);
        uv_tensor_center = torch::zeros_like(uv_tensor);
    }


    if (fd.h != output_image.h || fd.w != output_image.w)
    {
        output_image.create(fd.h, fd.w);
        output_image.getImageView().set(vec4(1, 1, 1, 1));
        output_image_ldr.create(output_image.dimensions());
        output_texture     = std::make_shared<Texture>(output_image);
        output_texture_ldr = std::make_shared<Texture>(output_image_ldr);

        texure_interop = std::make_shared<Saiga::CUDA::Interop>();
        texure_interop->initImage(output_texture->getId(), output_texture->getTarget());

        std::cout << "Setting Neural Render Size to " << fd.w << "x" << fd.h << std::endl;
    }

    batch.front()->uv = use_center_tensor ? uv_tensor_center : uv_tensor;
    SAIGA_ASSERT(batch.front()->uv.size(1) == fd.h);
    SAIGA_ASSERT(batch.front()->uv.size(2) == fd.w);


    float old_cutoff = 0;
    if (use_custom_camera)
    {
        rt_extrinsics->SetPose(0, fd.pose);
        rt_extrinsics->SetPose(1, last_image_info.pose);
        rt_intrinsics->SetPinholeIntrinsics(0, fd.K, fd.distortion);
        rt_intrinsics->SetPinholeIntrinsics(1, last_image_info.K, last_image_info.distortion);
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);

        old_cutoff                        = params->render_params.dist_cutoff;
        params->render_params.dist_cutoff = fd.distortion.MonotonicThreshold();

        batch.front()->img.camera_index      = 0;
        batch.front()->img.image_index       = 0;
        batch.front()->img.camera_model_type = CameraModel::PINHOLE_DISTORTION;
    }


    pipeline->params->pipeline_params.skip_sensor_model = use_gl_tonemapping;

    auto debug_weight_color_old = pipeline->render_module->params->render_params.debug_weight_color;
    pipeline->render_module->params->render_params.debug_weight_color = false;

    torch::Tensor x;
    {
        auto timer                 = timer_system.Measure("Forward");
        auto neural_exposure_value = fd.exposure_value - scene->dataset_params.scene_exposure_value;
        auto f_result = pipeline->Forward(*ns, batch, {}, false, false, neural_exposure_value, fd.white_balance);
        x             = f_result.x;
        // batchsize == 1 !
        SAIGA_ASSERT(x.dim() == 4 && x.size(0) == 1);
        SAIGA_ASSERT(x.size(1) == 3);
    }

    auto timer = timer_system.Measure("Post Process");
    x          = x.squeeze();

    // x has size [c, h, w]
    torch::Tensor alpha_channel =
        torch::ones({1, x.size(1), x.size(2)}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat));
    x = torch::cat({x, alpha_channel}, 0);


    x = x.permute({1, 2, 0});
    // x = x.clamp(0.f, 1.f);
    x = x.contiguous();

    texure_interop->mapImage();
    CHECK_CUDA_ERROR(cudaMemcpy2DToArray(texure_interop->array, 0, 0, x.data_ptr(), x.stride(0) * sizeof(float),
                                         x.size(1) * x.size(2) * sizeof(float), x.size(0), cudaMemcpyDeviceToDevice));
    texure_interop->unmap();

    if (use_gl_tonemapping)
    {
        tone_mapper.MapLinear(output_texture.get());
        if (use_bloom)
        {
            bloom.Render(output_texture.get());
        }
        tone_mapper.Map(output_texture.get(), output_texture_ldr.get());
    }

    pipeline->render_module->params->render_params.debug_weight_color = debug_weight_color_old;


    if (use_custom_camera)
    {
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);
        params->render_params.dist_cutoff = old_cutoff;
    }


    SAIGA_ASSERT(x.is_contiguous() && x.is_cuda());

    last_image_info = fd;
}

void RealTimeRenderer::RenderColor(ImageInfo fd, int flags)
{
    if (!color_texture)
    {
        color_texture =
            NeuralPointTexture(ns->texture->texture.size(0), ns->texture->texture.size(1), false, false, true);
        color_texture->to(device);
    }

    if (params->render_params.enable_taa)
    {
        const float& jr         = params->render_params.taa_jitter_radius;
        static int jitter_index = 0;
        fd.K.cx += HALTON23[jitter_index][0] * params->render_params.taa_jitter_radius;
        fd.K.cy += HALTON23[jitter_index][1] * params->render_params.taa_jitter_radius;
        jitter_index = (jitter_index + 1) % 64;
    }
    static ImageInfo last_image_info = fd;

    NeuralRenderInfo nri;
    nri.scene        = ns.get();
    nri.num_layers   = std::max(params->net_params.num_layers, color_layer);
    nri.timer_system = nullptr;

    fd.image_index  = 0;
    fd.camera_index = 0;


    auto old_tex = nri.scene->texture;
    auto old_env = nri.scene->environment_map;


    nri.images.push_back(fd);

    nri.images.front().camera_model_type = scene->dataset_params.camera_model;


    if (current_best_gt != -1)
    {
        auto& f                         = scene->frames[current_best_gt];
        nri.images.front().camera_index = f.camera_index;
        nri.images.front().image_index  = f.image_index;
    }

    float old_cutoff = 0;
    if (use_custom_camera)
    {
        rt_extrinsics->SetPose(0, fd.pose);
        rt_extrinsics->SetPose(1, last_image_info.pose);
        rt_intrinsics->SetPinholeIntrinsics(0, fd.K, fd.distortion);
        rt_intrinsics->SetPinholeIntrinsics(1, last_image_info.K, last_image_info.distortion);
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);

        old_cutoff                        = params->render_params.dist_cutoff;
        params->render_params.dist_cutoff = fd.distortion.MonotonicThreshold();

        nri.images.front().camera_index      = 0;
        nri.images.front().image_index       = 0;
        nri.images.front().camera_model_type = CameraModel::PINHOLE_DISTORTION;
    }

    nri.params         = pipeline->render_module->params->render_params;
    nri.params.dropout = false;

    if (flags == 0)
    {
        // Render the point color
        nri.params.num_texture_channels = 4;
        nri.scene->texture              = color_texture;
        nri.scene->environment_map      = nullptr;
    }

    torch::Tensor x =
        pipeline->render_module->forward(&nri).first[std::min(params->net_params.num_layers - 1, color_layer - 1)];
    nri.scene->texture         = old_tex;
    nri.scene->environment_map = old_env;

    x = x.squeeze();
    x = x.permute({1, 2, 0});

    if (x.size(2) > 4)
    {
        x = x.slice(2, 0, 4);  // cut off depth
    }

    if (flags == 1)
    {
        x = x.slice(2, 0, 4);  // cut off depth
        x = x.abs();
    }

    x = x * (1.f / color_scale);
    x = x.clamp(0.f, 1.f);

    x.slice(2, 3, 4).fill_(1);

    x = x.contiguous();

    if (!output_color || x.size(0) != output_color->getHeight() || x.size(1) != output_color->getWidth())
    {
        TemplatedImage<vec4> tmp(x.size(0), x.size(1));
        output_color = std::make_shared<Texture>(tmp);
        output_color->setFiltering(GL_NEAREST);

        color_interop = std::make_shared<Saiga::CUDA::Interop>();
        color_interop->initImage(output_color->getId(), output_color->getTarget());

        std::cout << "Setting Debug Output Size to " << x.size(1) << "x" << x.size(0) << std::endl;
    }

    color_interop->mapImage();
    CHECK_CUDA_ERROR(cudaMemcpy2DToArray(color_interop->array, 0, 0, x.data_ptr(), x.stride(0) * sizeof(float),
                                         x.size(1) * x.size(2) * sizeof(float), x.size(0), cudaMemcpyDeviceToDevice));
    color_interop->unmap();


    if (use_custom_camera)
    {
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);
        params->render_params.dist_cutoff = old_cutoff;
    }

    last_image_info = fd;
}

void RealTimeRenderer::RenderDepth(ImageInfo fd)
{
    SAIGA_ASSERT(pipeline);
    if (!pipeline) return;

    std::vector<NeuralTrainData> batch(1);
    batch.front() = std::make_shared<TorchFrameData>();

    if (params->render_params.enable_taa)
    {
        const float& jr         = params->render_params.taa_jitter_radius;
        static int jitter_index = 0;
        fd.K.cx += HALTON23[jitter_index][0] * params->render_params.taa_jitter_radius;
        fd.K.cy += HALTON23[jitter_index][1] * params->render_params.taa_jitter_radius;
        jitter_index = (jitter_index + 1) % 64;
    }
    static ImageInfo last_image_info = fd;

    batch.front()->img                   = fd;
    batch.front()->img.camera_index      = 0;
    batch.front()->img.image_index       = 0;
    batch.front()->img.camera_model_type = scene->dataset_params.camera_model;

    if (current_best_gt != -1)
    {
        auto& f = scene->frames[current_best_gt];
        SAIGA_ASSERT(current_best_gt == f.image_index);
        batch.front()->img.camera_index = f.camera_index;
        batch.front()->img.image_index  = f.image_index;
    }

    if (!uv_tensor.defined() || uv_tensor.size(1) != fd.h || uv_tensor.size(2) != fd.w)
    {
        auto uv_image    = InitialUVImage(fd.h, fd.w);
        uv_tensor        = ImageViewToTensor(uv_image.getImageView()).to(device);
        uv_tensor_center = torch::zeros_like(uv_tensor);
    }


    if (!output_depth || fd.h != output_depth.h || fd.w != output_depth.w)
    {
        output_depth.create(fd.h, fd.w);
        //        output_depth.getImageView().set(vec4(1, 1, 1, 1));
        output_texture_depth = std::make_shared<Texture>(output_depth);

        depth_interop = std::make_shared<Saiga::CUDA::Interop>();
        depth_interop->initImage(output_texture_depth->getId(), output_texture_depth->getTarget());

        std::cout << "Setting Depth Output Size to " << fd.w << "x" << fd.h << std::endl;
    }

    batch.front()->uv = use_center_tensor ? uv_tensor_center : uv_tensor;
    SAIGA_ASSERT(batch.front()->uv.size(1) == fd.h);
    SAIGA_ASSERT(batch.front()->uv.size(2) == fd.w);


    float old_cutoff = 0;
    if (use_custom_camera)
    {
        rt_extrinsics->SetPose(0, fd.pose);
        rt_extrinsics->SetPose(1, last_image_info.pose);
        rt_intrinsics->SetPinholeIntrinsics(0, fd.K, fd.distortion);
        rt_intrinsics->SetPinholeIntrinsics(1, last_image_info.K, last_image_info.distortion);
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);

        old_cutoff                        = params->render_params.dist_cutoff;
        params->render_params.dist_cutoff = fd.distortion.MonotonicThreshold();

        batch.front()->img.camera_index      = 0;
        batch.front()->img.image_index       = 0;
        batch.front()->img.camera_model_type = CameraModel::PINHOLE_DISTORTION;
    }


    pipeline->params->pipeline_params.skip_sensor_model = use_gl_tonemapping;

    auto debug_weight_color_old = pipeline->render_module->params->render_params.debug_weight_color;
    pipeline->render_module->params->render_params.debug_weight_color = false;

    torch::Tensor depth;
    {
        auto timer                 = timer_system.Measure("Forward");
        auto neural_exposure_value = fd.exposure_value - scene->dataset_params.scene_exposure_value;
        auto f_result = pipeline->Forward(*ns, batch, {}, false, false, neural_exposure_value, fd.white_balance);
        depth         = f_result.depth;
        // batchsize == 1 !
        SAIGA_ASSERT(depth.dim() == 4 && depth.size(0) == 1);
        SAIGA_ASSERT(depth.size(1) == 1);
    }
    torch::Tensor mask           = depth < depth.max().item().toFloat();
    torch::Tensor filtered_depth = depth.masked_select(mask);
    if (filtered_depth.numel() != 0)
    {
        params->render_params.min_recorded_depth = filtered_depth.min().item().toFloat();
        params->render_params.max_recorded_depth = filtered_depth.max().item().toFloat();
    }

    auto timer = timer_system.Measure("Post Process");
    //    depth      = depth.squeeze();
    depth = TensorToTensorWithColorMapAsTensor<ucvec3>(depth, "Spectral", params->render_params.min_depth,
                                                       params->render_params.max_depth);

    int h     = depth.size(0);
    int w     = depth.size(1);
    int c     = depth.size(2);
    float min = depth.min().item().toFloat();
    float max = depth.max().item().toFloat();
    // x has size [c, h, w]
    torch::Tensor alpha_channel = torch::ones({depth.size(0), depth.size(1), 1},
                                              torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat)) *
                                  255;
    depth = torch::cat({depth, alpha_channel}, 2);

    // x = x.clamp(0.f, 1.f);
    depth = depth.contiguous() / 255;
    h     = depth.size(0);
    w     = depth.size(1);
    c     = depth.size(2);
    min   = depth.min().item().toFloat();
    max   = depth.max().item().toFloat();


    depth_interop->mapImage();
    CHECK_CUDA_ERROR(cudaMemcpy2DToArray(depth_interop->array, 0, 0, depth.data_ptr(), depth.stride(0) * sizeof(float),
                                         depth.size(1) * depth.size(2) * sizeof(float), depth.size(0),
                                         cudaMemcpyDeviceToDevice));
    depth_interop->unmap();

    //    if (use_gl_tonemapping)
    //    {
    //        tone_mapper.MapLinear(output_texture.get());
    //        if (use_bloom)
    //        {
    //            bloom.Render(output_texture.get());
    //        }
    //        tone_mapper.Map(output_texture.get(), output_texture_ldr.get());
    //    }

    pipeline->render_module->params->render_params.debug_weight_color = debug_weight_color_old;


    if (use_custom_camera)
    {
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);
        params->render_params.dist_cutoff = old_cutoff;
    }


    SAIGA_ASSERT(depth.is_contiguous() && depth.is_cuda());

    last_image_info = fd;
}

void RealTimeRenderer::RenderPointDepth(ImageInfo fd)
{
    if (params->render_params.enable_taa)
    {
        const float& jr         = params->render_params.taa_jitter_radius;
        static int jitter_index = 0;
        fd.K.cx += HALTON23[jitter_index][0] * params->render_params.taa_jitter_radius;
        fd.K.cy += HALTON23[jitter_index][1] * params->render_params.taa_jitter_radius;
        jitter_index = (jitter_index + 1) % 64;
    }
    static ImageInfo last_image_info = fd;

    NeuralRenderInfo nri;
    nri.scene        = ns.get();
    nri.num_layers   = std::max(params->net_params.num_layers, color_layer);
    nri.timer_system = nullptr;

    fd.image_index  = 0;
    fd.camera_index = 0;


    auto old_tex = nri.scene->texture;
    auto old_env = nri.scene->environment_map;


    nri.images.push_back(fd);

    nri.images.front().camera_model_type = scene->dataset_params.camera_model;


    if (current_best_gt != -1)
    {
        auto& f                         = scene->frames[current_best_gt];
        nri.images.front().camera_index = f.camera_index;
        nri.images.front().image_index  = f.image_index;
    }

    float old_cutoff = 0;
    if (use_custom_camera)
    {
        rt_extrinsics->SetPose(0, fd.pose);
        rt_extrinsics->SetPose(1, last_image_info.pose);
        rt_intrinsics->SetPinholeIntrinsics(0, fd.K, fd.distortion);
        rt_intrinsics->SetPinholeIntrinsics(1, last_image_info.K, last_image_info.distortion);
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);

        old_cutoff                        = params->render_params.dist_cutoff;
        params->render_params.dist_cutoff = fd.distortion.MonotonicThreshold();

        nri.images.front().camera_index      = 0;
        nri.images.front().image_index       = 0;
        nri.images.front().camera_model_type = CameraModel::PINHOLE_DISTORTION;
    }

    nri.params         = pipeline->render_module->params->render_params;
    nri.params.dropout = false;
    //
    //    if (flags == 0)
    //    {
    //        // Render the point color
    //        nri.params.num_texture_channels = 4;
    //        nri.scene->texture              = color_texture;
    //        nri.scene->environment_map      = nullptr;
    //    }

    torch::Tensor x =
        pipeline->render_module->forward(&nri).first[std::min(params->net_params.num_layers - 1, color_layer - 1)];
    nri.scene->texture         = old_tex;
    nri.scene->environment_map = old_env;

    x = x.squeeze();  // remove batch dim
    //    x = x.permute({1, 2, 0});

    int h     = x.size(0);
    int w     = x.size(1);
    int c     = x.size(2);
    float min = x.min().item().toFloat();
    float max = x.max().item().toFloat();

    x = x.slice(0, x.size(0) - 1, x.size(0));  // only use depth
    x = pipeline->render_module->cache->depths[color_layer - 1];

    torch::Tensor mask           = x < x.max().item().toFloat();
    torch::Tensor filtered_depth = x.masked_select(mask);
    if (filtered_depth.numel() != 0)
    {
        params->render_params.min_recorded_depth = filtered_depth.min().item().toFloat();
        params->render_params.max_recorded_depth = filtered_depth.max().item().toFloat();
    }

    //    if (flags == 1)
    //    {
    //        x = x.slice(2, 0, 4);
    //        x = x.abs();
    //    }


    x = TensorToTensorWithColorMapAsTensor<ucvec3>(x, "Spectral", params->render_params.min_depth,
                                                   params->render_params.max_depth);
    torch::Tensor alpha_channel =
        torch::ones({x.size(0), x.size(1), 1}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat)) * 255;
    x = torch::cat({x, alpha_channel}, 2);

    x = x.contiguous() / 255;

    if (!output_depth || x.size(0) != output_texture_depth->getHeight() ||
        x.size(1) != output_texture_depth->getWidth())
    {
        output_depth.create(fd.h, fd.w);
        TemplatedImage<vec4> tmp(x.size(0), x.size(1));
        output_texture_depth = std::make_shared<Texture>(tmp);
        output_texture_depth->setFiltering(GL_NEAREST);

        depth_interop = std::make_shared<Saiga::CUDA::Interop>();
        depth_interop->initImage(output_texture_depth->getId(), output_texture_depth->getTarget());

        std::cout << "Setting Debug Depth Output Size to " << x.size(1) << "x" << x.size(0) << std::endl;
    }

    depth_interop->mapImage();
    CHECK_CUDA_ERROR(cudaMemcpy2DToArray(depth_interop->array, 0, 0, x.data_ptr(), x.stride(0) * sizeof(float),
                                         x.size(1) * x.size(2) * sizeof(float), x.size(0), cudaMemcpyDeviceToDevice));
    depth_interop->unmap();


    if (use_custom_camera)
    {
        std::swap(ns->intrinsics, rt_intrinsics);
        std::swap(ns->poses, rt_extrinsics);
        params->render_params.dist_cutoff = old_cutoff;
    }

    last_image_info = fd;
}

void RealTimeRenderer::LoadNets()
{
    if (experiments.empty()) return;

    ns            = nullptr;
    pipeline      = nullptr;
    color_texture = nullptr;

    //    texture = EmptyTexture(8, scene->point_cloud.NumVertices());
    auto ex = experiments[current_ex];
    auto ep = ex.eps[current_ep];

    std::cout << "loading checkpoint " << ex.name << " -> " << ep.name << std::endl;

    params = std::make_shared<CombinedParams>(ex.dir + "/params.ini");

    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, 0);
    if (deviceProp.major > 6)
    {
        std::cout << "Using half_float inference" << std::endl;
        params->net_params.half_float = true;
    }

    params->pipeline_params.train             = false;
    params->render_params.render_outliers     = false;
    params->train_params.checkpoint_directory = ep.dir;

    params->train_params.loss_vgg = 0;
    params->train_params.loss_l1  = 0;
    params->train_params.loss_mse = 0;

    params->train_params.loss_l1_depth  = 0;
    params->train_params.loss_mse_depth = 0;
    params->train_params.loss_log_depth = 0;


    current_best_gt = -1;

    pipeline = std::make_shared<NeuralPipeline>(params);
    pipeline->Train(false);
    pipeline->timer_system = &timer_system;



    ns = std::make_shared<NeuralScene>(scene, params);
    ns->to(device);
    ns->Train(0, false);

    rt_intrinsics = IntrinsicsModule(scene->scene_cameras.front().K);
    rt_extrinsics = PoseModule(scene->frames[0].pose);

    if (ns->camera->exposures_values.defined())
    {
        auto ex_cpu = ns->camera->exposures_values.cpu();
        SAIGA_ASSERT(scene->frames.size() == ex_cpu.size(0));
        for (int i = 0; i < scene->frames.size(); ++i)
        {
            float ex                        = ex_cpu[i][0][0][0].item().toFloat();
            scene->frames[i].exposure_value = ex + scene->dataset_params.scene_exposure_value;
        }
    }
}