/**
 * Copyright (c) 2021 Darius Rückert
 * Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#include "nepo_viewer.h"

#include "saiga/core/geometry/cameraAnimation.h"
#include "saiga/core/util/commandLineArguments.h"
#include "saiga/core/util/exif/TinyEXIF.h"

#include "rendering/Octree.h"

#include "git_sha1.h"


NePOViewer::NePOViewer(std::string scene_dir, std::unique_ptr<DeferredRenderer> renderer_,
                       std::unique_ptr<WindowType> window_)
    : StandaloneWindow<wm, DeferredRenderer>(std::move(renderer_), std::move(window_))
{
    main_menu.AddItem(
        "Saiga", "MODEL", [this]() { view_mode = ViewMode::MODEL; }, GLFW_KEY_F1, "F1");


    main_menu.AddItem(
        "Saiga", "NEURAL", [this]() { view_mode = ViewMode::NEURAL; }, GLFW_KEY_F2, "F2");


    main_menu.AddItem(
        "Saiga", "SPLIT_NEURAL", [this]() { view_mode = ViewMode::SPLIT_NEURAL; }, GLFW_KEY_F3, "F3");

    main_menu.AddItem(
        "Saiga", "DEBUG_ONLY", [this]() { view_mode = ViewMode::DEBUG_ONLY; }, GLFW_KEY_F4, "F4");

    std::cout << "Program Initialized!" << std::endl;

    std::cout << "Loading Scene " << scene_dir << std::endl;
    LoadScene(scene_dir);
    LoadSceneImpl();
    if (scene->scene->point_cloud.NumVertices() > 100000000)  // 100Million
    {
        scene->scene->point_cloud = UnifiedMesh();
    }

    std::filesystem::create_directories("videos/");
    recording_dir = "videos/" + scene->scene->scene_name + "/";
    std::filesystem::create_directories("taa_images/");
    taa_dir   = "taa_images/" + scene->scene->scene_name + "/";
    view_mode = ViewMode::SPLIT_NEURAL;
}


void NePOViewer::LoadSceneImpl()
{
    if (renderer->tone_mapper.auto_exposure || renderer->tone_mapper.auto_white_balance)
    {
        renderer->tone_mapper.download_tmp_values = true;
    }

    renderer->lighting.pointLights.clear();
    renderer->lighting.directionalLights.clear();
    renderer->lighting.spotLights.clear();

    ::camera = &scene->scene_camera;
    window->setCamera(camera);

    if (scene->scene->point_cloud.NumVertices() > 15000000)
    {
        // by default don't render very large point clouds in the viewport
        render_points = false;
    }
    auto& f = scene->scene->frames.front();
    camera->setModelMatrix(f.OpenglModel());
    camera->updateFromModel();

    scene->gl_camera.setModelMatrix(f.OpenglModel());
    scene->gl_camera.updateFromModel();

    renderer->params.useSSAO = false;
    sun                      = std::make_shared<DirectionalLight>();
    sun->ambientIntensity    = exp2(scene->scene->dataset_params.scene_exposure_value);
    sun->intensity           = 0;
    renderer->lighting.AddLight(sun);
    renderer->tone_mapper.params.exposure_value = scene->scene->dataset_params.scene_exposure_value;
}

void NePOViewer::render(RenderInfo render_info)
{
    if (renderObject && render_info.render_pass == RenderPass::Deferred)
    {
        if (!scene->model.mesh.empty())
        {
            if (renderTexture && scene->model.mesh.front().HasTC())
            {
                if (!object_tex)
                {
                    object_tex = std::make_shared<TexturedAsset>(scene->model);
                }
                object_tex->render(render_info.camera, mat4::Identity());
            }
            else
            {
                if (!object_col)
                {
                    scene->model.ComputeColor();
                    auto mesh = scene->model.CombinedMesh(VERTEX_POSITION | VERTEX_NORMAL | VERTEX_COLOR).first;
                    mesh.RemoveDoubles(0.001);
                    // mesh.SmoothVertexColors(10, 0);
                    object_col = std::make_shared<ColoredAsset>(mesh);
                }
                object_col->render(render_info.camera, mat4::Identity());
            }
        }
    }

    if (render_info.render_pass == RenderPass::Final)
    {
        if (view_mode == ViewMode::NEURAL || view_mode == ViewMode::DEBUG_ONLY)
        {
            auto fd           = scene->CurrentFrameData();
            fd.w              = fd.w * render_scale;
            fd.h              = fd.h * render_scale;
            fd.K              = fd.K.scale(render_scale);
            fd.exposure_value = renderer->tone_mapper.params.exposure_value;
            fd.white_balance  = renderer->tone_mapper.params.white_point;

            if (!neural_renderer)
            {
                neural_renderer = std::make_unique<RealTimeRenderer>(scene->scene);
            }
            neural_renderer->tone_mapper.params      = renderer->tone_mapper.params;
            neural_renderer->tone_mapper.tm_operator = renderer->tone_mapper.tm_operator;
            neural_renderer->tone_mapper.params.exposure_value -= scene->scene->dataset_params.scene_exposure_value;
            neural_renderer->tone_mapper.params_dirty = true;

            if (view_mode == ViewMode::NEURAL)
            {
                neural_renderer->timer_system.BeginFrame();
                neural_renderer->Render(fd);
                neural_renderer->timer_system.EndFrame();

                if (neural_renderer->use_gl_tonemapping)
                {
                    display.render(neural_renderer->output_texture_ldr.get(), ivec2(0, 0), renderer->viewport_size,
                                   true);
                }
                else
                {
                    display.render(neural_renderer->output_texture.get(), ivec2(0, 0), renderer->viewport_size, true);
                }
            }
            else if (view_mode == ViewMode::DEBUG_ONLY)
            {
                neural_renderer->timer_system.BeginFrame();
                neural_renderer->RenderColor(fd, neural_renderer->color_flags);
                neural_renderer->timer_system.EndFrame();

                if (neural_renderer->use_gl_tonemapping)
                {
                    display.render(neural_renderer->output_color.get(), ivec2(0, 0), renderer->viewport_size, true);
                }
                else
                {
                    display.render(neural_renderer->output_color.get(), ivec2(0, 0), renderer->viewport_size, true);
                }
            }
        }
    }

    // Debug view of point cloud + image frames
    if ((view_mode == ViewMode::SPLIT_NEURAL || view_mode == ViewMode::MODEL) &&
        render_info.render_pass == RenderPass::Forward)
    {
        if (render_debug)
        {
            scene->RenderDebug(render_info.camera);
        }


        if (spline_mesh)
        {
            glLineWidth(3);
            spline_mesh->renderForward(render_info.camera, mat4::Identity());
            glLineWidth(1);
        }

        if (render_points)
        {
            if (!scene->gl_points)
            {
                scene->gl_points = std::make_shared<NeuralPointCloudOpenGL>(scene->scene->point_cloud);
            }
            if (!scene->wirecube)
            {
                scene->wirecube = std::make_shared<WireCube>();
            }
            // Create a frame around the current gl-camera
            FrameData fd;
            fd.w              = renderer->viewport_size.x();
            fd.h              = renderer->viewport_size.y();
            fd.pose           = Sophus::SE3f::fitToSE3(scene->gl_camera.model * GL2CVView()).cast<double>();
            fd.K              = GLProjectionMatrix2CVCamera(camera->proj, fd.w, fd.h);
            fd.distortion     = scene->scene->scene_cameras.front().distortion;
            fd.exposure_value = scene->scene->dataset_params.scene_exposure_value;
            {
                auto tim = renderer->timer->Measure("GL_POINTS render");
                scene->gl_points->render(fd, 0);
            }
            {
                if (neural_renderer)
                {
                    auto tim = renderer->timer->Measure("Cubes render");
                    for (int i = 0; i < neural_renderer->ns->octree->bfs_tree.size(); ++i)
                    {
                        if (neural_renderer->ns->octree_cuda->hv_visible_particle_counts[i] > 0)
                        {
                            std::shared_ptr<OctreeNode> on = neural_renderer->ns->octree->bfs_tree[i].second;
                            vec3 cols[] = {{1, 1, 1},   {1, 1, 0},     {1, 0, 1},       {1, 0, 0},     {0, 1, 1},
                                           {0, 1, 0},   {0, 0, 1},     {0.5, 0.5, 0.5}, {0.5, 0.5, 0}, {0.5, 0, 0.5},
                                           {0.5, 0, 0}, {0, 0.5, 0.5}, {0, 0.5, 0},     {0, 0, 0.5},   {0.1, 0.1, 0.1}};
                            // order: white, yellow, magenta, red, cyan, green, blue, grey, ... repeat but darker
                            scene->wirecube->setScale(on->max - on->min);
                            scene->wirecube->setPosition((on->min + on->max) / 2);
                            scene->wirecube->calculateModel();
                            vec3 c     = cols[min(neural_renderer->ns->octree->bfs_tree[i].first, 16)];
                            vec4 color = vec4(c.x(), c.y(), c.z(), 1);
                            scene->wirecube->render(&scene->gl_camera, color);
                        }
                    }
                }
            }
        }


        if (renderWireframe)
        {
            glEnable(GL_POLYGON_OFFSET_LINE);
            //        glLineWidth(1);
            glPolygonOffset(0, -500);

            // object.renderWireframe(cam);
            glDisable(GL_POLYGON_OFFSET_LINE);
        }
    }

    if (render_info.render_pass == RenderPass::GUI)
    {
        if (ImGui::Begin("Video Recording"))
        {
        }
        ImGui::End();
        if (ImGui::Begin("TAA Eval"))
        {
        }
        ImGui::End();
        ViewerBase::imgui();


        ImGui::Begin("Model Viewer");

        ImGui::SliderFloat("render_scale", &render_scale, 0.1, 2);


        if (neural_renderer)
        {
            if (ImGui::Button("Set to closest frame"))
            {
                auto& f = scene->scene->frames[neural_renderer->current_best_gt];
                ::camera->setModelMatrix(f.OpenglModel());
                ::camera->updateFromModel();
                renderer->tone_mapper.params.exposure_value = f.exposure_value;
                renderer->tone_mapper.params_dirty          = true;
            }

            ImGui::Separator();
            ImGui::Checkbox("Control GL Camera", &control_gl_camera);
            ImGui::Checkbox("Match Cameras", &match_cameras);
            ImGui::DragInt("Camera ID", &camera_id, 0.1, 0, scene->scene->scene_cameras.size() - 1);

            ImGui::Separator();

            ImGui::DragFloat("Screen size octree cutoff",
                             &neural_renderer->ns->params->render_params.screen_size_cutoff, 1000, 0, 3000000);
            ImGui::DragFloat("Screen size cutoff per layer",
                             &neural_renderer->ns->params->render_params.screen_size_cutoff_per_layer_divisor, 0.1, 1,
                             5);
            ImGui::DragInt("Point Budget", &neural_renderer->ns->octree_cuda->point_budget, 1000, -1, 30000000);

            ImGui::Separator();
            ImGui::Checkbox("Limit Layers", &neural_renderer->ns->octree_cuda->limit_layers);
            ImGui::DragInt("Render Layer...", &neural_renderer->ns->octree_cuda->render_layer, 0.1, 0,
                           neural_renderer->ns->octree->bfs_tree.back().first);
            ImGui::Checkbox("...and all parents", &neural_renderer->ns->octree_cuda->render_layer_and_parents);
            ImGui::Checkbox("...and all children", &neural_renderer->ns->octree_cuda->render_layer_and_children);
            ImGui::Separator();

            ImGui::Separator();
            ImGui::Checkbox("Show Depth", &neural_renderer->ns->params->render_params.show_depth);
            if (neural_renderer->ns->params->render_params.show_depth)
            {
                if (!neural_renderer->ns->params->train_params.network_output_depth_images)
                {
                    neural_renderer->ns->params->render_params.show_depth_of_points = true;
                }
                else
                {
                    ImGui::Checkbox("Show Point Depth",
                                    &neural_renderer->ns->params->render_params.show_depth_of_points);
                }
            }
            ImGui::Checkbox("Fill Depth Layers", &neural_renderer->ns->params->render_params.fill_depth_layers);
            ImGui::Checkbox("Copy Depth Layers", &neural_renderer->ns->params->render_params.copy_depth_layers);
            ImGui::DragInt("Num Depth Layers", &neural_renderer->ns->params->render_params.num_depth_layers_to_combine,
                           0.05f, 0, neural_renderer->ns->params->net_params.num_layers);

            ImGui::DragFloat("Min", &neural_renderer->ns->params->render_params.min_depth, 0.01f, 0.01f, 1000.0f);
            ImGui::DragFloat("Max", &neural_renderer->ns->params->render_params.max_depth, 0.01f, 0.01f, 1000.0f);
            ImGui::DragFloat("Fill Value", &neural_renderer->ns->params->train_params.depth_fill_value, 0.01f, -1.0f,
                             1.0f);
            ImGui::Text("Min: %.2f", neural_renderer->ns->params->render_params.min_recorded_depth);
            ImGui::Text("Max: %.2f", neural_renderer->ns->params->render_params.max_recorded_depth);
            static bool set_depth_range_to_min_max = true;
            ImGui::Checkbox("Set Depth Range to Min/Max", &set_depth_range_to_min_max);
            if(set_depth_range_to_min_max) {
                neural_renderer->ns->params->render_params.min_depth = neural_renderer->ns->params->render_params.min_recorded_depth;
                neural_renderer->ns->params->render_params.max_depth = neural_renderer->ns->params->render_params.max_recorded_depth;
            }

            ImGui::DragFloat("Epsilon_push_back", &neural_renderer->ns->params->render_params.depth_epsilon_push_back, 0.01f, 0.0f, 1.0f);
            ImGui::DragFloat("Depth accept factor", &neural_renderer->ns->params->render_params.depth_accept_influence_factor, 0.01f, 0.0f, 1.0f);
            ImGui::Checkbox("Fill Before Render", &neural_renderer->ns->params->render_params.fill_depth_before_render);

            ImGui::Separator();
            static bool old_enable_taa = neural_renderer->ns->params->render_params.enable_taa;
            ImGui::Checkbox("Enable TAA", &neural_renderer->ns->params->render_params.enable_taa);
            ImGui::Checkbox("Clamp Color", &neural_renderer->ns->params->render_params.taa_clamp_color);
            ImGui::DragInt("Clamp Radius", &neural_renderer->ns->params->render_params.taa_clamp_radius, 0.1, 0, 3);
            ImGui::DragFloat("Mix Factor", &neural_renderer->ns->params->render_params.taa_mix_factor, 0.01, 0, 1);
            ImGui::DragFloat("Jitter Radius", &neural_renderer->ns->params->render_params.taa_jitter_radius, 0.1, 0,
                             10);
            //            static int taa_mode = 0;
            //            ImGui::RadioButton("TAA before combine", &taa_mode, 0);
            //            ImGui::RadioButton("TAA after combine", &taa_mode, 1);
            //            ImGui::RadioButton("TAA reproj forward", &taa_mode, 2);
            //            ImGui::RadioButton("TAA reproj backward", &taa_mode, 3);
            //            neural_renderer->ns->params->render_params.taa_mode =
            //            static_cast<RenderParams::TAAMode>(taa_mode);
            ImGui::Separator();

            ImGui::Separator();

            static float qw, qx, qy, qz;
            static float tx, ty, tz;
            static bool first = true;

            if (first)
            {
                auto m    = scene->scene_camera.getModelMatrix() * GL2CVView();
                auto pose = Sophus::SE3d(m);
                tx        = pose.translation().x();
                ty        = pose.translation().y();
                tz        = pose.translation().z();
                qw        = pose.so3().unit_quaternion().w();
                qx        = pose.so3().unit_quaternion().x();
                qy        = pose.so3().unit_quaternion().y();
                qz        = pose.so3().unit_quaternion().z();
                first     = false;
            }
            ImGui::DragFloat("qw", &qw, 0.001, -1, 1);
            ImGui::DragFloat("qx", &qx, 0.001, -1, 1);
            ImGui::DragFloat("qy", &qy, 0.001, -1, 1);
            ImGui::DragFloat("qz", &qz, 0.001, -1, 1);
            ImGui::DragFloat("tx  ", &tx, 0.001, -5, 5);
            ImGui::DragFloat("ty  ", &ty, 0.001, -5, 5);
            ImGui::DragFloat("tz  ", &tz, 0.001, -5, 5);
            if (ImGui::Button("Set Pose"))
            {
                auto mat = Sophus::SE3d(Quat(qw, qx, qy, qz), Vec3(tx, ty, tz)).matrix().cast<float>() * CV2GLView();
                scene->scene_camera.setModelMatrix(mat);
                scene->scene_camera.updateFromModel();
            }
        }
        ImGui::End();

        auto fd = scene->CurrentFrameData();

        fd.w              = fd.w * render_scale;
        fd.h              = fd.h * render_scale;
        fd.K              = fd.K.scale(render_scale);
        fd.exposure_value = renderer->tone_mapper.params.exposure_value;
        fd.white_balance  = renderer->tone_mapper.params.white_point;


        if (view_mode == ViewMode::SPLIT_NEURAL)
        {
            if (!neural_renderer)
            {
                neural_renderer = std::make_unique<RealTimeRenderer>(scene->scene);
            }
            mouse_in_gt                              = neural_renderer->mouse_on_view;
            neural_renderer->tone_mapper.params      = renderer->tone_mapper.params;
            neural_renderer->tone_mapper.tm_operator = renderer->tone_mapper.tm_operator;
            neural_renderer->tone_mapper.params.exposure_value -= scene->scene->dataset_params.scene_exposure_value;
            neural_renderer->tone_mapper.params_dirty = true;
            // neural_renderer->tone_mapper.params_dirty |= renderer->tone_mapper.params_dirty;
            neural_renderer->Forward(&scene->scene_camera, fd);
        }

        if (ImGui::Begin("Video Recording"))
        {
            Recording(fd);
        }
        ImGui::End();

        if (ImGui::Begin("TAA Eval"))
        {
            TAA_eval(fd);
        }
        ImGui::End();
    }
}

void NePOViewer::Recording(ImageInfo& fd)
{
    std::string out_dir = recording_dir;

    static bool is_recording = false;
    static bool downscale_gt = false;

    static bool interpolate_exposure = false;

    static bool record_debug  = true;
    static bool record_gt     = true;
    static bool record_neural = true;
    static bool record_depth  = true;
    ImGui::Checkbox("record_debug", &record_debug);
    ImGui::Checkbox("record_gt", &record_gt);
    ImGui::Checkbox("record_neural", &record_neural);
    ImGui::Checkbox("record_depth", &record_depth);
    ImGui::Checkbox("downscale_gt", &downscale_gt);


    static std::vector<SplineKeyframe> traj;


    auto insert = [this](int id)
    {
        SplineKeyframe kf;
        kf.user_index = id;
        kf.pose       = scene->scene->frames[id].pose;
        camera_spline.Insert(kf);
    };

    bool update_curve         = false;
    static bool hdr_video_gen = false;

    static int current_frame = 0;

    if (is_recording)
    {
        std::string frame_name = std::to_string(current_frame) + ".png";

        if (record_neural)
        {
            SAIGA_ASSERT(neural_renderer);
            auto frame = neural_renderer->DownloadRender();
            frame.save(out_dir + "/neural/" + frame_name);
        }
        if (record_debug)
        {
            SAIGA_ASSERT(neural_renderer);
            auto frame = neural_renderer->DownloadColor();
            frame.save(out_dir + "/debug/" + frame_name);
        }

        if (record_gt)
        {
            SAIGA_ASSERT(neural_renderer);
            TemplatedImage<ucvec4> frame = neural_renderer->DownloadGt();

            if (downscale_gt)
            {
                TemplatedImage<ucvec4> gt_small(frame.h / 2, frame.w / 2);
                frame.getImageView().copyScaleDownPow2(gt_small.getImageView(), 2);
                frame = gt_small;
            }
            frame.save(out_dir + "/gt/" + frame_name);
        }
        if (record_depth)
        {
            SAIGA_ASSERT(neural_renderer);
            auto frame = neural_renderer->DownloadDepth();
            frame.save(out_dir + "/depth/" + frame_name);
        }

        current_frame++;


        if (current_frame == traj.size() || ImGui::Button("stop recording"))
        {
            is_recording = false;
            std::vector<Sophus::SE3d> recording_poses;
            for (int i = 0; i < traj.size(); ++i)
            {
                recording_poses.push_back(traj[i].pose);
            }

            auto now       = std::chrono::system_clock::now();
            auto in_time_t = std::chrono::system_clock::to_time_t(now);
            std::stringstream ss;
            ss << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d_%T");
            std::string time_str = ss.str();

            SceneData::SavePoses(recording_poses, out_dir + "/" + time_str + "_poses.txt");

            std::ofstream test_indices(out_dir + "/" + time_str + "_test_indices.txt");
            for (int i = 0; i < traj.size(); ++i)
            {
                test_indices << i << std::endl;
            }

            std::string file_name = std::filesystem::path(neural_renderer->scene->frames[0].target_file).filename();
            std::ofstream images_txt(out_dir + "/" + time_str + "_images.txt");
            std::ofstream maks_txt(out_dir + "/" + time_str + "_masks.txt");
            for (int i = 0; i < traj.size(); ++i)
            {
                images_txt << file_name << std::endl;
                maks_txt << std::endl;
            }
        }
    }

    if (ImGui::Button("preset lighthouse"))
    {
        camera_spline.keyframes.clear();
        camera_spline.frame_rate = 60;

        std::vector<int> kfs = {108, 108, 121, 138, 6, 43, 71, 90, 108, 108};
        for (auto i : kfs)
        {
            insert(i);
        }
        renderer->tone_mapper.params.exposure_value = 0;
        renderer->tone_mapper.params_dirty          = true;

        update_curve = true;
    }

    if (ImGui::Button("preset m60"))
    {
        camera_spline.keyframes.clear();
        camera_spline.frame_rate = 60;

        std::vector<int> kfs = {0, 0, 148, 27, 190, 67, 84, 90, 96, 277, 290, 303, 0, 0};
        for (auto i : kfs)
        {
            insert(i);
        }
        renderer->tone_mapper.params.exposure_value = scene->scene->frames[kfs[0]].exposure_value;
        renderer->tone_mapper.params_dirty          = true;

        update_curve = true;
    }

    if (ImGui::Button("preset playground"))
    {
        camera_spline.keyframes.clear();
        camera_spline.frame_rate = 60;

        std::vector<int> kfs = {0, 0, 23, 52, 73, 88, 98, 136, 157, 170, 0, 0};
        for (auto i : kfs)
        {
            insert(i);
        }
        renderer->tone_mapper.params.exposure_value = 0;
        renderer->tone_mapper.params_dirty          = true;

        update_curve = true;
    }

    if (ImGui::Button("preset train"))
    {
        camera_spline.keyframes.clear();
        camera_spline.frame_rate = 60;

        std::vector<int> kfs = {0, 0, 13, 20, 30, 40, 50, 207, 95, 100, 110, 120, 130, 140, 150, 160, 0, 0};
        for (auto i : kfs)
        {
            insert(i);
        }
        renderer->tone_mapper.params.exposure_value = scene->scene->frames[kfs[0]].exposure_value;
        renderer->tone_mapper.params_dirty          = true;

        update_curve = true;
    }

    if (ImGui::Button("preset kemenate"))
    {
        ::camera->position = vec4(7.79858, 1.07699, -0.849739, 1);
        ::camera->rot      = quat(0.731483, -0.00347084, 0.68185, 0.00113975);
    }


    if (ImGui::Button("preset boat"))
    {
        camera_spline.keyframes.clear();
        camera_spline.frame_rate = 60;

        std::vector<int> kfs = {// outer circle
                                568, 568, 568, 590, 679, 556, 68, 101, 146, 190, 224, 290, 346, 446, 490, 590, 194,
                                // inner
                                442, 447, 462, 474, 475, 477, 372,
                                // close up sign
                                543, 548, 548, 541, 398,
                                // end
                                396, 664, 663, 663, 663};
        for (auto i : kfs)
        {
            insert(i);
        }

        renderer->tone_mapper.params.exposure_value = 14.1;
        renderer->tone_mapper.params_dirty          = true;
        renderer->tone_mapper.tm_operator           = 4;

        neural_renderer->use_gl_tonemapping = true;

        camera_spline.time_in_seconds = 30;
        downscale_gt                  = true;

        update_curve = true;
    }

    if (ImGui::Button("preset boat hdr stuff"))
    {
        camera_spline.keyframes.clear();
        camera_spline.frame_rate = 30;

        std::vector<int> kfs = {663, 663, 663, 663};
        for (auto i : kfs)
        {
            insert(i);
        }
        renderer->tone_mapper.params.exposure_value = 14.1;
        renderer->tone_mapper.params_dirty          = true;
        renderer->tone_mapper.tm_operator           = 4;


        auto exp_ref    = scene->scene->frames[kfs[0]].exposure_value;
        auto exp_target = 13;

        std::vector<double> x;
        x.push_back(1);
        for (auto& k : camera_spline.keyframes)
        {
            k.user_data = x;
        }


        camera_spline.keyframes[0].user_data[0] = exp_ref;
        camera_spline.keyframes[1].user_data[0] = exp_ref;
        camera_spline.keyframes[2].user_data[0] = exp_target;
        camera_spline.keyframes[3].user_data[0] = exp_target;

        hdr_video_gen = true;

        camera_spline.time_in_seconds = 15;

        update_curve = true;
    }

    if (ImGui::Button("playground extrapolation1"))
    {
        ::camera->position = vec4(2.97414, -2.65628, 4.64867, 1);
        ::camera->rot      = quat(0.0477469, 0.270376, -0.280752, 0.919671);
        ::camera->calculateModel();
        ::camera->updateFromModel();

        std::cout << Sophus::SE3f::fitToSE3(camera->model * GL2CVView()).cast<double>() << std::endl;
        std::cout << Sophus::SE3f::fitToSE3(camera->model * GL2CVView()).cast<double>().inverse() << std::endl;
    }

    if (ImGui::Button("playground extrapolation2"))
    {
        camera->position = vec4(-3.72784, -2.68887, -5.74922, 1);
        camera->rot      = quat(-0.190701, -0.93891, -0.0748287, 0.276543);
        ::camera->calculateModel();
        ::camera->updateFromModel();
        std::cout << Sophus::SE3f::fitToSE3(camera->model * GL2CVView()).cast<double>() << std::endl;
        std::cout << Sophus::SE3f::fitToSE3(camera->model * GL2CVView()).cast<double>().inverse() << std::endl;
    }


    update_curve |= camera_spline.imgui();

    if (ImGui::Button("add yellow frame"))
    {
        if (scene->selected_capture >= 0)
        {
            insert(scene->selected_capture);
            update_curve = true;
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("remove yellow frame"))
    {
        int id = -1;
        for (int i = 0; i < camera_spline.keyframes.size(); ++i)
        {
            if (camera_spline.keyframes[i].user_index == scene->selected_capture)
            {
                id = i;
            }
        }
        std::cout << "remove id " << id << " selected " << scene->selected_capture << std::endl;
        if (id != -1)
        {
            camera_spline.keyframes.erase(camera_spline.keyframes.begin() + id);
            update_curve = true;
        }
    }

    if (ImGui::Button("add gl camera"))
    {
        SplineKeyframe kf;
        kf.user_index = 0;
        kf.pose       = Sophus::SE3f::fitToSE3(scene->scene_camera.model * GL2CVView()).cast<double>();
        camera_spline.Insert(kf);
        update_curve = true;
    }

    if (update_curve)
    {
        for (auto& f : scene->scene->frames)
        {
            f.display_color = vec4(1, 0, 0, 1);
        }
        for (auto& kf : camera_spline.keyframes)
        {
            scene->scene->frames[kf.user_index].display_color = vec4(0, 1, 0, 1);
        }
        camera_spline.updateCurve();

        auto mesh = camera_spline.ProxyMesh();
        if (mesh.NumVertices() > 0)
        {
            spline_mesh = std::make_shared<LineVertexColoredAsset>(
                mesh.SetVertexColor(exp2(scene->scene->dataset_params.scene_exposure_value) * vec4(0, 1, 0, 1)));
        }
    }

    if (!is_recording && ImGui::Button("start recording"))
    {
        SAIGA_ASSERT(neural_renderer);
        neural_renderer->current_best_gt = -1;
        is_recording                     = true;
        traj                             = camera_spline.Trajectory();
        current_frame                    = 0;
        std::filesystem::create_directories(out_dir);
        if (record_debug)
        {
            std::filesystem::remove_all(out_dir + "/debug");
            std::filesystem::create_directories(out_dir + "/debug");
        }
        if (record_gt)
        {
            std::filesystem::remove_all(out_dir + "/gt");
            std::filesystem::create_directories(out_dir + "/gt");
        }
        if (record_neural)
        {
            std::filesystem::remove_all(out_dir + "/neural");
            std::filesystem::create_directories(out_dir + "/neural");
        }
        if (record_depth)
        {
            std::filesystem::remove_all(out_dir + "/depth");
            std::filesystem::create_directories(out_dir + "/depth");
        }
    }

    if (is_recording && !traj.empty())
    {
        auto frame = traj[current_frame];

        mat4 model = frame.pose.matrix().cast<float>() * CV2GLView();

        if (interpolate_exposure)
        {
            float alpha  = 0.001;
            auto new_exp = scene->scene->frames[neural_renderer->current_best_gt].exposure_value;
            renderer->tone_mapper.params.exposure_value =
                (1 - alpha) * renderer->tone_mapper.params.exposure_value + alpha * new_exp;
            renderer->tone_mapper.params_dirty = true;
        }


        if (hdr_video_gen)
        {
            auto new_exp                                = frame.user_data[0];
            renderer->tone_mapper.params.exposure_value = new_exp;
            renderer->tone_mapper.params_dirty          = true;
        }

        ::camera->setModelMatrix(model);
        ::camera->updateFromModel();
    }
}

void NePOViewer::TAA_eval(ImageInfo& fd)
{
    std::string out_dir = taa_dir;

    static bool record_all_test_frames = false;

    static bool is_recording = false;
    static bool downscale_gt = false;

    static bool interpolate_exposure = false;

    static bool record_debug  = false;
    static bool record_neural = true;
    static bool record_depth  = false;

    static std::vector<SplineKeyframe> traj;

    static int last_test_index = -1;

    ImGui::Checkbox("record_debug", &record_debug);
    ImGui::Checkbox("record_neural", &record_neural);
    ImGui::Checkbox("record_depth", &record_depth);
    ImGui::Checkbox("downscale_gt", &downscale_gt);

    ImGui::DragInt("Num Interpolation Frames", &neural_renderer->ns->params->render_params.num_interpolation_frames,
                   0.1, 1, 60);
    ImGui::DragFloat("Offset Raduis", &neural_renderer->ns->params->render_params.interpolation_offset_radius, 0.1, 1,
                     60);
    ImGui::DragFloat("Mix Factor", &neural_renderer->ns->params->render_params.taa_mix_factor, 0.01, 0, 1);

    static int current_frame = 0;

    if (is_recording)
    {
        int frame_index = std::max(0, last_test_index);
        std::string frame_name =
            std::filesystem::path(scene->scene->frames[frame_index].target_file).filename().replace_extension("png");

        if (current_frame == traj.size() - 1)
        {
            if (record_neural)
            {
                SAIGA_ASSERT(neural_renderer);
                auto frame = neural_renderer->DownloadRender();
                std::stringstream stream;
                stream << std::fixed << std::setprecision(2)
                       << neural_renderer->ns->params->render_params.taa_mix_factor;
                std::string s = stream.str();
                frame.save(out_dir + "/neural_" + s + "/" + frame_name);
            }
            if (record_debug)
            {
                SAIGA_ASSERT(neural_renderer);
                auto frame = neural_renderer->DownloadColor();
                frame.save(out_dir + "/debug/" + frame_name);
            }

            if (record_depth)
            {
                SAIGA_ASSERT(neural_renderer);
                auto frame = neural_renderer->DownloadDepth();
                frame.save(out_dir + "/depth/" + frame_name);
            }
        }

        current_frame++;

        bool stop_recording = ImGui::Button("stop recording");
        if (current_frame == traj.size() || stop_recording)
        {
            is_recording = false;
            if (stop_recording)
            {
                record_all_test_frames = false;
                last_test_index        = -1;
            }
            std::vector<Sophus::SE3d> recording_poses;
            for (int i = 0; i < traj.size(); ++i)
            {
                recording_poses.push_back(traj[i].pose);
            }

            auto now       = std::chrono::system_clock::now();
            auto in_time_t = std::chrono::system_clock::to_time_t(now);
            std::stringstream ss;
            ss << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d_%T");
            std::string time_str = ss.str();

            SceneData::SavePoses(recording_poses, out_dir + "/" + time_str + "_poses.txt");

            std::ofstream test_indices(out_dir + "/" + time_str + "_test_indices.txt");
            for (int i = 0; i < traj.size(); ++i)
            {
                test_indices << i << std::endl;
            }

            std::string file_name = std::filesystem::path(neural_renderer->scene->frames[0].target_file).filename();
            std::ofstream images_txt(out_dir + "/" + time_str + "_images.txt");
            std::ofstream maks_txt(out_dir + "/" + time_str + "_masks.txt");
            for (int i = 0; i < traj.size(); ++i)
            {
                images_txt << file_name << std::endl;
                maks_txt << std::endl;
            }
        }
    }
    if (!is_recording && ImGui::Button("start recording ALL"))
    {
        last_test_index        = -1;
        record_all_test_frames = true;
    }

    if (!is_recording && (ImGui::Button("start recording") || record_all_test_frames))
    {
        SAIGA_ASSERT(neural_renderer);

        // 1.  Separate indices
        auto all_indices                   = scene->scene->Indices();
        auto [train_indices, test_indices] = neural_renderer->params->train_params.Split(all_indices);

        //        if (std::filesystem::exists(neural_renderer->params->train_params.split_index_file_train))
        //        {
        //            train_indices = neural_renderer->params->train_params.ReadIndexFile(
        //                neural_renderer->params->train_params.split_index_file_train);
        //        }

        if (std::filesystem::exists(neural_renderer->params->train_params.split_index_file_test))
        {
            test_indices = neural_renderer->params->train_params.ReadIndexFile(
                neural_renderer->params->train_params.split_index_file_test);
        }

        for (auto idx : test_indices)
        {
            if (idx > last_test_index)
            {
                last_test_index         = idx;
                scene->selected_capture = last_test_index;
                break;
            }
        }
        if (last_test_index == test_indices.back())
        {
            record_all_test_frames = false;
        }

        neural_renderer->ns->params->render_params.poses.clear();
        traj.clear();
        auto& par = neural_renderer->ns->params->render_params;
        auto pose = scene->scene->frames[last_test_index].pose;
        vec3 dir  = Saiga::Random::sphericalRand(par.interpolation_offset_radius);

//        renderer->tone_mapper.params.exposure_value = scene->scene->frames[last_test_index].exposure_value;
        renderer->tone_mapper.params.exposure_value =
            0.5f * (scene->scene->frames[max(last_test_index - 1, 0)].exposure_value +
                    scene->scene->frames[min(last_test_index + 1UL, scene->scene->frames.size() - 1)].exposure_value);

        for (int i = par.num_interpolation_frames; i >= 0; --i)
        {
            auto interpolated_pose = pose;
            interpolated_pose.translation() += float(i) / par.num_interpolation_frames * dir;
            par.poses.push_back(interpolated_pose);
            SplineKeyframe kf;
            kf.user_index = 0;
            kf.pose       = interpolated_pose;
            traj.push_back(kf);
        }

        neural_renderer->current_best_gt = last_test_index;
        is_recording                     = true;
        current_frame                    = 0;
        std::filesystem::create_directories(out_dir);
        if (record_debug)
        {
            std::filesystem::create_directories(out_dir + "/debug");
        }
        if (record_neural)
        {
            std::stringstream stream;
            stream << std::fixed << std::setprecision(2) << neural_renderer->ns->params->render_params.taa_mix_factor;
            std::string s = stream.str();
            std::filesystem::create_directories(out_dir + "/neural_" + s);
        }
        if (record_depth)
        {
            std::filesystem::create_directories(out_dir + "/depth");
        }
    }

    if (is_recording && !traj.empty())
    {
        auto frame = traj[current_frame];

        mat4 model = frame.pose.matrix().cast<float>() * CV2GLView();

        if (interpolate_exposure)
        {
            float alpha  = 0.001;
            auto new_exp = scene->scene->frames[neural_renderer->current_best_gt].exposure_value;
            renderer->tone_mapper.params.exposure_value =
                (1 - alpha) * renderer->tone_mapper.params.exposure_value + alpha * new_exp;
            renderer->tone_mapper.params_dirty = true;
        }


        ::camera->setModelMatrix(model);
        ::camera->updateFromModel();
    }
}

int main(int argc, char* argv[])
{
    std::cout << "Git ref: " << GIT_SHA1 << std::endl;

    float render_scale = 1.0f;
    std::string scene_dir;
    CLI::App app{"NePO Viewer for Scenes", "nepo_viewer"};
    app.add_option("--scene_dir", scene_dir)->required();
    app.add_option("--render_scale", render_scale);
    CLI11_PARSE(app, argc, argv);


    // This should be only called if this is a sample located in saiga/samples
    initSaigaSample();

    WindowParameters windowParameters;
    OpenGLParameters openglParameters;
    DeferredRenderingParameters rendererParameters;
    windowParameters.fromConfigFile("config.ini");
    rendererParameters.hdr = true;

    auto window   = std::make_unique<WindowType>(windowParameters, openglParameters);
    auto renderer = std::make_unique<DeferredRenderer>(*window, rendererParameters);


    MainLoopParameters mlp;
    NePOViewer viewer(scene_dir, std::move(renderer), std::move(window));
    viewer.render_scale = render_scale;
    viewer.run(mlp);
}
