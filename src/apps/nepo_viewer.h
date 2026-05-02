/**
 * Copyright (c) 2021 Darius Rückert
 * Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include "saiga/core/geometry/cameraAnimation.h"
#include "saiga/core/glfw/all.h"
#include "saiga/opengl/assets/AssetRenderSystem.h"
#include "saiga/opengl/assets/all.h"
#include "saiga/opengl/rendering/deferredRendering/deferredRendering.h"
#include "saiga/opengl/rendering/forwardRendering/forwardRendering.h"
#include "saiga/opengl/rendering/renderer.h"
#include "saiga/opengl/window/WindowTemplate.h"
#include "saiga/opengl/window/glfw_window.h"
#include "saiga/opengl/world/LineSoup.h"
#include "saiga/opengl/world/TextureDisplay.h"
#include "saiga/opengl/world/pointCloud.h"

#include "config.h"
#include "opengl/RealTimeRenderer.h"
#include "opengl/SceneViewer.h"

#include "viewer_base.h"
using namespace Saiga;


using WindowType              = glfw_Window;
constexpr WindowManagement wm = WindowManagement::GLFW;


class NePOViewer : public StandaloneWindow<wm, DeferredRenderer>,
                   public glfw_KeyListener,
                   glfw_MouseListener,
                   ViewerBase
{
   public:
    NePOViewer(std::string scene_dir, std::unique_ptr<DeferredRenderer> renderer_, std::unique_ptr<WindowType> window_);
    ~NePOViewer() {}


    void LoadSceneImpl();


    bool control_gl_camera = false;
    bool match_cameras     = false;
    int camera_id          = 0;
    int old_camera_id      = 0;

    void update(float dt) override
    {
        if (next_scene != current_scene)
        {
            LoadSceneImpl();
        }

        renderer->tone_mapper.params_dirty = true;


        if (control_gl_camera)
        {
            scene->gl_camera.update(dt);
            if (match_cameras)
            {
                scene->scene_camera.setModelMatrix(scene->gl_camera.getModelMatrix());
                scene->scene_camera.updateFromModel();
            }
        }
        else
        {
            scene->scene_camera.update(dt);
            if (match_cameras)
            {
                scene->gl_camera.setModelMatrix(scene->scene_camera.getModelMatrix());
                scene->gl_camera.updateFromModel();
            }
        }
        if (old_camera_id != camera_id)
        {
            scene->scene_camera.proj = scene->scene->GLProj(camera_id);
            scene->gl_camera.proj    = scene->scene_camera.proj;

//            auto w   = renderer->viewport_size.x() * render_scale;
//            auto h   = renderer->viewport_size.y() * render_scale;
//            auto K   = IntrinsicsPinholef(GLProjectionMatrix2CVCamera(scene->scene_camera.proj, w, h));
            auto K = scene->scene->scene_cameras[camera_id].K;
            scene->scene->scene_cameras[0].K = K;
            auto dis = neural_renderer->ns->intrinsics->DownloadDistortion()[0];
            neural_renderer->ns->intrinsics->SetPinholeIntrinsics(0, K, dis);
            auto K_new   = neural_renderer->ns->intrinsics->DownloadK()[0];
            scene->scene->scene_cameras[camera_id].Print(std::cout);

            old_camera_id = camera_id;
        }
    }

    void interpolate(float dt, float interpolation) override
    {
        if (renderer->use_mouse_input_in_3dview || renderer->use_mouse_input_in_3dview || mouse_in_gt)
        {
            if (control_gl_camera)
            {
                scene->gl_camera.interpolate(dt, interpolation);
                if (match_cameras)
                {
                    scene->scene_camera.setModelMatrix(scene->gl_camera.getModelMatrix());
                    scene->scene_camera.updateFromModel();
                }
            }
            else
            {
                scene->scene_camera.interpolate(dt, interpolation);
                if (match_cameras)
                {
                    scene->gl_camera.setModelMatrix(scene->scene_camera.getModelMatrix());
                    scene->gl_camera.updateFromModel();
                }
            }
        }
        mouse_in_gt = false;
    }

    void render(RenderInfo render_info) override;
    bool mouse_in_gt = false;


    void Recording(ImageInfo& fd);
    void TAA_eval(ImageInfo& fd);

    virtual void keyPressed(int key, int scancode, int mods) override
    {
        switch (key)
        {
            case GLFW_KEY_Q:
            {
                auto& f                                     = scene->scene->frames[scene->selected_capture];
                renderer->tone_mapper.params.exposure_value = f.exposure_value;
                camera->setModelMatrix(f.OpenglModel());
                camera->updateFromModel();
                break;
            }
            case GLFW_KEY_C:
            {
                // camera position where octreenodes are falsely flagged as not visible for the kemenate scene
                // camera.position = vec4(7.78279,3.08811,-1.99264,1);
                // camera.rot = quat(0.628998,-0.335133,0.664786,0.223816);
                mat4 rot   = make_mat4(quat(0.628998, -0.335133, 0.664786, 0.223816));
                mat4 trans = translate(vec3(7.78279, 3.08811, -1.99264));
                camera->setModelMatrix(trans * rot);
                camera->updateFromModel();

                mat4 trans_gl = translate(vec3(25.1998, 16.5495, -5.42794));
                mat4 rot_gl   = make_mat4(quat(0.591794, -0.209791, 0.762391, 0.156614));
                scene->gl_camera.setModelMatrix(trans_gl * rot_gl);
                scene->gl_camera.updateFromModel();
                break;
            }
            case GLFW_KEY_ESCAPE:
            {
                window->close();
                break;
            }
            default:
                break;
        };
    }

    void mousePressed(int key, int x, int y) override
    {
        ivec2 global_pixel = ivec2(x, y);
        ivec2 local_pixel  = renderer->WindowCoordinatesToViewport(global_pixel);

        switch (key)
        {
            case GLFW_MOUSE_BUTTON_RIGHT:
            {
                auto ray = ::camera->PixelRay(local_pixel.cast<float>(), renderer->viewport_size.x(),
                                              renderer->viewport_size.y(), true);
                scene->Select(ray);

                break;
            }
        }
    }
    float render_scale = 1.f;

   private:
    std::shared_ptr<LineVertexColoredAsset> spline_mesh;
    SplinePath camera_spline;

    ViewMode view_mode;
    std::shared_ptr<DirectionalLight> sun;
    TextureDisplay display;

    std::unique_ptr<Framebuffer> target_framebuffer;

    // video recording variables
    std::string recording_dir;
    std::string taa_dir;
};
