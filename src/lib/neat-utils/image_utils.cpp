/**
 * Copyright (c) 2024 Darius Rückert and Linus Franke
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "image_utils.h"

TemplatedImage<float> UndistortImage(ImageView<float> img, IntrinsicsPinholef K, Distortionf D,
                                     IntrinsicsPinholef target_K, ivec2 sizes_image, float scene_scale,
                                     unsigned int border_pixels)
{
    TemplatedImage<float> cp(sizes_image.y(), sizes_image.x());
    cp.create(sizes_image.y(), sizes_image.x());
    cp.makeZero();
#pragma omp parallel for
    for (int i_y = 0; i_y < cp.h; ++i_y)
    {
        for (int j_x = 0; j_x < cp.w; ++j_x)
        {
            vec2 p(j_x, i_y);

            p = target_K.unproject2(p);
            p = distortNormalizedPoint(p, D);
            p = K.normalizedToImage(p);

            p *= scene_scale;
            // if (p.y() < cp.h && p.y() >= 0 && p.x() < cp.w && p.x() >= 0)
            //   if(img.inImage(ivec2(p.x(),p.y())))
            // leave edges black
            if (p.y() >= border_pixels && p.y() < (img.height - border_pixels) && p.x() >= border_pixels &&
                p.x() <= (img.w - border_pixels))
            {
                cp(i_y, j_x) = img.inter(p.y(), p.x());
            }
        }
    }

    return cp;
}

template <typename T>
TemplatedImage<T> UndistortOCAMImage(ImageView<T> img, IntrinsicsPinholef K, IntrinsicsPinholef targetK,
                                     OCam<double> ocam, vec2 size_of_ocam_target_image, float scene_scale,
                                     unsigned int border_pixels)
{
    vec2 sizes_img = size_of_ocam_target_image;
    TemplatedImage<T> cp(sizes_img.y(), sizes_img.x());
    cp.create(sizes_img.y(), sizes_img.x());
    cp.makeZero();
    auto oc = ocam.cast<float>();

#pragma omp parallel for
    for (int i_y = 0; i_y < cp.h; ++i_y)
    {
        for (int j_x = 0; j_x < cp.w; ++j_x)
        {
            // vec3 px(j_x, i_y, 1);
            vec2 px = targetK.unproject2(vec2(j_x, i_y));

            // px = targetK.unproject(vec2(px.x(), px.y()), px.z());

            vec3 p_s = vec3(px.x(), px.y(), 1);
            vec2 p   = oc.Project(p_s);
            // p = vec2(p.y(), p.x());  // to future users: i removed this and switched i_y and j_x below.
            // this might have to change again depending on your data
            p *= scene_scale;


            // leave edges black
            if (p.y() >= border_pixels && p.y() < (img.height - border_pixels) && p.x() >= border_pixels &&
                p.x() <= (img.w - border_pixels))
            {
                // to future users: i switched i_y and j_x. this might have to change again depending on your data.
                cp(i_y, j_x) = img.inter(p.y(), p.x());
            }
        }
    }

    return cp;
}


std::vector<std::pair<TemplatedImage<ucvec3>, Sophus::SE3d>> UndistortOCAMImage_with_offset_poses(
    std::string image_file_name, ImageView<ucvec3> img, Sophus::SE3d pose, IntrinsicsPinholef K,
    IntrinsicsPinholef targetK, OCam<double> ocam, vec2 size_of_ocam_target_image, float scene_scale,
    unsigned int border_pixels)
{
    std::vector<Sophus::SE3d> pose_offsets;
    Eigen::Quaterniond image_rot_rectification_q;

    // this rotation rotates the image 90° according to filename (counter-clockwise for cam0, clockwise for others)
    if (image_file_name.find("cam0.jpg") != std::string::npos)
    {
        image_rot_rectification_q = Eigen::Quaterniond::FromAngleAxis(Saiga::radians(90.0), vec3(0, 0, 1));
    }
    else
    {
        image_rot_rectification_q = Eigen::Quaterniond::FromAngleAxis(Saiga::radians(-90.0), vec3(0, 0, 1));
    }
    Sophus::SO3d image_rot_rectification_so3(image_rot_rectification_q);

    Eigen::Quaterniond q = Eigen::Quaterniond::FromAngleAxis(Saiga::radians(0.0), vec3(0, 0, 1));
    pose_offsets.push_back(Sophus::SE3d(q, vec3(0, 0, 0)));

    float left_right_angle = 30;  // this angle seemed sufficient for the narnia dataset but nor for the i9 data
    left_right_angle       = 28;  // this angle seems right for the i9 data

    float up_down_angle = 45;  // this angle seemed sufficient for the narnia dataset but nor for the i9 data
    up_down_angle       = 35;  // this angle seems right for the i9 data

    // this transformation looks right and is about the maximum rotation that can be done for my ocam input images
    q = Eigen::Quaterniond::FromAngleAxis(Saiga::radians(left_right_angle), vec3(0, 1, 0));
    pose_offsets.push_back(Sophus::SE3d(q, vec3(0, 0, 0)));

    // this transformation looks left and is about the maximum rotation that can be done for my ocam input images
    q = Eigen::Quaterniond::FromAngleAxis(Saiga::radians(-left_right_angle), vec3(0, 1, 0));
    pose_offsets.push_back(Sophus::SE3d(q, vec3(0, 0, 0)));

    // this transformation looks up and is about the maximum rotation that can be done for my ocam input images
    q = Eigen::Quaterniond::FromAngleAxis(Saiga::radians(up_down_angle), vec3(1, 0, 0));
    pose_offsets.push_back(Sophus::SE3d(q, vec3(0, 0, 0)));

    // this transformation looks down and is about the maximum rotation that can be done for my ocam input images
    float down_angle = -up_down_angle;
    if (image_file_name.find("cam1.jpg") != std::string::npos)
    {
        down_angle = -30;
    }
    q = Eigen::Quaterniond::FromAngleAxis(Saiga::radians(down_angle), vec3(1, 0, 0));
    pose_offsets.push_back(Sophus::SE3d(q, vec3(0, 0, 0)));


    std::vector<std::pair<TemplatedImage<ucvec3>, Sophus::SE3d>> undistorted_images;

    vec2 sizes_img = size_of_ocam_target_image;
    for (int i = 0; i < pose_offsets.size(); ++i)
    {
        auto& p                 = pose_offsets[i];
        Sophus::SE3d tmp_pose   = Sophus::SE3d(pose.so3() * image_rot_rectification_so3 * p.so3(), pose.translation());
        Sophus::SE3d final_pose = Sophus::SE3d(pose.so3() * p.so3(), pose.translation());
        final_pose              = tmp_pose;
        TemplatedImage<ucvec3> cp(sizes_img.y(), sizes_img.x());
        cp.create(sizes_img.y(), sizes_img.x());
        cp.makeZero();
        auto oc = ocam.cast<float>();

#pragma omp parallel for
        for (int i_y = 0; i_y < cp.h; ++i_y)
        {
            for (int j_x = 0; j_x < cp.w; ++j_x)
            {
                // vec3 px(j_x, i_y, 1);
                vec2 px = targetK.unproject2(vec2(j_x, i_y));

                // px = targetK.unproject(vec2(px.x(), px.y()), px.z());

                Vec3 u_vpos = Vec3(px.x(), px.y(), 1);
                Vec3 wpos   = tmp_pose * u_vpos;
                Vec3 vpos   = pose.inverse() * wpos;


                vec2 spos = oc.Project(vpos);
                spos *= scene_scale;


                // leave edges black
                if (spos.y() >= border_pixels && spos.y() < (img.height - border_pixels) && spos.x() >= border_pixels &&
                    spos.x() <= (img.w - border_pixels))
                {
                    cp(i_y, j_x) = img.inter(spos.y(), spos.x());
                }
            }
        }
        undistorted_images.template emplace_back(cp, final_pose);
    }
    return undistorted_images;
}

template TemplatedImage<vec3> UndistortOCAMImage(ImageView<vec3> img, IntrinsicsPinholef K, IntrinsicsPinholef targetK,
                                                 OCam<double> ocam, vec2 size_of_ocam_target_image, float scene_scale,
                                                 unsigned int border_pixels);

template TemplatedImage<float> UndistortOCAMImage(ImageView<float> img, IntrinsicsPinholef K,
                                                  IntrinsicsPinholef targetK, OCam<double> ocam,
                                                  vec2 size_of_ocam_target_image, float scene_scale,
                                                  unsigned int border_pixels);

template TemplatedImage<ucvec3> UndistortOCAMImage(ImageView<ucvec3> img, IntrinsicsPinholef K,
                                                   IntrinsicsPinholef targetK, OCam<double> ocam,
                                                   vec2 size_of_ocam_target_image, float scene_scale,
                                                   unsigned int border_pixels);

torch::Tensor process_l1_image(torch::Tensor l1_img)
{
    l1_img *= 1.3;
    l1_img -= 0.3;
    l1_img.clamp_(0, 1);
    return l1_img;
}
torch::Tensor process_ssim_image(torch::Tensor ssim_map)
{
    ssim_map *= 1.3;
    ssim_map -= 0.3;
    ssim_map.clamp_(0, 1);
    return ssim_map;
}

torch::Tensor process_l2_image(torch::Tensor l2_map)
{
    const float fac = 0.001;
    l2_map *= (1.f + fac);
    l2_map -= fac;
    l2_map.clamp_(0, 1);
    return l2_map;
}

void write16bitImg(TemplatedImage<float> img, std::string path)
{
    TemplatedImage<unsigned short> img_16b(img.h, img.w);
    img_16b.create(img.h, img.w);
    img_16b.makeZero();
    for (int y = 0; y < img.height; ++y)
    {
        for (int x = 0; x < img.width; ++x)
        {
            img_16b(y, x) = (unsigned short)(clamp(img(y, x) * 65535.f, 0, 65535.f));
        }
    }
    img_16b.save(path);
}