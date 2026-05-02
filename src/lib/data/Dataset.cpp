/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#include "Dataset.h"

#include "saiga/core/image/diskImage.h"
#include "saiga/vision/cameraModel/Intrinsics4.h"
#include "saiga/vision/torch/RandomCrop.h"


TemplatedImage<vec2> InitialUVImage(int h, int w)
{
    TemplatedImage<vec2> uv_target;
    uv_target.create(h, w);


    for (int i : uv_target.rowRange())
    {
        for (int j : uv_target.colRange())
        {
            // int y = h - i - 1;
            vec2 texel(j, i);
            texel.x() /= (w - 1);
            texel.y() /= (h - 1);
            vec2 centered_uv = (vec2(texel) - vec2(0.5, 0.5)) * 2;

            uv_target(i, j) = centered_uv;
        }
    }

    SAIGA_ASSERT(uv_target.getImageView().isFinite());
    return uv_target;
}


SceneDataTrainSampler::SceneDataTrainSampler(std::shared_ptr<SceneData> dataset, std::vector<int> indices,
                                             bool down_scale, ivec2 crop_size, int inner_batch_size,
                                             bool use_image_mask, bool use_depth_image, bool use_crop_scale,
                                             float crop_scale)
    : inner_batch_size(inner_batch_size),
      scene(dataset),
      indices(indices),
      down_scale(down_scale),
      use_image_mask(use_image_mask),
      use_depth_image(use_depth_image)
{
    // image_size_input = ivec2(dataset->scene_cameras.front().w, dataset->scene_cameras.front().h);
    for (auto& cam : dataset->scene_cameras)
    {
        // all cameras must have the same image size
        // SAIGA_ASSERT(cam.w == image_size_input(0));
        // SAIGA_ASSERT(cam.h == image_size_input(1));
        image_size_input.push_back({cam.w, cam.h});

        if (down_scale)
        {
            if (use_crop_scale)
            {
                ivec2 cropped_size(cam.w * crop_scale, cam.h * crop_scale);
                image_size_crop.push_back(cropped_size);
            }
            else
            {
                SAIGA_ASSERT(crop_size(0) > 0);
                image_size_crop.push_back(crop_size);
            }
        }
        else
        {
            image_size_crop.push_back({cam.w, cam.h});
        }
        uv_target.push_back(InitialUVImage(cam.h, cam.w));
    }
}


template <typename T>
void warpPerspectiveFromCrop(ivec2 src_img_size, ImageView<T> crop, ImageView<T> dst, vec2 offset,
                             IntrinsicsPinholef dst_2_src)
{
    for (auto y : dst.rowRange())
    {
        for (auto x : dst.colRange())
        {
            vec2 p(x, y);
            vec2 ip      = dst_2_src.normalizedToImage(p);
            float dx     = ip(0);
            float dy     = ip(1);
            bool inImage = dx >= 0 && dx < src_img_size.x() && dy >= 0 && dy < src_img_size.y();
            if (inImage)
            {
                float dxo = dx - offset.x();
                float dyo = dy - offset.y();

                auto res_crop = crop.inter(dyo, dxo);
                //                auto res_src  = src.inter(dy, dx);
                //                bool comp     = res_src == res_crop;
                //                if (!comp)
                //                {
                //                    std::cout << "The interpolated results were not the same: " << res_src << " " <<
                //                    res_crop
                //                              << std::endl;
                //                }
                dst(y, x) = res_crop;
            }
        }
    }
}

template <typename T>
void warpPerspectiveFromCrops(ivec2 src_img_size, std::vector<std::vector<ImageView<T>>>& crops, int align_val,
                              ImageView<T> dst, vec2 offset, IntrinsicsPinholef dst_2_src)
{
    for (auto y : dst.rowRange())
    {
        for (auto x : dst.colRange())
        {
            vec2 p(x, y);
            vec2 ip      = dst_2_src.normalizedToImage(p);
            float dx     = ip(0);
            float dy     = ip(1);
            bool inImage = dx >= 0 && dx < src_img_size.x() && dy >= 0 && dy < src_img_size.y();
            if (inImage)
            {
                float dxo = dx - offset.x();
                float dyo = dy - offset.y();
                // this will be wrong at the border between two crops because it cannot interpolate between two
                // different crops but that has to be enough for now
                int cx        = int(dxo) / align_val;
                int cy        = int(dyo) / align_val;
                auto& crop    = crops[cx][cy];
                auto res_crop = crop.inter(dyo, dxo);
                mat3 m;
                quat q;
                make_mat3(q);
                make_quat(m);
                //                auto res_src  = src.inter(dy, dx);
                //                bool comp     = res_src == res_crop;
                //                if (!comp)
                //                {
                //                    std::cout << "The interpolated results were not the same: " << res_src << " " <<
                //                    res_crop
                //                              << std::endl;
                //                }
                dst(y, x) = res_crop;
            }
        }
    }
}

template <typename T>
void warpPerspective(ImageView<T> src, ImageView<T> dst, IntrinsicsPinholef dst_2_src)
{
    for (auto y : dst.rowRange())
    {
        for (auto x : dst.colRange())
        {
            vec2 p(x, y);
            vec2 ip  = dst_2_src.normalizedToImage(p);
            float dx = ip(0);
            float dy = ip(1);
            if (src.template inImage(dy, dx))
            {
                dst(y, x) = src.inter(dy, dx);
            }
        }
    }
}


template <typename T>
void warpPerspectiveNearest(ImageView<T> src, ImageView<T> dst, IntrinsicsPinholef dst_2_src)
{
    for (auto y : dst.rowRange())
    {
        for (auto x : dst.colRange())
        {
            vec2 p(x, y);
            vec2 ip = dst_2_src.normalizedToImage(p);
            int dx  = round(ip(0));
            int dy  = round(ip(1));
            if (src.template inImage(dy, dx))
            {
                dst(y, x) = src(dy, dx);
            }
        }
    }
}

std::vector<NeuralTrainData> SceneDataTrainSampler::Get(int __index)
{
    static thread_local bool init = false;
    static std::atomic_int count  = 2346;
    if (!init)
    {
        int x = count.fetch_add(142);
        Saiga::Random::setSeed(98769264 * x);
    }

    long actual_index = indices[__index];
    if (actual_index >= scene->frames.size())
    {
        std::cerr << "It looks like you tried to access a frame that does not exist. Are you using the correct "
                     "train/test split files? If you are using one that has more images than the current dataset, an "
                     "index will be out of bounds, resulting in an empty frame and the inability to load an image."
                  << std::endl;
    }
    const auto fd = scene->Frame(actual_index);
    int camera_id = fd.camera_index;


    SAIGA_ASSERT(std::filesystem::exists(scene->dataset_params.image_dir + "/" + fd.target_file));
    Saiga::TemplatedImage<ucvec3> img_gt_large(scene->dataset_params.image_dir + "/" + fd.target_file);
    //    auto gt_iv = img_gt_large.getImageView();
    //    std::cout << "gt(0, 0)    = " << vec3(gt_iv(0, 0)) << std::endl;
    //    std::cout << "gt(0, w-1)  = " << vec3(gt_iv(0, gt_iv.width - 1)) << std::endl;
    //    std::cout << "gt(h-1, 0)  = " << vec3(gt_iv(gt_iv.height - 1, 0)) << std::endl;
    //    std::cout << "gt(h-1,w-1) = " << vec3(gt_iv(gt_iv.height - 1, gt_iv.width - 1)) << std::endl;
    //    DiskImage di(scene->dataset_params.image_dir + "/" + fd.target_file);

    Saiga::TemplatedImage<unsigned char> img_mask_large;
    if (use_image_mask)
    {
        auto f = scene->dataset_params.mask_dir + "/" + fd.mask_file;
        SAIGA_ASSERT(std::filesystem::exists(f));
        bool ret = img_mask_large.load(f);
        if (!ret)
        {
            SAIGA_EXIT_ERROR("could not load mask image " + f);
        }
    }

    Saiga::TemplatedImage<vec4> img_depth_large_load;
    Saiga::TemplatedImage<float> img_depth_large;
    if (use_depth_image)
    {
        auto f = scene->dataset_params.depth_dir + "/" + fd.depth_file;
        SAIGA_ASSERT(std::filesystem::exists(f));
        bool ret = img_depth_large_load.load(f);
        if (!ret)
        {
            SAIGA_EXIT_ERROR("could not load depth image " + f);
        }

        auto dep_iv_load = img_depth_large_load.getImageView();

        img_depth_large.create(img_depth_large_load.height, img_depth_large_load.width);
        auto dep_iv = img_depth_large.getImageView();

#pragma omp parallel for
        for (int x = 0; x < dep_iv.width; ++x)
        {
            for (int y = 0; y < dep_iv.height; ++y)
            {
                dep_iv(y, x) = dep_iv_load(y, x)[0] / 100;  // cm -> m
            }
        }
        //        std::cout << "depth(0, 0)    = " << dep_iv(0, 0) << std::endl;
        //        std::cout << "depth(0, w-1)  = " << dep_iv(0, dep_iv.width - 1) << std::endl;
        //        std::cout << "depth(h-1, 0)  = " << dep_iv(dep_iv.height - 1, 0) << std::endl;
        //        std::cout << "depth(h-1,w-1) = " << dep_iv(dep_iv.height - 1, dep_iv.width - 1) << std::endl;
    }

    std::vector<NeuralTrainData> result;
    result.reserve(inner_batch_size);

    auto crops = RandomImageCrop(inner_batch_size, inner_sample_size, image_size_input[camera_id],
                                 image_size_crop[camera_id], prefere_border, random_translation, min_max_zoom);
    SAIGA_ASSERT(crops.size() == inner_batch_size);

    for (int i = 0; i < inner_batch_size; ++i)
    {
        NeuralTrainData pd = std::make_shared<TorchFrameData>();

        pd->img.crop_transform = IntrinsicsPinholef();

        pd->img.h = image_size_crop[camera_id](1);
        pd->img.w = image_size_crop[camera_id](0);

        float zoom = 1;
        if (down_scale)
        {
            pd->img.crop_transform = crops[i];
            zoom                   = pd->img.crop_transform.fx;

            Saiga::TemplatedImage<ucvec3> gt_crop(image_size_crop[camera_id].y(), image_size_crop[camera_id].x());
            Saiga::TemplatedImage<vec2> uv_crop(image_size_crop[camera_id].y(), image_size_crop[camera_id].x());

            gt_crop.makeZero();
            uv_crop.makeZero();

            auto dst_2_src = pd->img.crop_transform.inverse();


            bool warp_in_crop = false;
            if (warp_in_crop)
            {
                //                static double time    = 0;
                //                static double counter = 0;
                //                Timer t;
                //                t.start();

                // this was an attempt to copy an entire subimage first, so we have less cache misses, when reading
                // each pixel. This was not faster.


                auto p_min     = dst_2_src.normalizedToImage(Vec2(0, 0));
                ivec2 img_size = image_size_input[camera_id];
                ivec2 c_min(clamp(iFloor(p_min.x()), 0, img_size.x()), clamp(iFloor(p_min.y()), 0, img_size.y()));
                auto p_max = dst_2_src.normalizedToImage(image_size_crop[camera_id]);
                ivec2 c_max(std::min(iFloor(p_max.x()) + 1, img_size.x()),
                            std::min(iFloor(p_max.y()) + 1, img_size.y()));
                ivec2 crop_size = c_max - c_min;
                Saiga::TemplatedImage<ucvec3> img_gt_crop(crop_size.y(), crop_size.x());

                bool crop_from_cutout     = false;
                bool crop_from_disk_image = false;
                if (crop_from_cutout)
                {
                    auto sub_img =
                        img_gt_large.getImageView().subImageView(c_min.y(), c_min.x(), crop_size.y(), crop_size.x());
                    sub_img.copyTo(img_gt_crop);

                    warpPerspectiveFromCrop(img_size, img_gt_crop.getImageView(), gt_crop.getImageView(), c_min,
                                            dst_2_src);
                }
                else if (crop_from_disk_image)
                {
                    //                    img_gt_crop = di.subImage(c_min.y(), c_min.x(), crop_size.y(),
                    //                    crop_size.x());
                    //                    warpPerspectiveFromCrop(img_gt_large.getImageView(),
                    //                    img_gt_crop.getImageView(), gt_crop.getImageView(),
                    //                                            c_min, dst_2_src);
                }
                else
                {
                    // crop from individual images
                    int align_val         = 512;
                    ivec2 c_min_aligned   = ivec2(iAlignDown(c_min.x(), align_val), iAlignDown(c_min.y(), align_val));
                    ivec2 c_max_aligned   = ivec2(iAlignDown(c_max.x(), align_val), iAlignDown(c_max.y(), align_val));
                    ivec2 crop_size_total = (c_max_aligned + ivec2(align_val, align_val)) - c_min_aligned;
                    ivec2 num_crops       = crop_size_total / align_val;
                    //                    quat q;
                    //                    q.inverse();
                    Saiga::TemplatedImage<ucvec3> img_gt_crop_total(crop_size_total.y(), crop_size_total.x());
                    std::vector<std::vector<Saiga::TemplatedImage<ucvec3>>> gt_crops(
                        num_crops.x(), std::vector<Saiga::TemplatedImage<ucvec3>>(num_crops.y()));
                    std::vector<std::vector<Saiga::ImageView<ucvec3>>> gt_crops_views(
                        num_crops.x(), std::vector<Saiga::ImageView<ucvec3>>(num_crops.y()));
                    for (int cx = 0; cx < num_crops.x(); ++cx)
                    {
                        std::string x_string = to_string(cx * align_val) + "x";
                        for (int cy = 0; cy < num_crops.y(); ++cy)
                        {
                            std::string prefix     = x_string + to_string(cy * align_val) + "_";
                            gt_crops[cx][cy]       = Saiga::TemplatedImage<ucvec3>(scene->dataset_params.image_dir +
                                                                             "/crops/" + prefix + fd.target_file);
                            gt_crops_views[cx][cy] = gt_crops[cx][cy].getImageView();
                            //                            Saiga::TemplatedImage<ucvec3>
                            //                            img_crop(scene->dataset_params.image_dir + "/crops/" +
                            //                                                                   prefix +
                            //                                                                   fd.target_file);
                            //                            img_gt_crop_total.getImageView().setSubImage(cy * align_val,
                            //                            cx * align_val, img_crop);
                        }
                    }

                    warpPerspectiveFromCrops(img_size, gt_crops_views, align_val, gt_crop.getImageView(), c_min_aligned,
                                             dst_2_src);
                    //                    warpPerspectiveFromCrop(img_size, img_gt_crop_total.getImageView(),
                    //                    gt_crop.getImageView(),
                    //                                            c_min_aligned, dst_2_src);
                }



                //                t.stop();
                //                double ms = t.getTimeMS();
                //                counter++;
                //                time = ((time * counter - 1) + ms) / counter;
                //                std::cout << "warp small: " << time << std::endl;
            }
            else
            {
                //                static double time    = 0;
                //                static double counter = 0;
                //                Timer t;
                //                t.start();

                warpPerspective(img_gt_large.getImageView(), gt_crop.getImageView(), dst_2_src);

                //                t.stop();
                //                double ms = t.getTimeMS();
                //                counter++;
                //                time = ((time * counter - 1) + ms) / counter;
                //                std::cout << "warp large: " << time << std::endl;
            }
            warpPerspective(uv_target[camera_id].getImageView(), uv_crop.getImageView(), dst_2_src);

            pd->target = ImageViewToTensor(gt_crop.getImageView());
            pd->uv     = ImageViewToTensor(uv_crop.getImageView());

            TemplatedImage<unsigned char> mask(pd->img.h, pd->img.w);
            for (int i : mask.rowRange())
            {
                for (int j : mask.colRange())
                {
                    if (uv_crop(i, j).isZero() && gt_crop(i, j).isZero())
                    {
                        mask(i, j) = 0;
                    }
                    else
                    {
                        mask(i, j) = 255;
                    }
                }
            }
            pd->target_mask = ImageViewToTensor(mask.getImageView());

            if (use_image_mask)
            {
                Saiga::TemplatedImage<unsigned char> mask_crop(image_size_crop[camera_id].y(),
                                                               image_size_crop[camera_id].x());
                warpPerspective(img_mask_large.getImageView(), mask_crop.getImageView(), dst_2_src);
                pd->target_mask = pd->target_mask * ImageViewToTensor(mask_crop.getImageView());
            }

            if (use_depth_image)
            {
                Saiga::TemplatedImage<float> depth_crop(image_size_crop[camera_id].y(), image_size_crop[camera_id].x());
                warpPerspective(img_depth_large.getImageView(), depth_crop.getImageView(), dst_2_src);
                pd->target_depth = ImageViewToTensor(depth_crop.getImageView());
            }

            SAIGA_ASSERT(uv_crop.getImageView().isFinite());
        }
        else
        {
            pd->target = ImageViewToTensor(img_gt_large.getImageView());
            pd->uv     = ImageViewToTensor(uv_target[camera_id].getImageView());

            TemplatedImage<unsigned char> mask(pd->img.h, pd->img.w);
            mask.getImageView().set(255);
            pd->target_mask = ImageViewToTensor(mask.getImageView());

            if (use_image_mask)
            {
                pd->target_mask = pd->target_mask * ImageViewToTensor(img_mask_large.getImageView());
            }
            if (use_depth_image)
            {
                pd->target_depth = ImageViewToTensor(img_depth_large.getImageView());
            }
        }


        float min_mask_value = 0.1;
        pd->target_mask      = pd->target_mask.clamp_min(min_mask_value);

        long camera_index         = actual_index;
        pd->img.camera_model_type = scene->dataset_params.camera_model;
        pd->img.image_index       = actual_index;
        pd->img.camera_index      = fd.camera_index;
        pd->camera_index =
            torch::from_blob(&camera_index, {1}, torch::TensorOptions().dtype(torch::kLong)).cuda().clone();
        pd->scale = torch::from_blob(&zoom, {1, 1, 1}, torch::TensorOptions().dtype(torch::kFloat32)).cuda().clone();
        pd->to(torch::kCUDA);
        result.push_back(std::move(pd));
    }


    // sample map debug image
    // Test if the random intrinsics provide a good cover of the large input image
#if 0
    std::cout << "create sample map debug image" << std::endl;

    TemplatedImage<ucvec3> input(img_gt_large);
    input.makeZero();

    ucvec3 color(255, 0, 0);
    int i = 0;
    for (auto td : result)
    {
        std::cout << "crop transform: " << td->img.crop_transform << std::endl;
        std::vector<vec2> corners = {vec2(0, 0), vec2(image_size_crop(0) - 1, 0),
                                     vec2(image_size_crop(0) - 1, image_size_crop(1) - 1),
                                     vec2(0, image_size_crop(1) - 1)};
        std::cout << "Image size      " << image_size_input.transpose() << std::endl;
        std::cout << "Image size crop " << image_size_crop.transpose() << std::endl;
        for (auto& c : corners)
        {
            auto o = c;
            c      = td->img.crop_transform.inverse().normalizedToImage(c);
            c      = c.array().round();
            ImageDraw::drawCircle(input.getImageView(), c, 10, color);
            std::cout << "Corner " << c.transpose() << std::endl;
        }

        vec2 center = image_size_crop.cast<float>() * 0.5f;
        vec2 c      = td->img.crop_transform.inverse().normalizedToImage(center);
        c           = c.array().round();
        ImageDraw::drawCircle(input.getImageView(), c, 5, color);
        std::cout << "Center " << c.transpose() << std::endl;

        ImageDraw::drawLineBresenham(input.getImageView(), corners[0], corners[1], color);
        ImageDraw::drawLineBresenham(input.getImageView(), corners[1], corners[2], color);
        ImageDraw::drawLineBresenham(input.getImageView(), corners[2], corners[3], color);
        ImageDraw::drawLineBresenham(input.getImageView(), corners[3], corners[0], color);

        TensorToImage<ucvec3>(td->target).save("debug/crop_" + std::to_string(i) + "_target.jpg");
        TensorToImage<unsigned char>(td->target_mask).save("debug/crop_" + std::to_string(i) + "_mask.png");
        // TensorToImage<unsigned char>(td->classes).save("debug/crop_" + std::to_string(i) + "_classes.png");

        i++;
    }

    input.save("debug/sample_map.png");
    img_gt_large.save("debug/gt.jpg");
    exit(0);
#endif
    return result;
}

torch::MultiDatasetSampler::MultiDatasetSampler(std::vector<uint64_t> _sizes, int batch_size, bool shuffle)
    : sizes(_sizes), batch_size(batch_size)
{
    std::vector<std::vector<size_t>> indices;
    for (int i = 0; i < sizes.size(); ++i)
    {
        auto& s = sizes[i];
        std::vector<size_t> ind(s);
        std::iota(ind.begin(), ind.end(), 0);

        if (shuffle)
        {
            std::shuffle(ind.begin(), ind.end(), Random::generator());
        }

        // s = Saiga::iAlignDown(s, batch_size);
        // ind.resize(s);
        // SAIGA_ASSERT(ind.size() % batch_size == 0);
        // total_batches += ind.size() / batch_size;

        for (int j = 0; j < s; j += batch_size)
        {
            auto combined_offset = j + combined_indices.size();
            batch_offset_size.push_back({combined_offset, std::min<int>(batch_size, s - j)});
        }

        for (auto j : ind)
        {
            combined_indices.emplace_back(i, j);
        }
    }

    if (shuffle)
    {
        std::shuffle(batch_offset_size.begin(), batch_offset_size.end(), Random::generator());
    }
}

torch::optional<std::vector<size_t>> torch::MultiDatasetSampler::next(size_t batch_size)
{
    SAIGA_ASSERT(this->batch_size == batch_size);

    if (current_index >= batch_offset_size.size()) return {};

    auto [bo, bs] = batch_offset_size[current_index];
    current_index++;

    std::vector<size_t> result;

    for (int i = 0; i < bs; ++i)
    {
        auto [scene, image] = combined_indices[i + bo];

        size_t comb = (size_t(scene) << 32) | size_t(image);
        result.push_back(comb);
    }


    return result;
}



TorchSingleSceneDataset::TorchSingleSceneDataset(std::vector<SceneDataTrainSampler> sampler) : sampler(sampler) {}

std::vector<NeuralTrainData> TorchSingleSceneDataset::get2(size_t index)
{
    int scene = index >> 32UL;
    int image = index & ((1UL << 32UL) - 1UL);

    auto data = sampler[scene].Get(image);
    for (auto& l : data) l->scene_id = scene;
    return data;
}
std::vector<NeuralTrainData> TorchSingleSceneDataset::get_batch(torch::ArrayRef<size_t> indices)
{
    std::vector<NeuralTrainData> batch;
    batch.reserve(indices.size());
    for (const auto i : indices)
    {
        auto e = get2(i);
        for (auto& l : e)
        {
            batch.push_back(std::move(l));
        }
    }
    return batch;
}
