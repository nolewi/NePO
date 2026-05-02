/**
 * Copyright (c) 2021 Darius Rückert
 * Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/core/time/time.h"
#include "saiga/core/util/MemoryUsage.h"
#include "saiga/core/util/ProgressBar.h"
#include "saiga/core/util/commandLineArguments.h"
#include "saiga/core/util/file.h"
#include "saiga/cuda/CudaInfo.h"
#include "saiga/vision/torch/ImageTensor.h"
#include "saiga/vision/torch/LRScheduler.h"

#include "data/Dataset.h"
#include "models/Pipeline.h"

#include <csignal>
#include <torch/script.h>

#include "git_sha1.h"
#ifdef TBLOGGER
#    include "tensorboard_logger.h"
#endif

std::string full_experiment_dir;

std::shared_ptr<CombinedParams> params;



torch::Device device = torch::kCUDA;

inline std::string EncodeImageToString(const Image& img, std::string type = "png")
{
    auto data = img.saveToMemory(type);

    std::string result;
    result.resize(data.size());

    memcpy(result.data(), data.data(), data.size());
    return result;
}

#ifdef TBLOGGER
template <typename T>
inline void LogImage(TensorBoardLogger* tblogger, const TemplatedImage<T>& img, std::string name, int step)
{
    auto img_str = EncodeImageToString(img, "png");
    tblogger->add_image(name, step, img_str, img.h, img.w, channels(img.type));
}
#endif

static torch::Tensor CropMask(int h, int w, int border)
{
    // Create a center crop mask so that the border is valued less during training.
    TemplatedImage<unsigned char> target_mask(h, w);
    target_mask.makeZero();

    int b     = border;
    auto crop = target_mask.getImageView().subImageView(b, b, h - b * 2, w - b * 2);
    crop.set(255);

    return ImageViewToTensor<unsigned char>(target_mask, true).unsqueeze(0);
}


class TrainScene
{
   public:
    TrainScene(std::vector<std::string> scene_dirs)
    {
        for (int i = 0; i < scene_dirs.size(); ++i)
        {
            auto scene         = std::make_shared<SceneData>(params->train_params.scene_base_dir + scene_dirs[i]);
            scene->point_cloud = UnifiedMesh();
            if (params->train_params.override_image_dir != "" && params->train_params.override_image_dir != " ")
            {
                scene->dataset_params.image_dir = params->train_params.override_image_dir;
            }

            // 1.  Separate indices
            auto all_indices                   = scene->Indices();
            auto [train_indices, test_indices] = params->train_params.Split(all_indices);

            if (std::filesystem::exists(params->train_params.split_index_file_train))
            {
                train_indices = params->train_params.ReadIndexFile(params->train_params.split_index_file_train);
            }


            if (std::filesystem::exists(params->train_params.split_index_file_test))
            {
                test_indices = params->train_params.ReadIndexFile(params->train_params.split_index_file_test);
            }

            if (test_indices.size() > 0)
            {
                params->train_params.frame_id_for_rendering_duplicates = test_indices[0];
            }
            else
            {
                params->train_params.frame_id_for_rendering_duplicates = train_indices[0];
            }

            if (params->train_params.duplicate_train_factor > 1)
            {
                // this multiplies the epoch size
                // increases performance for small epoch sizes
                auto cp = train_indices;
                for (int i = 1; i < params->train_params.duplicate_train_factor; ++i)
                {
                    train_indices.insert(train_indices.end(), cp.begin(), cp.end());
                }
            }


            {
                std::ofstream strm(full_experiment_dir + "/train_indices_" + scene->scene_name + ".txt");
                for (auto i : train_indices)
                {
                    strm << i << "\n";
                }
                std::ofstream strm2(full_experiment_dir + "/test_indices_" + scene->scene_name + ".txt");
                for (auto i : test_indices)
                {
                    strm2 << i << "\n";
                }
            }

            std::cout << "Train(" << train_indices.size() << "): " << array_to_string(train_indices, ' ') << std::endl;
            std::cout << "Test(" << test_indices.size() << "): " << array_to_string(test_indices, ' ') << std::endl;

            PerSceneData scene_data;

            scene_data.not_training_indices = all_indices;
            for (auto i : train_indices)
            {
                auto it = std::find(scene_data.not_training_indices.begin(), scene_data.not_training_indices.end(), i);
                if (it != scene_data.not_training_indices.end())
                {
                    scene_data.not_training_indices.erase(it);
                }
            }
            train_cropped_samplers.push_back(CroppedSampler(scene, train_indices));
            test_cropped_samplers.push_back(CroppedSampler(scene, test_indices));
            test_samplers.push_back(FullSampler(scene, test_indices));



            if (params->train_params.train_mask_border > 0)
            {
                int i = 0;
                for (auto dims : test_samplers.back().image_size_crop)
                {
                    int w              = dims.x();
                    int h              = dims.y();
                    torch::Tensor mask = CropMask(h, w, params->train_params.train_mask_border).to(device);
                    TensorToImage<unsigned char>(mask).save(full_experiment_dir + "/eval_mask_" + scene->scene_name +
                                                            "_" + std::to_string(i) + ".png");
                    scene_data.eval_crop_mask.push_back(mask);
                    ++i;
                }
            }

            scene->AddIntrinsicsNoise(params->train_params.noise_intr_k, params->train_params.noise_intr_d);

            auto ns = std::make_shared<NeuralScene>(scene, params);
            if (params->train_params.noise_pose_r > 0 || params->train_params.noise_pose_t > 0)
            {
                scene->AddPoseNoise(radians(params->train_params.noise_pose_r),
                                    params->train_params.noise_pose_t / 1000.);

                torch::NoGradGuard ngg;
                auto poses2 = PoseModule(scene);
                poses2->to(device);
                ns->poses->to(device);

                PrintTensorInfo(ns->poses->poses_se3);
                PrintTensorInfo(poses2->poses_se3);
                ns->poses->poses_se3.set_(poses2->poses_se3);
            }

            if (params->train_params.noise_point > 0)
            {
                torch::NoGradGuard ngg;
                auto noise =
                    torch::normal(0, params->train_params.noise_point, ns->point_cloud_cuda->t_position.sizes())
                        .to(device);
                noise.slice(1, 3, 4).zero_();

                ns->point_cloud_cuda->t_position += noise;
            }

            scene_data.scene = ns;
            data.push_back(scene_data);
        }
    }

    SceneDataTrainSampler CroppedSampler(std::shared_ptr<SceneData> scene, std::vector<int> indices)
    {
        ivec2 crop(params->train_params.train_crop_size, params->train_params.train_crop_size);

        SceneDataTrainSampler sampler(scene, indices, params->train_params.train_use_crop, crop,
                                      params->train_params.inner_batch_size, params->train_params.use_image_masks,
                                      params->train_params.compare_gt_depth_images);
        sampler.min_max_zoom(0)   = params->train_params.min_zoom * scene->dataset_params.render_scale;
        sampler.min_max_zoom(1)   = params->train_params.max_zoom * scene->dataset_params.render_scale;
        sampler.prefere_border    = params->train_params.crop_prefere_border;
        sampler.inner_sample_size = params->train_params.inner_sample_size;
        return sampler;
    }

    SceneDataTrainSampler FullSampler(std::shared_ptr<SceneData> scene, std::vector<int> indices)
    {
        int w = scene->scene_cameras.front().w * scene->dataset_params.render_scale;
        int h = scene->scene_cameras.front().h * scene->dataset_params.render_scale;

        int max_eval_size = iAlignUp(params->train_params.max_eval_size, 32);

        std::cout << "full sampler " << w << "x" << h << " render scale " << scene->dataset_params.render_scale
                  << std::endl;

        // TODO: what is this first check?? If the MINIMUM dimension is greater than 20k we scale it down to 20k??? 20k
        //  is MUCH too large??
        int min_scene_size = std::min(w, h);
        if (min_scene_size > max_eval_size && params->train_params.train_use_crop)
        {
            w = std::min(w, max_eval_size);
            h = std::min(h, max_eval_size);

            SceneDataTrainSampler sdf(scene, indices, true, ivec2(w, h), 1, params->train_params.use_image_masks,
                                      params->train_params.compare_gt_depth_images);
            sdf.random_zoom        = true;
            sdf.min_max_zoom(0)    = max_eval_size / double(min_scene_size);
            sdf.min_max_zoom(1)    = max_eval_size / double(min_scene_size);
            sdf.random_translation = false;
            return sdf;
        }
        else if (scene->dataset_params.render_scale != 1)
        {
            SceneDataTrainSampler sdf(scene, indices, true, ivec2(w, h), 1, params->train_params.use_image_masks,
                                      params->train_params.compare_gt_depth_images, true,
                                      scene->dataset_params.render_scale);
            sdf.random_zoom        = true;
            sdf.min_max_zoom(0)    = scene->dataset_params.render_scale;
            sdf.min_max_zoom(1)    = scene->dataset_params.render_scale;
            sdf.random_translation = false;
            return sdf;
        }
        else
        {
            SceneDataTrainSampler sdf(scene, indices, false, ivec2(-1, -1), 1, params->train_params.use_image_masks,
                                      params->train_params.compare_gt_depth_images);
            sdf.random_translation = false;
            return sdf;
        }
    }

    auto DataLoader(std::vector<SceneDataTrainSampler>& train_cropped_samplers, bool train)
    {
        std::vector<uint64_t> sizes;
        for (auto& t : train_cropped_samplers)
        {
            sizes.push_back(t.Size());
        }

        int batch_size  = train ? params->train_params.batch_size : 1;
        int num_workers = train ? params->train_params.num_workers_train : params->train_params.num_workers_eval;
        bool shuffle    = train ? params->train_params.shuffle_train_indices : false;
        auto options    = torch::data::DataLoaderOptions().batch_size(batch_size).drop_last(false).workers(num_workers);

        auto sampler = torch::MultiDatasetSampler(sizes, options.batch_size(), shuffle);
        int n        = sampler.NumImages();
        return std::pair(
            torch::data::make_data_loader(TorchSingleSceneDataset(train_cropped_samplers), std::move(sampler), options),
            n);
    }

    void Load(torch::DeviceType device, int scene)
    {
        if (scene == current_scene) return;
        Unload();
        current_scene = scene;
        data[current_scene].scene->to(device);
    }

    void Unload()
    {
        if (params->train_params.keep_all_scenes_in_memory) return;
        if (current_scene != -1)
        {
            data[current_scene].scene->to(torch::kCPU);
            data[current_scene].scene->octree->to(torch::kCPU);
        }
        current_scene = -1;
    }

    void SetScene(int id) { current_scene = id; }

    void Train(int epoch, bool v)
    {
        SAIGA_ASSERT(current_scene != -1);
        data[current_scene].scene->Train(epoch, v);
    }

    void StartEpoch()
    {
        for (auto& sd : data)
        {
            sd.epoch_loss = {};
        }
    }

    int current_scene = -1;

    struct PerSceneData
    {
        std::shared_ptr<NeuralScene> scene;

        // for each camera one
        std::vector<torch::Tensor> eval_crop_mask;

        // all image indices that are not used during training.
        // -> we interpolate the metadata for them
        std::vector<int> not_training_indices;

        LossResult epoch_loss;
    };

    std::vector<PerSceneData> data;
    std::vector<SceneDataTrainSampler> train_cropped_samplers, test_samplers, test_cropped_samplers;
};

ImGui::IMConsole console_error;

class NeuralTrainer;

NeuralTrainer* instance;

class NeuralTrainer
{
   public:
    torch::DeviceType device = torch::kCUDA;
    std::shared_ptr<NeuralPipeline> pipeline;

    torch::Tensor train_crop_mask;
    std::shared_ptr<TrainScene> train_scenes;
    std::string ep_dir;
    LRSchedulerPlateau lr_scheduler;

#ifdef TBLOGGER
    std::shared_ptr<TensorBoardLogger> tblogger;
#endif

    void signal_handler(int signal)
    {
        ep_dir.pop_back();
        ep_dir += "_interrupted/";
        std::filesystem::create_directory(ep_dir);

        bool reduced_cp = params->train_params.reduced_check_point;
        // Save checkpoint
        console << "Interrupted by signal: " << signal << std::endl;
        console << "Saving checkpoint..." << std::endl;

        if (!reduced_cp)
        {
            pipeline->SaveCheckpoint(ep_dir);
        }

        for (auto& s : train_scenes->data)
        {
            s.scene->SaveCheckpoint(ep_dir, reduced_cp);
        }
        exit(0);
    }

    ~NeuralTrainer() {}

    NeuralTrainer()
    {
        instance = this;
        lr_scheduler =
            LRSchedulerPlateau(params->train_params.lr_decay_factor, params->train_params.lr_decay_patience, true);
        torch::set_num_threads(1);

        std::string experiment_name = Saiga::CurrentTimeString("%F_%H-%M-%S") + "_" + params->train_params.name;
        full_experiment_dir         = params->train_params.experiment_dir + "/" + experiment_name + "/";
        std::filesystem::create_directories(full_experiment_dir);
        params->train_params.full_experiment_dir = full_experiment_dir;

        console.setOutputFile(full_experiment_dir + "log.txt");
        SAIGA_ASSERT(console.rdbuf());
        std::cout.rdbuf(console.rdbuf());

        console_error.setOutputFile(full_experiment_dir + "error.txt");
        SAIGA_ASSERT(console_error.rdbuf());
        std::cerr.rdbuf(console_error.rdbuf());

#ifdef TBLOGGER
        tblogger = std::make_shared<TensorBoardLogger>((full_experiment_dir + "/tfevents.pb").c_str());
#endif
        train_scenes = std::make_shared<TrainScene>(params->train_params.scene_names);

        // Save all paramters into experiment output dir
        params->Save(full_experiment_dir + "/params.ini");

        {
            std::ofstream strm(full_experiment_dir + "/git.txt");
            strm << GIT_SHA1 << std::endl;
        }
        pipeline = std::make_shared<NeuralPipeline>(params);

        for (int epoch_id = 0; epoch_id <= params->train_params.num_epochs; ++epoch_id)
        {
            std::cout << std::endl;
            std::cout << "=== Epoch " << epoch_id << " ===" << std::endl;
            std::string ep_str = Saiga::leadingZeroString(epoch_id, 4);

            bool last_ep         = epoch_id == params->train_params.num_epochs;
            bool save_checkpoint = epoch_id % params->train_params.save_checkpoints_its == 0 || last_ep;
            save_checkpoint      = save_checkpoint && epoch_id != 0;

            ep_dir = full_experiment_dir + "ep" + ep_str + "/";
            if (save_checkpoint)
            {
                std::filesystem::create_directory(ep_dir);
            }

            {
                if (params->train_params.do_train && epoch_id > 0)
                {
                    PointRendererCache::epoch = epoch_id;
                    auto epoch_loss = TrainEpoch(epoch_id, train_scenes->train_cropped_samplers, false, "Train");
                    for (auto& sd : train_scenes->data)
                    {
#ifdef TBLOGGER
                        tblogger->add_scalar("LossTrain/" + sd.scene->scene->scene_name, epoch_id,
                                             sd.epoch_loss.Average().loss_float);
#endif
                        sd.epoch_loss.Average().AppendToFile(
                            full_experiment_dir + "loss_train_" + sd.scene->scene->scene_name + ".txt", epoch_id);
                    }

                    if (params->train_params.optimize_eval_camera &&
                        epoch_id > params->train_params.lock_structure_params_epochs)
                    {
                        TrainEpoch(epoch_id, train_scenes->test_cropped_samplers, true, "EvalRefine");
                        for (auto& sd : train_scenes->data)
                        {
#ifdef TBLOGGER

                            tblogger->add_scalar("LossEvalRefine/" + sd.scene->scene->scene_name, epoch_id,
                                                 sd.epoch_loss.Average().loss_float);
#endif
                            sd.epoch_loss.Average().AppendToFile(
                                full_experiment_dir + "loss_eval_refine_" + sd.scene->scene->scene_name + ".txt",
                                epoch_id);
                        }
                    }

                    auto reduce_factor           = lr_scheduler.step(epoch_loss);
                    static double current_factor = 1;
#ifdef TBLOGGER
                    tblogger->add_scalar("LR/factor", epoch_id, current_factor);
#endif
                    current_factor *= reduce_factor;

                    if (reduce_factor < 1)
                    {
                        std::cout << "Reducing LR by " << reduce_factor << ". Current Factor: " << current_factor
                                  << std::endl;
                    }

                    // pipeline->UpdateLearningRate(epoch_id, params->train_params.num_epochs);
                    pipeline->UpdateLearningRate(reduce_factor);
                    for (auto& s : train_scenes->data)
                    {
                        // s.scene->UpdateLearningRate(epoch_id, params->train_params.num_epochs);
                        s.scene->UpdateLearningRate(epoch_id, reduce_factor, current_factor);
                    }
                }

                if (params->train_params.debug)
                {
                    std::cout << GetMemoryInfo() << std::endl;
                }
                pipeline->Log(full_experiment_dir);
                for (auto& s : train_scenes->data)
                {
                    s.scene->Log(full_experiment_dir);
                }
                bool want_eval =
                    params->train_params.do_eval && (!params->train_params.eval_only_on_checkpoint || save_checkpoint);

                if (want_eval)
                {
                    EvalEpoch(epoch_id, save_checkpoint);

                    for (auto& sd : train_scenes->data)
                    {
                        auto avg = sd.epoch_loss.Average();
#ifdef TBLOGGER
                        tblogger->add_scalar("LossEval/" + sd.scene->scene->scene_name + "/vgg", epoch_id,
                                             avg.loss_vgg);
                        tblogger->add_scalar("LossEval/" + sd.scene->scene->scene_name + "/lpips", epoch_id,
                                             avg.loss_lpips);
                        tblogger->add_scalar("LossEval/" + sd.scene->scene->scene_name + "/psnr", epoch_id,
                                             avg.loss_psnr);
                        tblogger->add_scalar("LossEval/" + sd.scene->scene->scene_name + "/depth_l1", epoch_id,
                                             avg.loss_l1_d);
                        tblogger->add_scalar("LossEval/" + sd.scene->scene->scene_name + "/depth_mse", epoch_id,
                                             avg.loss_mse_d);
                        tblogger->add_scalar("LossEval/" + sd.scene->scene->scene_name + "/depth_log", epoch_id,
                                             avg.loss_log_d);
#endif
                        avg.AppendToFile(full_experiment_dir + "loss_eval_" + sd.scene->scene->scene_name + ".txt",
                                         epoch_id);
                    }
                }
            }

            if (save_checkpoint)
            {
                bool reduced_cp = params->train_params.reduced_check_point &&
                                  (!last_ep || params->train_params.reduce_last_checkpoint);
                // Save checkpoint
                console << "Saving checkpoint..." << std::endl;

                if (!reduced_cp)
                {
                    pipeline->SaveCheckpoint(ep_dir);
                }

                // for (auto scene : scenes)
                for (auto& s : train_scenes->data)
                {
                    s.scene->SaveCheckpoint(ep_dir, reduced_cp);
                }
            }
        }
    }



    double TrainEpoch(int epoch_id, std::vector<SceneDataTrainSampler>& data, bool structure_only, std::string name)
    {
        params->train_params.structure_only = structure_only;
        train_scenes->StartEpoch();
        // Train
        float epoch_loss           = 0;
        int num_images             = 0;
        auto [loader, loader_size] = train_scenes->DataLoader(data, true);

        pipeline->Train(epoch_id);

        {
            Saiga::ProgressBar bar(std::cout, name + " " + std::to_string(epoch_id) + " |",
                                   loader_size * params->train_params.inner_batch_size, 30, false, 5000);
            for (std::vector<NeuralTrainData>& batch : *loader)
            {
                SAIGA_ASSERT(batch.size() <= params->train_params.batch_size * params->train_params.inner_batch_size);

                int scene_id_of_batch = batch.front()->scene_id;
                auto& scene_data      = train_scenes->data[scene_id_of_batch];

                train_scenes->Load(device, scene_id_of_batch);
                train_scenes->Train(epoch_id, true);
                if (!train_crop_mask.defined() && params->train_params.train_mask_border > 0)
                {
                    int h           = batch.front()->img.h;
                    int w           = batch.front()->img.w;
                    train_crop_mask = CropMask(h, w, params->train_params.train_mask_border).to(device);
                    TensorToImage<unsigned char>(train_crop_mask).save(full_experiment_dir + "/train_mask.png");
                }

                auto result = pipeline->Forward(*scene_data.scene, batch, train_crop_mask, false);
                scene_data.epoch_loss += result.float_loss;
                epoch_loss += result.float_loss.loss_float * batch.size();
                num_images += batch.size();

                result.loss.backward();

                if (!structure_only)
                {
                    pipeline->OptimizerStep(epoch_id);
                }
                scene_data.scene->OptimizerStep(epoch_id, structure_only);
                bar.addProgress(batch.size());
                bar.SetPostfix(" Cur=" + std::to_string(result.float_loss.loss_float) + " " +
                               std::to_string(num_images) + " Avg=" + std::to_string(epoch_loss / num_images));
            }
        }
        train_scenes->Unload();
        return epoch_loss / num_images;
    }

    void EvalEpoch(int epoch_id, bool save_checkpoint)
    {
        train_scenes->StartEpoch();

        if (params->train_params.interpolate_eval_settings)
        {
            SAIGA_ASSERT(params->train_params.optimize_eval_camera == false);
            for (int i = 0; i < train_scenes->data.size(); ++i)
            {
                auto indices = train_scenes->data[i].not_training_indices;
                train_scenes->data[i].scene->camera->InterpolateFromNeighbors(indices);
            }
        }

        // Eval
        torch::NoGradGuard ngg;
        float epoch_loss           = 0;
        int num_images             = 0;
        auto [loader, loader_size] = train_scenes->DataLoader(train_scenes->test_samplers, false);

        pipeline->Train(false);

        float best_loss  = 1000000;
        float worst_loss = 0;
        ForwardResult best_batch, worst_batch;

        bool write_test_images = save_checkpoint && params->train_params.write_test_images;

        Saiga::ProgressBar bar(std::cout, "Eval  " + std::to_string(epoch_id) + " |", loader_size, 30, false, 5000);
        for (std::vector<NeuralTrainData>& batch : *loader)
        {
            SAIGA_ASSERT(batch.size() == 1);
            int scene_id_of_batch = batch.front()->scene_id;
            auto& scene_data      = train_scenes->data[scene_id_of_batch];
            train_scenes->Load(device, scene_id_of_batch);
            train_scenes->Train(epoch_id, false);
            int camera_id = batch.front()->img.camera_index;

            SAIGA_ASSERT(!torch::GradMode::is_enabled());
            auto result = pipeline->Forward(*scene_data.scene, batch, scene_data.eval_crop_mask[camera_id], true,
                                            write_test_images | params->train_params.write_images_at_checkpoint);

            if (params->train_params.write_images_at_checkpoint)
            {
                for (int i = 0; i < result.image_ids.size(); ++i)
                {
                    // In average only write 10 images
                    if (Random::sampleBool(std::min(1.0, 10.0 / loader_size)) || i < 30 || true)
                    {
                        auto err = ImageTransformation::ErrorImage(result.outputs[i], result.targets[i]);
                        TemplatedImage<ucvec3> combined(err.h, err.w + result.outputs[i].w);
                        combined.getImageView().setSubImage(0, 0, result.outputs[i].getImageView());
                        combined.getImageView().setSubImage(0, result.outputs[i].w, err.getImageView());
#ifdef TBLOGGER
                        // LogImage(
                        //     tblogger.get(), combined,
                        //     "Checkpoint" + leadingZeroString(epoch_id, 4) + "/" +
                        //     scene_data.scene->scene->scene_name, result.image_ids[i]);
#endif

                        // OLD/ORIGINAL NAMINGS (using index instead of file name)
                        {
                            std::string original_dir = ep_dir + "/original_namings";
                            std::filesystem::create_directory(original_dir);
                            result.outputs[i].save(original_dir + "/" + scene_data.scene->scene->scene_name + "_" +
                                                   leadingZeroString(result.image_ids[i], 5) + "_col" +
                                                   params->train_params.output_file_type);


                            auto& scene   = train_scenes->data[train_scenes->current_scene].scene->scene;
                            const auto fd = scene->Frame(result.image_ids[i]);
                            SAIGA_ASSERT(
                                std::filesystem::exists(scene->dataset_params.image_dir + "/" + fd.target_file));
                            std::string source = "../../../" + scene->dataset_params.image_dir + "/" + fd.target_file;
                            if (scene->dataset_params.image_dir[0] == '/')
                            {
                                source = scene->dataset_params.image_dir + "/" + fd.target_file;
                            }

                            std::string target = original_dir + "/" + scene_data.scene->scene->scene_name + "_" +
                                                 leadingZeroString(result.image_ids[i], 5) + "_col_gt" +
                                                 params->train_params.output_file_type;

                            std::filesystem::create_symlink(source, target);
                            //                        result.targets[i].save(original_dir + "/" +
                            //                        scene_data.scene->scene->scene_name + "_" +
                            //                                               leadingZeroString(result.image_ids[i], 5) +
                            //                                               "_gt" +
                            //                                               params->train_params.output_file_type);


                            if (params->train_params.compare_gt_depth_images)
                            {
                                std::string depth_gt_name = original_dir + "/" + scene_data.scene->scene->scene_name +
                                                            "_" + leadingZeroString(result.image_ids[i], 5) +
                                                            "_depth_gt" + params->train_params.output_file_type;
                                result.depth_targets[i].save(depth_gt_name);


                                std::string depth_output_name = original_dir + "/" +
                                                                scene_data.scene->scene->scene_name + "_" +
                                                                leadingZeroString(result.image_ids[i], 5) + "_depth" +
                                                                params->train_params.output_file_type;
                                result.depth_outputs[i].save(depth_output_name);
                            }
                        }
                        // BETTER NAMINGS
                        {
                            auto& scene   = train_scenes->data[train_scenes->current_scene].scene->scene;
                            const auto fd = scene->Frame(result.image_ids[i]);

                            std::string source_image_name = std::filesystem::path(fd.target_file).stem().string();
                            result.outputs[i].save(ep_dir + "/" + source_image_name +
                                                   params->train_params.output_file_type);


                            SAIGA_ASSERT(
                                std::filesystem::exists(scene->dataset_params.image_dir + "/" + fd.target_file));
                            std::string source = "../../../" + scene->dataset_params.image_dir + "/" + fd.target_file;
                            if (scene->dataset_params.image_dir[0] == '/')
                            {
                                source = scene->dataset_params.image_dir + "/" + fd.target_file;
                            }

                            std::string target =
                                ep_dir + "/" + source_image_name + "_gt" + params->train_params.output_file_type;

                            std::filesystem::create_symlink(source, target);
                            //                        result.targets[i].save(original_dir + "/" +
                            //                        scene_data.scene->scene->scene_name + "_" +
                            //                                               leadingZeroString(result.image_ids[i], 5) +
                            //                                               "_gt" +
                            //                                               params->train_params.output_file_type);


                            if (params->train_params.compare_gt_depth_images)
                            {
                                std::string depth_gt_name = ep_dir + "/" + source_image_name + "_depth_gt" +
                                                            params->train_params.output_file_type;
                                result.depth_targets[i].save(depth_gt_name);


                                std::string depth_output_name =
                                    ep_dir + "/" + source_image_name + "_depth" + params->train_params.output_file_type;
                                result.depth_outputs[i].save(depth_output_name);
                            }
                        }
                    }
                }
            }
            if (write_test_images)
            {
                if (result.float_loss.loss_float < best_loss)
                {
                    best_loss  = result.float_loss.loss_float;
                    best_batch = result;
                }

                if (result.float_loss.loss_float > worst_loss)
                {
                    worst_loss  = result.float_loss.loss_float;
                    worst_batch = result;
                }
            }

            epoch_loss += result.float_loss.loss_float;
            scene_data.epoch_loss += result.float_loss;
            num_images += batch.size();

            bar.addProgress(batch.size());
            bar.SetPostfix(" Cur=" + std::to_string(result.float_loss.loss_float) +
                           " Avg=" + std::to_string(epoch_loss / num_images));
        }
        train_scenes->Unload();

        bar.Quit();

        if (write_test_images)
        {
            console << "Best - Worst (Eval) [" << best_loss << ", " << worst_loss << "]" << std::endl;

            for (int i = 0; i < best_batch.targets.size(); ++i)
            {
                best_batch.targets[i].save(ep_dir + "/img_best_" + to_string(best_batch.image_ids[i]) + "_target" +
                                           params->train_params.output_file_type);
                best_batch.outputs[i].save(ep_dir + "/img_best_" + to_string(best_batch.image_ids[i]) + "_output" +
                                           params->train_params.output_file_type);
            }
            for (int i = 0; i < worst_batch.targets.size(); ++i)
            {
                worst_batch.targets[i].save(ep_dir + "/img_worst_" + to_string(worst_batch.image_ids[i]) + "_target" +
                                            params->train_params.output_file_type);
                worst_batch.outputs[i].save(ep_dir + "/img_worst_" + to_string(worst_batch.image_ids[i]) + "_output" +
                                            params->train_params.output_file_type);
            }
        }

        for (auto& sd : train_scenes->data)
        {
            console << "Loss: " << std::setw(20) << sd.scene->scene->scene_name << " ";
            sd.epoch_loss.Average().Print();
        }
    }
};


CombinedParams LoadParamsHybrid(int argc, const char** argv)
{
    CLI::App app{"Train NePO on your Scenes", "nepo_train"};

    std::string config_file;
    app.add_option("--config", config_file)->required();
    auto params = CombinedParams();
    params.Load(app);


    try
    {
        app.parse(argc, argv);
    }
    catch (CLI::ParseError& error)
    {
        std::cout << "Parsing failed!" << std::endl;
        std::cout << error.what() << std::endl;
        CHECK(false);
    }

    std::cout << "Loading Config File " << config_file << std::endl;
    params.Load(config_file);
    app.parse(argc, argv);

    return params;
}

void call_handler(int signal)
{
    instance->signal_handler(signal);
    exit(0);
}

int main(int argc, const char* argv[])
{
    std::cout << "Git ref: " << GIT_SHA1 << std::endl;

    params = std::make_shared<CombinedParams>(LoadParamsHybrid(argc, argv));

    if (params->train_params.random_seed == 0)
    {
        std::cout << "generating random seed..." << std::endl;
        params->train_params.random_seed = Random::generateTimeBasedSeed();
    }

    {
        std::cout << "Using Random Seed: " << params->train_params.random_seed << std::endl;
        Random::setSeed(params->train_params.random_seed);
        torch::manual_seed(params->train_params.random_seed * 937545);
    }


    params->Check();
    console << "torch::cuda::cudnn_is_available() " << torch::cuda::cudnn_is_available() << std::endl;
    std::filesystem::create_directories("experiments/");

    {
        // transfer image folder to local tmp folder (mostly for clusters)
        // images should be in scene folder
        if (!params->train_params.temp_image_dir.empty() && params->train_params.temp_image_dir != " ")
        {
            std::cout << "Copy scene to local temp folder" << std::endl;
            std::string job_id_sub_folder = "/_x_/";
            if (std::getenv("SLURM_JOBID") != nullptr)
            {
                job_id_sub_folder = "/_" + std::string(std::getenv("SLURM_JOBID")) + "_/";
            }
            std::filesystem::create_directory(params->train_params.temp_image_dir + job_id_sub_folder);
            for (int i = 0; i < params->train_params.scene_names.size(); ++i)
            {
                std::string scene_name = params->train_params.scene_names[i];
                std::string path_to_sc = params->train_params.scene_base_dir + scene_name;

                std::string path_to_tmp = params->train_params.temp_image_dir + job_id_sub_folder + scene_name;

                std::cout << "Copy " << path_to_sc << " to " << path_to_tmp << std::endl;

                std::filesystem::remove_all(path_to_tmp);
                std::filesystem::create_directory(path_to_tmp);
                //                std::filesystem::copy(path_to_sc, path_to_tmp,
                //                std::filesystem::copy_options::recursive);
                {
                    std::string file_ini = path_to_sc + "/dataset.ini";
                    SAIGA_ASSERT(std::filesystem::exists(file_ini));
                    auto dataset_params = SceneDatasetParams(file_ini);

                    if (!std::filesystem::exists(path_to_tmp + "/images/"))
                        std::filesystem::copy(dataset_params.image_dir, path_to_tmp + "/images/",
                                              std::filesystem::copy_options::recursive);
                    // std::filesystem::remove_all(path_to_tmp+ "/images/");
                    std::cout << "replace image dir with " << path_to_tmp + "/images/" << std::endl;
                    dataset_params.image_dir                = path_to_tmp + "/images/";
                    params->train_params.override_image_dir = path_to_tmp + "/images/";
                    if (params->train_params.use_image_masks)
                    {
                        if (!std::filesystem::exists(path_to_tmp + "/masks/"))
                            std::filesystem::copy(dataset_params.mask_dir, path_to_tmp + "/masks/",
                                                  std::filesystem::copy_options::recursive);
                        // std::filesystem::remove_all(path_to_tmp+ "/images/");
                        std::cout << "replace mask dir with " << path_to_tmp + "/masks/" << std::endl;
                        dataset_params.mask_dir = path_to_tmp + "/masks/";
                    }
                    if (params->train_params.compare_gt_depth_images)
                    {
                        if (!std::filesystem::exists(path_to_tmp + "/depth/"))
                            std::filesystem::copy(dataset_params.depth_dir, path_to_tmp + "/depth/",
                                                  std::filesystem::copy_options::recursive);
                        // std::filesystem::remove_all(path_to_tmp+ "/images/");
                        std::cout << "replace depth dir with " << path_to_tmp + "/depth/" << std::endl;
                        dataset_params.depth_dir = path_to_tmp + "/depth/";
                    }

                    //                    std::filesystem::remove(file_ini);
                    //                    dataset_params.Save(file_ini);
                }
            }
            //            params->train_params.scene_base_dir = params->train_params.temp_image_dir + job_id_sub_folder;
            std::cout << "Finished copying" << std::endl;
        }
    }

    {
        // signal handler for cluster
        std::signal(SIGTERM, call_handler);
        std::signal(SIGINT, call_handler);
#ifdef __linux__
        std::signal(SIGHUP, call_handler);
#endif
    }

    {
        NeuralTrainer trainer;
    }

    CHECK_CUDA_ERROR(cudaDeviceReset());

    return 0;
}
