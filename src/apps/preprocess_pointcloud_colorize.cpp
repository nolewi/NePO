/**
 * Copyright (c) 2021 Darius Rückert
 * Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/core/util/ProgressBar.h"
#include "saiga/core/util/commandLineArguments.h"

#include "data/SceneData.h"

template <typename T>
void fill(TemplatedImage<T>& img, T val)
{
    for (int y = 0; y < img.h; ++y)
    {
        for (int x = 0; x < img.w; ++x)
        {
            img(y, x) = val;
        }
    }
}

void writePLY(const std::string& filename, const std::vector<vec3>& position, const std::vector<vec3>& normal,
              const std::vector<vec4>& color)
{
    if (position.size() != normal.size() || position.size() != color.size())
    {
        std::cerr << "Error: Position, normal, and color vectors must have the same size." << std::endl;
        return;
    }

    std::ofstream outFile(filename);
    if (!outFile)
    {
        std::cerr << "Error: Unable to open file for writing." << std::endl;
        return;
    }

    // Write PLY header
    outFile << "ply\n";
    outFile << "format ascii 1.0\n";
    outFile << "element vertex " << position.size() << "\n";
    outFile << "property float x\n";
    outFile << "property float y\n";
    outFile << "property float z\n";
    outFile << "property float nx\n";
    outFile << "property float ny\n";
    outFile << "property float nz\n";
    outFile << "property uchar red\n";
    outFile << "property uchar green\n";
    outFile << "property uchar blue\n";
    outFile << "end_header\n";

    Saiga::ProgressBar bar(std::cout, "Writing points ", position.size(), 30, true, 5000, "points");
    // Write point data
    for (size_t i = 0; i < position.size(); ++i)
    {
        outFile << position[i].x() << " " << position[i].y() << " " << position[i].z() << " ";
        outFile << normal[i].x() << " " << normal[i].y() << " " << normal[i].z() << " ";
        outFile << static_cast<int>(color[i].x() * 255) << " ";
        outFile << static_cast<int>(color[i].y() * 255) << " ";
        outFile << static_cast<int>(color[i].z() * 255) << "\n";
        bar.addProgress(1);
    }
    bar.Quit();

    std::cout << "PLY file written: " << filename << std::endl;
}

void writePLYBinary(const std::string& filename, const std::vector<vec3>& position, const std::vector<vec3>& normal,
                    const std::vector<vec4>& color, bool skip_color_0_alpha = false, int num_skipped_points = 0)
{
    if (position.size() != normal.size() || position.size() != color.size())
    {
        std::cerr << "Error: Position, normal, and color vectors must have the same size." << std::endl;
        return;
    }

    std::ofstream outFile(filename, std::ios::binary);
    if (!outFile)
    {
        std::cerr << "Error: Unable to open file for writing." << std::endl;
        return;
    }

    int num_element_vertex = position.size();
    if (skip_color_0_alpha)
    {
        num_element_vertex -= num_skipped_points;
    }

    // Write PLY header
    outFile << "ply\n";
    outFile << "format binary_little_endian 1.0\n";
    outFile << "element vertex " << num_element_vertex << "\n";
    outFile << "property float x\n";
    outFile << "property float y\n";
    outFile << "property float z\n";
    outFile << "property float nx\n";
    outFile << "property float ny\n";
    outFile << "property float nz\n";
    outFile << "property uchar red\n";
    outFile << "property uchar green\n";
    outFile << "property uchar blue\n";
    outFile << "end_header\n";

    Saiga::ProgressBar bar(std::cout, "Writing points ", position.size(), 30, true, 5000, "points");
    // Write point data
    for (size_t i = 0; i < position.size(); ++i)
    {
        if (skip_color_0_alpha && color[i].w() == 0) continue;

        outFile.write(reinterpret_cast<const char*>(&position[i]), sizeof(vec3));
        outFile.write(reinterpret_cast<const char*>(&normal[i]), sizeof(vec3));

        uint8_t r = static_cast<uint8_t>(color[i].x() * 255);
        uint8_t g = static_cast<uint8_t>(color[i].y() * 255);
        uint8_t b = static_cast<uint8_t>(color[i].z() * 255);

        outFile.write(reinterpret_cast<const char*>(&r), sizeof(uint8_t));
        outFile.write(reinterpret_cast<const char*>(&g), sizeof(uint8_t));
        outFile.write(reinterpret_cast<const char*>(&b), sizeof(uint8_t));
        bar.addProgress(1);
    }
    bar.Quit();

    std::cout << "Binary PLY file written: " << filename << std::endl;
}

void PreprocessPointcloud(std::string scene_dir)
{
    ScopedTimerPrintLine tim("PreprocessPointcloudColorize");
    std::shared_ptr<SceneData> scene;
    {
        ScopedTimerPrintLine load_scene_timer("Load SceneData");
        scene = std::make_shared<SceneData>(scene_dir);
    }

    {
        ScopedTimerPrintLine load_scene_timer("Reset Color");
        scene->point_cloud.SetVertexColor(vec4(0, 0, 0, 0));
    }

    {
        ScopedTimerPrintLine load_scene_timer("Project points and accumulate color");

        for (int f = 0; f < scene->frames.size(); f++)
        {
            std::cout << "Processing image " << f << " / " << scene->frames.size() - 1 << std::endl;
            auto& fd = scene->frames[f];
            Saiga::TemplatedImage<ucvec3> img_gt_large(scene->dataset_params.image_dir + "/" + fd.target_file);
            Saiga::ProgressBar bar(std::cout, "Projecting points ", scene->point_cloud.position.size(), 30, true, 5000,
                                   "points");
            std::atomic_int found_points = 0;

#pragma omp parallel for
            for (int i = 0; i < scene->point_cloud.position.size(); ++i)
            {
                bar.addProgress(1);
                vec3 pos     = scene->point_cloud.position[i];
                auto [ip, d] = fd.Project3(pos);

                if (d <= 0 || !img_gt_large.inImage(ip)) continue;

                uvec3 img_col = img_gt_large.at<ucvec3>(ip.y(), ip.x());
                vec4 add_col  = vec4(img_col.x(), img_col.y(), img_col.z(), 0) / 255.0f;
                scene->point_cloud.color[i] += add_col + vec4(0, 0, 0, 1);
                found_points++;
            }
            bar.Quit();
            std::cout << "Found points: " << found_points << std::endl;
        }
    }

    {
        ScopedTimerPrintLine load_scene_timer("Normalize color");
        for (int i = 0; i < scene->point_cloud.position.size(); ++i)
        {
            if (scene->point_cloud.color[i].w() > 0)
            {
                scene->point_cloud.color[i] = scene->point_cloud.color[i] / scene->point_cloud.color[i].w();
            }
            else
            {
                scene->point_cloud.color[i] = vec4(0, 0, 0, 1);
            }
        }
    }

    {
        ScopedTimerPrintLine load_scene_timer("Saving Model");
        writePLYBinary(scene_dir + "/point_cloud_col_bin.ply", scene->point_cloud.position, scene->point_cloud.normal,
                       scene->point_cloud.color);
    }
}

void PreprocessPointcloudDepthPrepass(std::string scene_dir)
{
    ScopedTimerPrintLine tim("PreprocessPointcloudColorize");
    std::shared_ptr<SceneData> scene;
    {
        ScopedTimerPrintLine load_scene_timer("Load SceneData");
        scene = std::make_shared<SceneData>(scene_dir);
    }

    {
        ScopedTimerPrintLine reset_color_timer("Reset Color");
        scene->point_cloud.SetVertexColor(vec4(0, 0, 0, 0));
    }

    {
        ScopedTimerPrintLine project_points_timer("Project points and accumulate color");

        for (int f = 0; f < scene->frames.size(); f++)
        {
            std::cout << "Processing image " << f << " / " << scene->frames.size() - 1 << std::endl;
            auto& fd = scene->frames[f];
            Saiga::TemplatedImage<ucvec3> img_gt_large(scene->dataset_params.image_dir + "/" + fd.target_file);
            Saiga::TemplatedImage<float> img_depth(img_gt_large.h, img_gt_large.w);
            fill<float>(img_depth, 100000.0f);

            Saiga::ProgressBar bar(std::cout, "Projecting points for depth", scene->point_cloud.position.size(), 30,
                                   true, 5000, "points");
            std::atomic_int found_points = 0;

#pragma omp parallel for
            for (int i = 0; i < scene->point_cloud.position.size(); ++i)
            {
                bar.addProgress(1);
                vec3 pos     = scene->point_cloud.position[i];
                auto [ip, d] = fd.Project3(pos);

                if (d <= 0 || !img_gt_large.inImage(ip)) continue;

                // This is not super accurate as it does not do the replacement atomically but it is still better than
                // not checking the depth at all
                if (d < img_depth.at<float>(ip.y(), ip.x()))
                {
                    img_depth.at<float>(ip.y(), ip.x()) = d;
                }
            }
            bar.Quit();


            Saiga::ProgressBar bar2(std::cout, "Projecting points ", scene->point_cloud.position.size(), 30, true, 5000,
                                    "points");
#pragma omp parallel for
            for (int i = 0; i < scene->point_cloud.position.size(); ++i)
            {
                bar2.addProgress(1);
                vec3 pos     = scene->point_cloud.position[i];
                auto [ip, d] = fd.Project3(pos);

                if (d <= 0 || !img_gt_large.inImage(ip) || d > img_depth.at<float>(ip.y(), ip.x()) + 0.1) continue;

                uvec3 img_col = img_gt_large.at<ucvec3>(ip.y(), ip.x());
                vec4 add_col  = vec4(img_col.x() / 255.0f, img_col.y() / 255.0f, img_col.z() / 255.0f, 1);
                scene->point_cloud.color[i] += add_col;
                found_points++;
            }
            bar2.Quit();
            std::cout << "Found points: " << found_points << std::endl;
        }
    }

    //    std::vector<int> indices_to_remove;
    //    indices_to_remove.reserve(scene->point_cloud.position.size());
    std::atomic_int counter = 0;
    {
        ScopedTimerPrintLine normalize_color_timer("Normalize color");
#pragma omp parallel for
        for (int i = 0; i < scene->point_cloud.position.size(); ++i)
        {
            if (scene->point_cloud.color[i].w() > 0)
            {
                scene->point_cloud.color[i] = scene->point_cloud.color[i] / scene->point_cloud.color[i].w();
            }
            else
            {
                int index = counter++;
                //                indices_to_remove[index]    = i;
                scene->point_cloud.color[i] = vec4(0, 0, 0, 0);
            }
        }
    }
    //    {
    //        ScopedTimerPrintLine load_scene_timer("Removing indices (" + std::to_string(counter) + ")");
    //
    //        for (int i = counter - 1; i >= 0; --i)
    //        {
    //            scene->point_cloud.position.erase(scene->point_cloud.position.begin() + indices_to_remove[i]);
    //            scene->point_cloud.color.erase(scene->point_cloud.color.begin() + indices_to_remove[i]);
    //            scene->point_cloud.normal.erase(scene->point_cloud.normal.begin() + indices_to_remove[i]);
    //            scene->point_cloud.data.erase(scene->point_cloud.data.begin() + indices_to_remove[i]);
    //        }
    //    }

    std::cout << "Uncolored points: " << counter << std::endl;
    std::cout << "Remaining points: " << scene->point_cloud.position.size() - counter << std::endl;
    {
        ScopedTimerPrintLine save_scene_timer("Saving Model");
        writePLYBinary(scene_dir + "/point_cloud_col_bin_depth_pre_pruned.ply", scene->point_cloud.position,
                       scene->point_cloud.normal, scene->point_cloud.color, true, counter);
    }
}

// This function is only "needed" in the case that the ply file was deleted but the colorization does not produce good
// results and the original point cloud has good colors already
void PreprocessNothingWritePLY(std::string scene_dir)
{
    ScopedTimerPrintLine tim("PreprocessPointcloudColorize");
    std::shared_ptr<SceneData> scene;
    {
        ScopedTimerPrintLine load_scene_timer("Load SceneData");
        scene = std::make_shared<SceneData>(scene_dir);
    }

    {
        ScopedTimerPrintLine save_scene_timer("Saving Model");
        writePLYBinary(scene_dir + "/point_cloud.ply", scene->point_cloud.position, scene->point_cloud.normal,
                       scene->point_cloud.color);
    }
}

int main(int argc, char* argv[])
{
    CLI::App app{"Point Cloud Preprocessor (Colorize)", "preprocess_pointcloud_colorizee"};

    std::string scene_path;
    app.add_option("--scene_path", scene_path)->required();

    CLI11_PARSE(app, argc, argv);

    //    PreprocessPointcloud(scene_path);
    PreprocessPointcloudDepthPrepass(scene_path);
    //    PreprocessNothingWritePLY(scene_path);

    return 0;
}
