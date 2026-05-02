/**
 * Copyright (c) 2021 Darius Rückert
 * Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/core/util/commandLineArguments.h"

#include "data/SceneData.h"
#include "rendering/Octree.h"

void PreprocessPointcloudToOctree(std::string scene_dir, int node_points, int max_levels)
{
    ScopedTimerPrintLine tim("PreprocessPointcloudToOctree");

    auto scene = std::make_shared<SceneData>(scene_dir);

    Octree ot(scene->point_cloud, max_levels, node_points, nullptr, nullptr);
    ot.align_index_to_id();
    ot.save3(scene_dir);
    std::cout << "DONE!" << std::endl;
}

int main(int argc, char* argv[])
{
    CLI::App app{"Point Cloud Preprocessor (Convert to Octree)", "preprocess_pointcloud_to_octree"};

    std::string scene_path;
    int point_factor = 1;
    int node_points  = 50000;
    int max_levels   = 7;
    app.add_option("--scene_path", scene_path)->required();
    app.add_option("--point_factor", point_factor, "THIS OPTION DOES NOTHING.");
    app.add_option("--node_points", node_points, "The maximum number of points in an octree node");
    app.add_option("--max_levels", max_levels, "The maximum number of levels in an octree");


    CLI11_PARSE(app, argc, argv);

    PreprocessPointcloudToOctree(scene_path, node_points, max_levels);

    return 0;
}
