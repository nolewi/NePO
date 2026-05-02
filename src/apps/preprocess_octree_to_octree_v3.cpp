/**
 * Copyright (c) 2021 Darius Rückert
 * Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "saiga/core/util/commandLineArguments.h"

#include "data/SceneData.h"
#include "rendering/Octree.h"

void PreprocessOctreeToOctree(std::string scene_dir)
{
    ScopedTimerPrintLine tim("PreprocessPointcloudToOctree");

//    auto scene = std::make_shared<SceneData>(scene_dir);

    std::shared_ptr<CombinedParams> params = std::make_shared<CombinedParams>();
    params->train_params.scene_base_dir = scene_dir;
    params->train_params.scene_names[0] = "";

    std::shared_ptr<Octree> octree = std::make_shared<Octree>(params);

    octree->load3(scene_dir);
    octree->save3_to_scene(scene_dir);
    std::cout << "DONE!" << std::endl;
}

int main(int argc, char* argv[])
{
    CLI::App app{"Point Cloud Preprocessor (Convert to Octree v3)", "preprocess_pointcloud_to_octree_v3"};

    std::string scene_path;
    app.add_option("--scene_path", scene_path)->required();

    CLI11_PARSE(app, argc, argv);

    PreprocessOctreeToOctree(scene_path);

    return 0;
}
