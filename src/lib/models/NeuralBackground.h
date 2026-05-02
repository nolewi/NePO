/**
* Copyright (c) 2021 Darius Rückert
* Licensed under the MIT License.
* See LICENSE file for more information.
*/

#pragma once
#include "saiga/core/model/UnifiedMesh.h"
#include "saiga/core/util/file.h"
#include "saiga/cuda/cudaTimer.h"
#include "saiga/vision/torch/TorchHelper.h"

#include "saiga/core/util/FileSystem.h"

using namespace Saiga;

// [num_channels]
class NeuralBackgroundImpl : public torch::nn::Module
{
   public:
    NeuralBackgroundImpl(int num_channels);

    NeuralBackgroundImpl(const Saiga::UnifiedMesh& model, int channels = 4);

    std::vector<float> GetBackgroundColor()
    {
        std::vector<float> desc;
        for (int j = 0; j < background_color.size(0); ++j)
        {
            float f = background_color[j].item().toFloat();
            desc.push_back(f);
        }
        return desc;
    }

    void SetBackgroundColor(std::vector<float> col)
    {
        torch::NoGradGuard ngg;
        background_color.set_(torch::from_blob(col.data(), {(long)col.size()}).to(background_color.device()).clone());
    }

    int BackgroundChannels()
    {
        return background_color.size(0);
    }

    // [channels]
    torch::Tensor background_color;
};

TORCH_MODULE(NeuralBackground);
