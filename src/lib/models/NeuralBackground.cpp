/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#include "NeuralBackground.h"

using namespace Saiga;

NeuralBackgroundImpl::NeuralBackgroundImpl(int num_channels)
{
    background_color = torch::ones({num_channels}) * -1;

    register_parameter("background_color", background_color);

    std::cout << "GPU memory - Background: " << (background_color.nbytes()) / 1000000.0 << "MB" << std::endl;
}

NeuralBackgroundImpl::NeuralBackgroundImpl(const UnifiedMesh& model, int channels) : NeuralBackgroundImpl(channels)
{
    if (channels == 3)
    {
        SetBackgroundColor({0, 0, 0});
    }
    else if (channels == 4)
    {
        SetBackgroundColor({0, 0, 0, 1});
    }
}
