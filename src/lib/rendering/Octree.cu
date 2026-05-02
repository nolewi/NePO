/**
* Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#include "saiga/core/util/ProgressBar.h"
#include "saiga/vision/torch/CudaHelper.h"

#include "Octree.h"

static constexpr int default_block_size = 256;
std::shared_ptr<CombinedParams> OctreeNode::params;

using spOctreeNode = std::shared_ptr<OctreeNode>;

OctreeNode::OctreeNode() = default;

OctreeNode::OctreeNode(OctreeNode o000, OctreeNode o001, OctreeNode o010, OctreeNode o011, OctreeNode o100,
                       OctreeNode o101, OctreeNode o110, OctreeNode o111, bool as_parent)
{
    min = o000.min;
    max = o111.max;

    if (as_parent)
    {
        //        insert_child(0, 0, 0, o000);
        //        insert_child(0, 0, 1, o001);
        //        insert_child(0, 1, 0, o010);
        //        insert_child(0, 1, 1, o011);
        //        insert_child(1, 0, 0, o100);
        //        insert_child(1, 0, 1, o101);
        //        insert_child(1, 1, 0, o110);
        //        insert_child(1, 1, 1, o111);
        is_leaf = false;
        for (auto& on : {o000, o001, o010, o011, o100, o101, o110, o111})
        {
            if (on.point_count > 0)
            {
                insert_child(on);
                point_count += on.point_count;
                //                point_indices.insert(point_indices.end(), on.point_indices.begin(),
                //                on.point_indices.end());
            }
        }
    }
    else
    {
        for (auto& on : {o000, o001, o010, o011, o100, o101, o110, o111})
        {
            point_count += on.point_count;
            //            point_indices.insert(point_indices.end(), on.point_indices.begin(), on.point_indices.end());
        }
    }
}

OctreeNode::OctreeNode(spOctreeNode o000, spOctreeNode o001, spOctreeNode o010, spOctreeNode o011, spOctreeNode o100,
                       spOctreeNode o101, spOctreeNode o110, spOctreeNode o111, bool as_parent)
{
    min = o000->min;
    max = o111->max;

    if (as_parent)
    {
        is_leaf = false;
        for (auto& on : {o000, o001, o010, o011, o100, o101, o110, o111})
        {
            float avg_point_dis_per_point = 0;
            if (on->point_count > 0)
            {
                insert_child(on);
                point_count += on->point_count;
                avg_point_dis_per_point += on->avg_point_dist * on->point_count;
                //                point_indices.insert(point_indices.end(), on->point_indices.begin(),
                //                on->point_indices.end());
            }
            avg_point_dis_per_point /= point_count;
            avg_point_dist = avg_point_dis_per_point;
        }
    }
    else
    {
        for (auto& on : {o000, o001, o010, o011, o100, o101, o110, o111})
        {
            point_count += on->point_count;
            avg_point_dist += on->avg_point_dist / 8;
            //            point_indices.insert(point_indices.end(), on->point_indices.begin(), on->point_indices.end());
        }
    }
}

void OctreeNode::insert_child(int x, int y, int z, spOctreeNode o)
{
    SAIGA_ASSERT(x == 0 || x == 1);
    SAIGA_ASSERT(y == 0 || y == 1);
    SAIGA_ASSERT(z == 0 || z == 1);
    int index = x + 2 * y + 4 * z;
    children.reserve(8);
    children[index] = o;
    child_count++;
}

void OctreeNode::insert_child(int x, int y, int z, OctreeNode& o)
{
    spOctreeNode sp_o = std::make_shared<OctreeNode>(o);
    insert_child(x, y, z, sp_o);
}

void OctreeNode::insert_child(spOctreeNode o)
{
    SAIGA_ASSERT(child_count < 8);
    children.push_back(o);
    child_count++;
}

void OctreeNode::insert_child(const OctreeNode& o)
{
    spOctreeNode sp_o = std::make_shared<OctreeNode>(o);
    insert_child(sp_o);
}

void OctreeNode::split() {}

void OctreeNode::insert_point(const vec3& position, const int& i)
{
    int index = point_cloud.points.size();  // TODO: this is the index that it probably should be later
    point_cloud.points.push_back({position, i});
}
void OctreeNode::insert_normal(const vec3& normal)
{
    point_cloud.normal.push_back(normal);
}
void OctreeNode::insert_color(const vec4& color)
{
    point_cloud.color.push_back(color);
}
void OctreeNode::insert_data(const vec4& data)
{
    point_cloud.data.push_back(data);
}
vec3 OctreeNode::getPosition() const
{
    return 0.5f * (min + max);
}

vec3 OctreeNode::cornerPoint(int cornerIndex) const
{
    SAIGA_ASSERT(0 <= cornerIndex && cornerIndex <= 7);
    switch (cornerIndex)
    {
        default:
        case 0:
            return vec3(min[0], min[1], min[2]);
        case 1:
            return vec3(min[0], min[1], max[2]);
        case 2:
            return vec3(min[0], max[1], max[2]);
        case 3:
            return vec3(min[0], max[1], min[2]);
        case 4:
            return vec3(max[0], min[1], min[2]);
        case 5:
            return vec3(max[0], min[1], max[2]);
        case 6:
            return vec3(max[0], max[1], max[2]);
        case 7:
            return vec3(max[0], max[1], min[2]);
    }
}

bool OctreeNode::contains(const vec3& p) const
{
    if (min[0] > p[0] || max[0] < p[0]) return false;
    if (min[1] > p[1] || max[1] < p[1]) return false;
    if (min[2] > p[2] || max[2] < p[2]) return false;

    return true;  // overlap
}

thrust::pair<vec3, float> OctreeNode::BoundingSphere() const
{
    vec3 center  = getPosition();
    vec3 diag    = max - min;
    float radius = diag.norm() * 0.5f;
    return {center, radius};
}

void OctreeNode::init_texture()
{
    if (params)
    {
        if (params->train_params.texture_color_init)
        {
            init_texture(3, params->train_params.texture_random_init, params->pipeline_params.log_texture, false);
        }
        else
        {
            init_texture(params->pipeline_params.num_texture_channels, params->train_params.texture_random_init,
                         params->pipeline_params.log_texture, false);
        }
    }
    else
    {
        std::runtime_error("Params was not set for octree");
    }
}

void OctreeNode::init_texture(int num_channels, bool random_init, bool log_texture, bool empty)
{
    int size = point_cloud_cuda->t_position.size(0);
    texture  = NeuralPointTexture(num_channels, size, random_init, log_texture, empty);
}

__global__ void copy_texture_at_correct_position(StaticDeviceTensor<float, 2> src_tex,
                                                 StaticDeviceTensor<float, 2> dst_tex, ArrayView<PositionIndex> points,
                                                 vec4 col)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= points.size()) return;
    for (int i = 0; i < src_tex.sizes[0]; ++i)
    {
        dst_tex(i, id) = src_tex(i, points[id].index);  // TODO: index might be wrong at this position!

        //        dst_tex(i, id) = col(i); // use this if you want to color the chunks
    }
}

void copy_texture_at_correct_position(torch::Tensor& src_tex, torch::Tensor& dst_tex, std::vector<PositionIndex> points,
                                      vec4 col)
{
    torch::NoGradGuard guard;
    for (int i = 0; i < points.size(); ++i)
    {
        for (int c = 0; c < src_tex.size(0); ++c)
        {
            dst_tex[c][i] = src_tex[c][points[i].index];  // TODO: index might be wrong at this position!
            //        dst_tex(i, id) = col(i); // use this if you want to color the chunks
        }
    }
}
__global__ void give_texture_random_color_kernel(StaticDeviceTensor<float, 2> tex, vec4 col)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= tex.sizes[1]) return;
    for (int c = 0; c < tex.sizes[0]; ++c)
    {
        tex(c, id) = col(c);  // use this if you want to color the chunks
    }
}

void give_texture_random_color(torch::Tensor& tex, vec4 col)
{
    torch::NoGradGuard guard;
    for (int i = 0; i < tex.size(1); ++i)
    {
        for (int c = 0; c < tex.size(0); ++c)
        {
            tex[c][i] = col(c);  // use this if you want to color the chunks
        }
    }
}

void OctreeNode::set_texture_from(NeuralPointTexture& tex)
{
    vec4 random_color = vec4(Random::sampleDouble(0, 1), Random::sampleDouble(0, 1), Random::sampleDouble(0, 1),
                             Random::sampleDouble(0, 1));

    bool push_everything_to_cuda = true;
    if (push_everything_to_cuda)
    {
        tex->texture     = tex->texture.to(torch::kCUDA);
        texture->texture = texture->texture.to(torch::kCUDA);
    }

    if (tex->texture.device() == torch::kCUDA)
    {
        texture->texture = texture->texture.to(torch::kCUDA);
        tex->texture     = tex->texture.to(torch::kCUDA);

        thrust::device_vector<PositionIndex> dv_points(point_cloud.points);

        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());

        int c = iDivUp(point_cloud.points.size(), default_block_size);
        copy_texture_at_correct_position<<<c, default_block_size>>>(tex->texture, texture->texture, dv_points,
                                                                    random_color);
        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
    }
    else
    {
        copy_texture_at_correct_position(tex->texture, texture->texture, point_cloud.points, random_color);
    }

    // set the index to the correct number after it was used in the texture lookup.
    // this enables us to use the node by itself without copying any information.
    align_index_to_id();

    //    texture->texture = texture->texture.detach();
    texture->texture.detach_();
    texture->register_buffer("texture", texture->texture);
}

void OctreeNode::align_index_to_id()
{
    // set the index to the correct number.
    // this enables us to use the node by itself without copying any information.
    for (int id = 0; id < point_cloud.points.size(); ++id)
    {
        point_cloud.points[id].index = id;
    }
}

void saveVectorToFile(const std::vector<vec4>& data, const std::string& filename)
{
    std::ofstream file(filename, std::ios::binary);  // Open the file in binary mode
    if (file.is_open())
    {
        // Write the vector size first to the file
        size_t size = data.size();
        file.write(reinterpret_cast<const char*>(&size), sizeof(size));

        // Write the vector elements to the file
        for (const auto& v : data)
        {
            file.write(reinterpret_cast<const char*>(v.data()), sizeof(float) * v.size());
        }

        file.close();
    }
    else
    {
        std::cerr << "Error opening the file " << filename << std::endl;
    }
}

void loadVectorFromFile(std::vector<vec4>& data, const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary);  // Open the file in binary mode
    if (file.is_open())
    {
        // Read the vector size first from the file
        size_t size;
        file.read(reinterpret_cast<char*>(&size), sizeof(size));

        // Resize the vector accordingly
        data.resize(size);

        // Read the vector elements from the file
        for (auto& v : data)
        {
            file.read(reinterpret_cast<char*>(v.data()), sizeof(float) * v.size());
        }

        file.close();
    }
    else
    {
        std::cerr << "Error opening the file " << filename << std::endl;
    }
}


std::vector<vec4> tensorToVec4Vector(const torch::Tensor& tensor)
{
    if (tensor.dtype() != torch::kFloat32)
    {
        std::cerr << "Expected float tensor" << std::endl;
        return std::vector<vec4>(0);
    }
    std::vector<vec4> v;
    if (tensor.dim() < 2)
    {
        if (tensor.dim() == 0)
        {
            std::cerr << "Expected Nx4 tensor" << std::endl;
            return std::vector<vec4>(0);
        }
        else if (tensor.dim() == 1)
        {
            torch::Tensor cpu_tensor = tensor.to(torch::kCPU).contiguous();
            auto* data_ptr           = reinterpret_cast<float*>(cpu_tensor.data_ptr<float>());
            auto v1                  = std::vector<float>(data_ptr, data_ptr + tensor.size(0));
            for (auto& val : v1)
            {
                v.push_back(vec4(val, val, val, 1));
            }
        }
    }
    else if (tensor.dim() == 2)
    {
        if (tensor.size(1) == 1)
        {
            torch::Tensor cpu_tensor = tensor.to(torch::kCPU).contiguous();
            auto* data_ptr           = reinterpret_cast<float*>(cpu_tensor.data_ptr<float>());
            auto v1                  = std::vector<float>(data_ptr, data_ptr + tensor.size(0));
            for (auto& val : v1)
            {
                v.push_back(vec4(val, val, val, 1));
            }
        }
        else if (tensor.size(1) == 2)
        {
            torch::Tensor cpu_tensor = tensor.to(torch::kCPU).contiguous();
            auto* data_ptr           = reinterpret_cast<vec2*>(cpu_tensor.data_ptr<float>());
            auto v2                  = std::vector<vec2>(data_ptr, data_ptr + tensor.size(0));
            for (auto& val : v2)
            {
                v.push_back(vec4(val.x(), val.y(), 0, 1));
            }
        }
        else if (tensor.size(1) == 3)
        {
            torch::Tensor cpu_tensor = tensor.to(torch::kCPU).contiguous();
            auto* data_ptr           = reinterpret_cast<vec3*>(cpu_tensor.data_ptr<float>());
            auto v3                  = std::vector<vec3>(data_ptr, data_ptr + tensor.size(0));
            for (auto& val : v3)
            {
                v.push_back(vec4(val.x(), val.y(), val.z(), 1));
            }
        }
        else if (tensor.size(1) == 4)
        {
            torch::Tensor cpu_tensor = tensor.to(torch::kCPU).contiguous();
            auto* data_ptr           = reinterpret_cast<vec4*>(cpu_tensor.data_ptr<float>());
            v                        = std::vector<vec4>(data_ptr, data_ptr + tensor.size(0));
        }
    }
    else
    {
        std::cerr << "Expected Nx4 tensor" << std::endl;
        return std::vector<vec4>(0);
    }

    return v;
}

void OctreeNode::save_untrainable(const std::string& path)
{
    std::string file_path     = path + "/" + node_file;
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";


    bool had_point_cloud_cuda = true;
    if (!point_cloud_cuda)
    {
        had_point_cloud_cuda = false;
        point_cloud_cuda     = NeuralPointCloudCuda(point_cloud);
        point_cloud_cuda->to(torch::kCPU);
    }
    if (!params || params->optimizer_params.fix_points)
    {
        torch::save(point_cloud_cuda->t_position, position_path);
    }
    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        torch::save(point_cloud_cuda->t_index, index_path);
        torch::save(point_cloud_cuda->t_normal, normal_path);
    }
    if (!had_point_cloud_cuda)
    {
        // free the point_cloud_cuda, so it doesn't take up gpu memory
        point_cloud_cuda = nullptr;
    }

    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        saveVectorToFile(point_cloud.color, color_path);
        saveVectorToFile(point_cloud.data, data_path);
    }
}

void OctreeNode::save_untrainable_to_vectors(std::vector<torch::Tensor>& tensors_tex,
                                             std::vector<torch::Tensor>& tensors_pos,
                                             std::vector<torch::Tensor>& tensors_norm,
                                             std::vector<torch::Tensor>& tensors_data,
                                             std::vector<torch::Tensor>& tensors_color,
                                             std::vector<torch::Tensor>& tensors_index)
{
    //    std::string file_path     = path + "/" + node_file;
    //    std::string position_path = file_path + ".position";
    //    std::string index_path    = file_path + ".index";
    //    std::string normal_path   = file_path + ".normal";
    //    std::string color_path    = file_path + ".color";
    //    std::string data_path     = file_path + ".data";


    bool had_point_cloud_cuda = true;
    if (!point_cloud_cuda)
    {
        had_point_cloud_cuda = false;
        point_cloud_cuda     = NeuralPointCloudCuda(point_cloud);
        point_cloud_cuda->to(torch::kCPU);
    }
    if (!params || params->optimizer_params.fix_points)
    {
        //        torch::save(point_cloud_cuda->t_position, position_path);
        tensors_pos.push_back(point_cloud_cuda->t_position);
    }
    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        //        torch::save(point_cloud_cuda->t_index, index_path);
        tensors_index.push_back(point_cloud_cuda->t_index);
        //        torch::save(point_cloud_cuda->t_normal, normal_path);
        tensors_norm.push_back(point_cloud_cuda->t_normal);
    }
    if (!had_point_cloud_cuda)
    {
        // free the point_cloud_cuda, so it doesn't take up gpu memory
        point_cloud_cuda = nullptr;
    }

    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        auto color_tensor = torch::from_blob(point_cloud.color.data(), {(long)point_cloud.color.size(), 4});
        tensors_color.push_back(color_tensor);
        //        saveVectorToFile(point_cloud.color, color_path);

        auto data_tensor = torch::from_blob(point_cloud.data.data(), {(long)point_cloud.data.size(), 4});
        tensors_data.push_back(data_tensor);
        //        saveVectorToFile(point_cloud.data, data_path);
    }
}

void OctreeNode::save_untrainable_to_map(std::map<std::string, torch::Tensor>& tensors_map)
{
    std::string file_path     = node_file;
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";


    bool had_point_cloud_cuda = true;
    if (!point_cloud_cuda)
    {
        had_point_cloud_cuda = false;
        point_cloud_cuda     = NeuralPointCloudCuda(point_cloud);
        point_cloud_cuda->to(torch::kCPU);
    }
    if (!params || params->optimizer_params.fix_points)
    {
        //        torch::save(point_cloud_cuda->t_position, position_path);
        tensors_map[position_path] = point_cloud_cuda->t_position;
    }
    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        //        torch::save(point_cloud_cuda->t_index, index_path);
        tensors_map[index_path] = point_cloud_cuda->t_index;
        //        torch::save(point_cloud_cuda->t_normal, normal_path);
        tensors_map[normal_path] = point_cloud_cuda->t_normal;
    }
    if (!had_point_cloud_cuda)
    {
        // free the point_cloud_cuda, so it doesn't take up gpu memory
        point_cloud_cuda = nullptr;
    }

    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        auto color_tensor       = torch::from_blob(point_cloud.color.data(), {(long)point_cloud.color.size(), 4});
        tensors_map[color_path] = color_tensor;
        //        saveVectorToFile(point_cloud.color, color_path);

        auto data_tensor       = torch::from_blob(point_cloud.data.data(), {(long)point_cloud.data.size(), 4});
        tensors_map[data_path] = data_tensor;
        //        saveVectorToFile(point_cloud.data, data_path);
    }
}

void OctreeNode::save_trainable(const std::string& path)
{
    std::string file_path     = path + "/" + node_file;
    std::string texture_path  = file_path + ".tex";
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";

    if (texture)
    {
        torch::save(texture->texture, texture_path);
    }

    if (params && !params->optimizer_params.fix_points)
    {
        bool had_point_cloud_cuda = true;
        if (!point_cloud_cuda)
        {
            had_point_cloud_cuda = false;
            point_cloud_cuda     = NeuralPointCloudCuda(point_cloud);
        }
        torch::save(point_cloud_cuda->t_position, position_path);
        if (!had_point_cloud_cuda)
        {
            // free the point_cloud_cuda, so it doesn't take up gpu memory
            point_cloud_cuda = nullptr;
        }
    }
    if (params && (params->optimizer_params.grow_points || params->optimizer_params.remove_background_points))
    {
        torch::save(point_cloud_cuda->t_index, index_path);
        torch::save(point_cloud_cuda->t_normal, normal_path);

        saveVectorToFile(point_cloud.color, color_path);
        saveVectorToFile(point_cloud.data, data_path);
    }
}

void OctreeNode::save_trainable_to_vectors(std::vector<torch::Tensor>& tensors_tex,
                                           std::vector<torch::Tensor>& tensors_pos,
                                           std::vector<torch::Tensor>& tensors_norm,
                                           std::vector<torch::Tensor>& tensors_data,
                                           std::vector<torch::Tensor>& tensors_color,
                                           std::vector<torch::Tensor>& tensors_index)
{
    //    std::string file_path     = path + "/" + node_file;
    //    std::string texture_path  = file_path + ".tex";
    //    std::string position_path = file_path + ".position";
    //    std::string index_path    = file_path + ".index";
    //    std::string normal_path   = file_path + ".normal";
    //    std::string color_path    = file_path + ".color";
    //    std::string data_path     = file_path + ".data";

    if (texture)
    {
        //        torch::save(texture->texture, texture_path);
        tensors_tex.push_back(texture->texture);
    }

    if (params && !params->optimizer_params.fix_points)
    {
        bool had_point_cloud_cuda = true;
        if (!point_cloud_cuda)
        {
            had_point_cloud_cuda = false;
            point_cloud_cuda     = NeuralPointCloudCuda(point_cloud);
        }
        //        torch::save(point_cloud_cuda->t_position, position_path);
        tensors_pos.push_back(point_cloud_cuda->t_position);
        if (!had_point_cloud_cuda)
        {
            // free the point_cloud_cuda, so it doesn't take up gpu memory
            point_cloud_cuda = nullptr;
        }
    }
    if (params && !params->optimizer_params.fix_points &&
        (params->optimizer_params.grow_points || params->optimizer_params.remove_background_points))
    {
        //        torch::save(point_cloud_cuda->t_index, index_path);
        tensors_index.push_back(point_cloud_cuda->t_index);
        //        torch::save(point_cloud_cuda->t_normal, normal_path);
        tensors_norm.push_back(point_cloud_cuda->t_normal);

        auto color_tensor = torch::from_blob(point_cloud.color.data(), {(long)point_cloud.color.size(), 4});
        tensors_color.push_back(color_tensor);
        //        saveVectorToFile(point_cloud.color, color_path);

        auto data_tensor = torch::from_blob(point_cloud.data.data(), {(long)point_cloud.data.size(), 4});
        tensors_data.push_back(data_tensor);
        //        saveVectorToFile(point_cloud.data, data_path);
    }
}

void OctreeNode::save_trainable_to_map(std::map<std::string, torch::Tensor>& tensors_map)
{
    std::string file_path     = node_file;
    std::string texture_path  = file_path + ".tex";
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";

    if (texture)
    {
        //        torch::save(texture->texture, texture_path);
        tensors_map[texture_path] = texture->texture;
    }

    if (params && !params->optimizer_params.fix_points)
    {
        bool had_point_cloud_cuda = true;
        if (!point_cloud_cuda)
        {
            had_point_cloud_cuda = false;
            point_cloud_cuda     = NeuralPointCloudCuda(point_cloud);
        }
        //        torch::save(point_cloud_cuda->t_position, position_path);
        tensors_map[position_path] = point_cloud_cuda->t_position;
        if (!had_point_cloud_cuda)
        {
            // free the point_cloud_cuda, so it doesn't take up gpu memory
            point_cloud_cuda = nullptr;
        }
    }
    if (params && !params->optimizer_params.fix_points &&
        (params->optimizer_params.grow_points || params->optimizer_params.remove_background_points))
    {
        //        torch::save(point_cloud_cuda->t_index, index_path);
        tensors_map[index_path] = point_cloud_cuda->t_index;
        //        torch::save(point_cloud_cuda->t_normal, normal_path);
        tensors_map[normal_path] = point_cloud_cuda->t_normal;

        auto color_tensor       = torch::from_blob(point_cloud.color.data(), {(long)point_cloud.color.size(), 4});
        tensors_map[color_path] = color_tensor;
        //        saveVectorToFile(point_cloud.color, color_path);

        auto data_tensor       = torch::from_blob(point_cloud.data.data(), {(long)point_cloud.data.size(), 4});
        tensors_map[data_path] = data_tensor;
        //        saveVectorToFile(point_cloud.data, data_path);
    }
}

void OctreeNode::save(const std::string& path)
{
    save_trainable(path);
    save_untrainable(path);
}

void OctreeNode::save_to_vectors(std::vector<torch::Tensor>& tensors_tex, std::vector<torch::Tensor>& tensors_pos,
                                 std::vector<torch::Tensor>& tensors_norm, std::vector<torch::Tensor>& tensors_data,
                                 std::vector<torch::Tensor>& tensors_color, std::vector<torch::Tensor>& tensors_index)
{
    save_trainable_to_vectors(tensors_tex, tensors_pos, tensors_norm, tensors_data, tensors_color, tensors_index);
    save_untrainable_to_vectors(tensors_tex, tensors_pos, tensors_norm, tensors_data, tensors_color, tensors_index);
}

void OctreeNode::save_to_map(std::map<std::string, torch::Tensor>& tensors_map)
{
    save_trainable_to_map(tensors_map);
    save_untrainable_to_map(tensors_map);
}

void OctreeNode::load_untrainable(const std::string& path)
{
    std::string scene_dir     = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    std::string octree_dir    = scene_dir + "/octree";
    std::string file_path     = octree_dir + "/" + node_file;
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";


    if (!point_cloud_cuda)
    {
        point_cloud_cuda = NeuralPointCloudCuda();
    }
    if (!params || params->optimizer_params.fix_points)
    {
        torch::load(point_cloud_cuda->t_position, position_path);
        point_cloud_cuda->register_buffer("t_position", point_cloud_cuda->t_position);
    }
    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        torch::load(point_cloud_cuda->t_index, index_path);
        torch::load(point_cloud_cuda->t_normal, normal_path);
        point_cloud_cuda->register_buffer("t_index", point_cloud_cuda->t_index);
        point_cloud_cuda->register_buffer("t_normal", point_cloud_cuda->t_normal);
    }

    point_cloud_cuda->to(torch::kCPU, true);
    if (!params || params->optimizer_params.fix_points)
    {
        //        point_cloud_cuda->t_position = point_cloud_cuda->t_position.to(torch::kCUDA);
        //        SAIGA_ASSERT(point_cloud_cuda->t_position.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_position.is_contiguous());
    }
    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        //        point_cloud_cuda->t_index  = point_cloud_cuda->t_index.to(torch::kCUDA);
        //        point_cloud_cuda->t_normal = point_cloud_cuda->t_normal.to(torch::kCUDA);

        //        SAIGA_ASSERT(point_cloud_cuda->t_index.is_cuda());
        //        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_index.is_contiguous());
        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_contiguous());

        loadVectorFromFile(point_cloud.color, color_path);
        loadVectorFromFile(point_cloud.data, data_path);
    }
}

void OctreeNode::load_untrainable_from_map_archive(torch::serialize::InputArchive& input_archive)
{
    std::string file_path     = node_file;
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";


    if (!point_cloud_cuda)
    {
        point_cloud_cuda = NeuralPointCloudCuda();
    }
    if (!params || params->optimizer_params.fix_points)
    {
        //        torch::load(point_cloud_cuda->t_position, position_path);
        input_archive.try_read(position_path, point_cloud_cuda->t_position);
        point_cloud_cuda->register_buffer("t_position", point_cloud_cuda->t_position);
    }
    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        //        torch::load(point_cloud_cuda->t_index, index_path);
        input_archive.try_read(index_path, point_cloud_cuda->t_index);
        //        torch::load(point_cloud_cuda->t_normal, normal_path);
        input_archive.try_read(normal_path, point_cloud_cuda->t_normal);
        point_cloud_cuda->register_buffer("t_index", point_cloud_cuda->t_index);
        point_cloud_cuda->register_buffer("t_normal", point_cloud_cuda->t_normal);
    }

    point_cloud_cuda->to(torch::kCPU, true);
    if (!params || params->optimizer_params.fix_points)
    {
        //        point_cloud_cuda->t_position = point_cloud_cuda->t_position.to(torch::kCUDA);
        //        SAIGA_ASSERT(point_cloud_cuda->t_position.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_position.is_contiguous());
    }
    if (!params || (!params->optimizer_params.grow_points && !params->optimizer_params.remove_background_points))
    {
        //        point_cloud_cuda->t_index  = point_cloud_cuda->t_index.to(torch::kCUDA);
        //        point_cloud_cuda->t_normal = point_cloud_cuda->t_normal.to(torch::kCUDA);

        //        SAIGA_ASSERT(point_cloud_cuda->t_index.is_cuda());
        //        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_index.is_contiguous());
        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_contiguous());

        //        loadVectorFromFile(point_cloud.color, color_path);
        //        loadVectorFromFile(point_cloud.data, data_path);
        torch::Tensor color;
        input_archive.try_read(color_path, color);
        torch::Tensor data;
        input_archive.try_read(data_path, data);

        point_cloud.color = tensorToVec4Vector(color);
        point_cloud.data  = tensorToVec4Vector(data);
        if (point_cloud.color.size() != point_cloud_cuda->t_index.size(0))
        {
            point_cloud.color = std::vector<vec4>(point_cloud_cuda->t_index.size(0));
        }
        if (point_cloud.data.size() != point_cloud_cuda->t_index.size(0))
        {
            point_cloud.data = std::vector<vec4>(point_cloud_cuda->t_index.size(0));
        }
    }
}

void OctreeNode::load_trainable(const std::string& path)
{
    std::string file_path     = path + "/" + node_file;
    std::string texture_path  = file_path + ".tex";
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";

    if (!point_cloud_cuda)
    {
        point_cloud_cuda = NeuralPointCloudCuda();
    }
    if (params && !params->optimizer_params.fix_points)
    {
        torch::load(point_cloud_cuda->t_position, position_path);
        point_cloud_cuda->register_buffer("t_position", point_cloud_cuda->t_position);
    }

    if (params && (params->optimizer_params.grow_points || params->optimizer_params.remove_background_points))
    {
        torch::load(point_cloud_cuda->t_index, index_path);
        torch::load(point_cloud_cuda->t_normal, normal_path);
        point_cloud_cuda->register_buffer("t_index", point_cloud_cuda->t_index);
        point_cloud_cuda->register_buffer("t_normal", point_cloud_cuda->t_normal);
    }

    if (params && !params->optimizer_params.fix_points)
    {
        point_cloud_cuda->to(torch::kCPU, true);
        //        point_cloud_cuda->t_position = point_cloud_cuda->t_position.to(torch::kCUDA);
        //        SAIGA_ASSERT(point_cloud_cuda->t_position.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_position.is_contiguous());
    }
    if (params && (params->optimizer_params.grow_points || params->optimizer_params.remove_background_points))
    {
        //        point_cloud_cuda->t_index  = point_cloud_cuda->t_index.to(torch::kCUDA);
        //        point_cloud_cuda->t_normal = point_cloud_cuda->t_normal.to(torch::kCUDA);

        //        SAIGA_ASSERT(point_cloud_cuda->t_index.is_cuda());
        //        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_index.is_contiguous());
        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_contiguous());

        loadVectorFromFile(point_cloud.color, color_path);
        loadVectorFromFile(point_cloud.data, data_path);
    }

    if (!texture)
    {
        texture = NeuralPointTexture();
    }
    if (std::filesystem::exists(texture_path))
    {
        torch::load(texture->texture, texture_path);
        bool color_texture = false;
        if (color_texture)
        {
            texture->texture  = texture->texture.to(torch::kCUDA);
            vec4 random_color = vec4(Random::sampleDouble(0, 1), Random::sampleDouble(0, 1), Random::sampleDouble(0, 1),
                                     Random::sampleDouble(0, 1));
            int c             = iDivUp(texture->texture.size(1), default_block_size);
            give_texture_random_color_kernel<<<c, default_block_size>>>(texture->texture, random_color);
            texture->texture = texture->texture.to(torch::kCPU);
        }

        texture->texture.detach_();
        texture->register_buffer("texture", texture->texture);
    }
    else
    {
        init_texture();
        texture->texture = texture->texture.to(torch::kCUDA);
        //        texture->texture = texture->texture.detach();
        texture->texture.detach_();
        texture->register_buffer("texture", texture->texture);
    }
    //    SAIGA_ASSERT(texture->texture.is_cuda());
    SAIGA_ASSERT(texture->texture.is_contiguous());
    //    std::cout << "texture: " << texture->NumPoints() << " point_cloud_cuda: " << point_cloud_cuda->Size() <<
    //    std::endl;
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->Size());
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->t_position.size(0));
}

void OctreeNode::load_trainable_from_map_archive(torch::serialize::InputArchive& input_archive)
{
    std::string file_path     = node_file;
    std::string texture_path  = file_path + ".tex";
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";

    if (!point_cloud_cuda)
    {
        point_cloud_cuda = NeuralPointCloudCuda();
    }
    if (params && !params->optimizer_params.fix_points)
    {
        //        torch::load(point_cloud_cuda->t_position, position_path);
        input_archive.try_read(position_path, point_cloud_cuda->t_position);
        point_cloud_cuda->register_buffer("t_position", point_cloud_cuda->t_position);
    }

    if (params && (params->optimizer_params.grow_points || params->optimizer_params.remove_background_points))
    {
        //        torch::load(point_cloud_cuda->t_index, index_path);
        input_archive.try_read(index_path, point_cloud_cuda->t_index);
        //        torch::load(point_cloud_cuda->t_normal, normal_path);
        input_archive.try_read(normal_path, point_cloud_cuda->t_normal);
        point_cloud_cuda->register_buffer("t_index", point_cloud_cuda->t_index);
        point_cloud_cuda->register_buffer("t_normal", point_cloud_cuda->t_normal);
    }

    if (params && !params->optimizer_params.fix_points)
    {
        point_cloud_cuda->to(torch::kCPU, true);
        //        point_cloud_cuda->t_position = point_cloud_cuda->t_position.to(torch::kCUDA);
        //        SAIGA_ASSERT(point_cloud_cuda->t_position.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_position.is_contiguous());
    }
    if (params && (params->optimizer_params.grow_points || params->optimizer_params.remove_background_points))
    {
        //        point_cloud_cuda->t_index  = point_cloud_cuda->t_index.to(torch::kCUDA);
        //        point_cloud_cuda->t_normal = point_cloud_cuda->t_normal.to(torch::kCUDA);

        //        SAIGA_ASSERT(point_cloud_cuda->t_index.is_cuda());
        //        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_cuda());
        SAIGA_ASSERT(point_cloud_cuda->t_index.is_contiguous());
        SAIGA_ASSERT(point_cloud_cuda->t_normal.is_contiguous());

        //        loadVectorFromFile(point_cloud.color, color_path);
        //        loadVectorFromFile(point_cloud.data, data_path);
        torch::Tensor color;
        input_archive.try_read(color_path, color);
        torch::Tensor data;
        input_archive.try_read(data_path, data);

        point_cloud.color = tensorToVec4Vector(color);
        point_cloud.data  = tensorToVec4Vector(data);
        if (point_cloud.color.size() != point_cloud_cuda->t_index.size(0))
        {
            point_cloud.color = std::vector<vec4>(point_cloud_cuda->t_index.size(0));
        }
        if (point_cloud.data.size() != point_cloud_cuda->t_index.size(0))
        {
            point_cloud.data = std::vector<vec4>(point_cloud_cuda->t_index.size(0));
        }
    }

    if (!texture)
    {
        texture = NeuralPointTexture();
    }
    if (input_archive.try_read(texture_path, texture->texture))
    {
        //        torch::load(texture->texture, texture_path);
        bool color_texture = false;
        if (color_texture)
        {
            texture->texture  = texture->texture.to(torch::kCUDA);
            vec4 random_color = vec4(Random::sampleDouble(0, 1), Random::sampleDouble(0, 1), Random::sampleDouble(0, 1),
                                     Random::sampleDouble(0, 1));
            int c             = iDivUp(texture->texture.size(1), default_block_size);
            give_texture_random_color_kernel<<<c, default_block_size>>>(texture->texture, random_color);
            texture->texture = texture->texture.to(torch::kCPU);
        }

        texture->texture.detach_();
        texture->register_buffer("texture", texture->texture);
    }
    else
    {
        init_texture();
        texture->texture = texture->texture.to(torch::kCUDA);
        //        texture->texture = texture->texture.detach();
        texture->texture.detach_();
        texture->register_buffer("texture", texture->texture);
    }
    //    SAIGA_ASSERT(texture->texture.is_cuda());
    SAIGA_ASSERT(texture->texture.is_contiguous());
    //    std::cout << "texture: " << texture->NumPoints() << " point_cloud_cuda: " << point_cloud_cuda->Size() <<
    //    std::endl;
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->Size());
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->t_position.size(0));
}

void OctreeNode::load(const std::string& path)
{
    if (is_loaded)
    {
        return;
    }

    std::string file_path     = path + "/" + node_file;
    std::string texture_path  = file_path + ".tex";
    std::string position_path = file_path + ".position";
    std::string index_path    = file_path + ".index";
    std::string normal_path   = file_path + ".normal";
    std::string color_path    = file_path + ".color";
    std::string data_path     = file_path + ".data";


    if (!point_cloud_cuda)
    {
        point_cloud_cuda = NeuralPointCloudCuda();
    }
    torch::load(point_cloud_cuda->t_position, position_path);
    torch::load(point_cloud_cuda->t_index, index_path);
    torch::load(point_cloud_cuda->t_normal, normal_path);

    point_cloud_cuda->register_buffer("t_position", point_cloud_cuda->t_position);
    point_cloud_cuda->register_buffer("t_index", point_cloud_cuda->t_index);
    point_cloud_cuda->register_buffer("t_normal", point_cloud_cuda->t_normal);

    point_cloud_cuda->to(torch::kCUDA);
    //    point_cloud_cuda->t_position = point_cloud_cuda->t_position.to(torch::kCUDA);
    //    point_cloud_cuda->t_index    = point_cloud_cuda->t_index.to(torch::kCUDA);
    //    point_cloud_cuda->t_normal   = point_cloud_cuda->t_normal.to(torch::kCUDA);
    SAIGA_ASSERT(point_cloud_cuda->t_position.is_cuda());
    SAIGA_ASSERT(point_cloud_cuda->t_index.is_cuda());
    SAIGA_ASSERT(point_cloud_cuda->t_normal.is_cuda());
    SAIGA_ASSERT(point_cloud_cuda->t_position.is_contiguous());
    SAIGA_ASSERT(point_cloud_cuda->t_index.is_contiguous());
    SAIGA_ASSERT(point_cloud_cuda->t_normal.is_contiguous());

    if (!texture)
    {
        texture = NeuralPointTexture();
    }
    if (std::filesystem::exists(texture_path))
    {
        torch::load(texture->texture, texture_path);
        texture->register_buffer("texture", texture->texture);
    }
    else
    {
        init_texture();
        texture->texture = texture->texture.to(torch::kCUDA);
        //        texture->texture = texture->texture.detach();
        texture->texture.detach_();
        texture->register_buffer("texture", texture->texture);
    }
    //    PrintTensorInfo(texture->texture);

    //    std::cout << texture->NumPoints() << " " << point_cloud_cuda->Size() << " " <<
    //    point_cloud_cuda->t_position.size(0)
    //              << " " << point_cloud_cuda->t_index.size(0) << " " << point_cloud_cuda->t_normal.size(0) << " "
    //              << point_cloud_cuda->t_index.max().item().toInt() << std::endl;
    SAIGA_ASSERT(texture->texture.is_cuda());
    SAIGA_ASSERT(texture->texture.is_contiguous());
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->Size());
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->t_position.size(0));
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->t_index.size(0));
    SAIGA_ASSERT(texture->NumPoints() == point_cloud_cuda->t_normal.size(0));

    SAIGA_ASSERT(point_cloud_cuda->t_index.max().item().toInt() < texture->NumPoints());

    //    point_cloud.normal.resize(point_cloud_cuda->t_normal.size(0));
    //    torch::Tensor cp_normal = point_cloud_cuda->t_normal.contiguous().cpu();
    //    memcpy(point_cloud.normal.data(), cp_normal.data_ptr(), sizeof(int) * point_cloud.normal.size());

    //    std::vector<vec4> position(point_cloud_cuda->t_position.size(0));
    //    torch::Tensor cp_position = point_cloud_cuda->t_position.contiguous().cpu();
    //    memcpy(position.data(), cp_position.data_ptr(), sizeof(vec4) * position.size());

    //    std::vector<int> index = point_cloud_cuda->Indices();
    //    for (int i = 0; i < index.size(); ++i)
    //    {
    //        point_cloud.points.push_back({position[i], index[i]});
    //    }
    loadVectorFromFile(point_cloud.color, color_path);
    loadVectorFromFile(point_cloud.data, data_path);
    is_loaded = true;
}

void OctreeNode::load()
{
    load(params->train_params.full_experiment_dir);
}

void OctreeNode::free()
{
    point_cloud_cuda = nullptr;
    texture          = nullptr;
    optim            = nullptr;
    is_loaded        = false;
}

void OctreeNode::save_and_free(const std::string& path)
{
    save(path);
    free();
}

void OctreeNode::save_and_free()
{
    save(params->train_params.full_experiment_dir);
    free();
}

void OctreeNode::update_lr(double factor, double total_factor)
{
    if (optim)
    {
        UpdateLR(optim.get(), factor);
    }
}


std::shared_ptr<torch::optim::MyAdam> OctreeNode::optimizer()
{
    if (!optim)
    {
        std::string optim_dir  = params->train_params.full_experiment_dir + "/optimizers";
        std::string optim_file = optim_dir + "/" + node_file + ".optim";
        if (!std::filesystem::exists(optim_dir))
        {
            std::filesystem::create_directory(optim_dir);
        }
        if (!std::filesystem::exists(optim_file))
        {
            // create a new optimizer and save it
            std::vector<torch::optim::OptimizerParamGroup> g_l;
            auto opt_t_l = std::make_unique<torch::optim::MyAdamOptions>(params->optimizer_params.lr_texture);
            std::vector<torch::Tensor> ts_l;
            ts_l.push_back(texture->texture);
            g_l.emplace_back(ts_l, std::move(opt_t_l));

            optim = std::make_shared<torch::optim::MyAdam>(g_l, torch::optim::MyAdamOptions(1));
            torch::serialize::OutputArchive out_arch;
            optim->save(out_arch);
            out_arch.save_to(optim_file);
        }
        else
        {
            // load an optimizer
            std::vector<torch::optim::OptimizerParamGroup> g_l;
            auto opt_t_l = std::make_unique<torch::optim::MyAdamOptions>(params->optimizer_params.lr_texture);
            std::vector<torch::Tensor> ts_l;
            ts_l.push_back(texture->texture);
            g_l.emplace_back(ts_l, std::move(opt_t_l));

            optim = std::make_shared<torch::optim::MyAdam>(g_l, torch::optim::MyAdamOptions(1));
            torch::serialize::InputArchive input_archive;
            input_archive.load_from(optim_file);
            optim->load(input_archive);
        }
    }
    else
    {
        // TODO: remove this or do something else... (this generates 4GB of warnings because the function will be
        //  removed)

        //        auto op_params = optim->parameters();
        //
        //        auto dims = op_params[0].sizes().size();
        //        for (int i = 0; i < dims; ++i)
        //        {
        //            if (op_params[0].size(i) != texture->texture.size(i))
        //            {
        //                std::cerr << "Sizes don't match for texture and optimizer. Did you duplicate points without "
        //                             "duplicating the values in the optimizer?"
        //                          << std::endl;
        //            }
        //        }
    }
    return optim;
}

std::shared_ptr<torch::optim::MyAdam> OctreeNode::optimizer3()
{
    if (!optim)
    {
        // create a new optimizer and save it
        std::vector<torch::optim::OptimizerParamGroup> g_l;
        auto opt_t_l = std::make_unique<torch::optim::MyAdamOptions>(params->optimizer_params.lr_texture);
        std::vector<torch::Tensor> ts_l;
        ts_l.push_back(texture->texture);
        g_l.emplace_back(ts_l, std::move(opt_t_l));

        optim = std::make_shared<torch::optim::MyAdam>(g_l, torch::optim::MyAdamOptions(1));
    }
    return optim;
}

void OctreeNode::save_optimizer(const std::string& path)
{
    if (optim)
    {
        std::string optim_dir = path + "/optimizers";
        //        std::string optim_dir  = params->train_params.full_experiment_dir + "/optimizers";
        std::string optim_file = optim_dir + "/" + node_file + ".optim";
        if (!std::filesystem::exists(optim_dir))
        {
            std::filesystem::create_directory(optim_dir);
        }
        torch::serialize::OutputArchive out_arch;
        optim->save(out_arch);
        out_arch.save_to(optim_file);
    }
}

void OctreeNode::save_optimizer_to_master_archive(torch::serialize::OutputArchive& master_archive)
{
    if (optim)
    {
        std::string optim_file = node_file + ".optim";
        torch::serialize::OutputArchive out_arch;
        optim->save(out_arch);
        master_archive.write(optim_file, out_arch);
    }
}

void OctreeNode::load_optimizer(const std::string& path)
{
    std::string optim_dir = path + "/optimizers";
    //    std::string optim_dir = params->train_params.full_experiment_dir + "/optimizers";

    std::string optim_file = optim_dir + "/" + node_file + ".optim";

    if (!std::filesystem::exists(optim_dir))
    {
        std::filesystem::create_directory(optim_dir);
    }
    if (std::filesystem::exists(optim_file))
    {
        // load an optimizer
        std::vector<torch::optim::OptimizerParamGroup> g_l;
        auto opt_t_l = std::make_unique<torch::optim::MyAdamOptions>(params->optimizer_params.lr_texture);
        std::vector<torch::Tensor> ts_l;
        ts_l.push_back(texture->texture);
        g_l.emplace_back(ts_l, std::move(opt_t_l));

        optim = std::make_shared<torch::optim::MyAdam>(g_l, torch::optim::MyAdamOptions(1));
        torch::serialize::InputArchive input_archive;
        input_archive.load_from(optim_file);
        optim->load(input_archive);
    }
}

void OctreeNode::load_optimizer_from_master_archive(torch::serialize::InputArchive& master_archive)
{
    std::string optim_file = node_file + ".optim";
    // load an optimizer
    std::vector<torch::optim::OptimizerParamGroup> g_l;
    auto opt_t_l = std::make_unique<torch::optim::MyAdamOptions>(params->optimizer_params.lr_texture);
    std::vector<torch::Tensor> ts_l;
    ts_l.push_back(texture->texture);
    g_l.emplace_back(ts_l, std::move(opt_t_l));

    optim = std::make_shared<torch::optim::MyAdam>(g_l, torch::optim::MyAdamOptions(1));
    torch::serialize::InputArchive input_archive;
    if (master_archive.try_read(optim_file, input_archive))
    {
        optim->load(input_archive);
    }
    else
    {
        optim = nullptr;
    }
}

// aliases for the counting grid
using vui   = std::vector<uint64_t>;
using vvui  = std::vector<vui>;
using vvvui = std::vector<vvui>;

// using von   = std::vector<OctreeNode>;
// using vvon  = std::vector<von>;
// using vvvon = std::vector<vvon>;

// aliases for the node grids
using vson   = std::vector<spOctreeNode>;
using vvson  = std::vector<vson>;
using vvvson = std::vector<vvson>;


Octree::Octree(const Saiga::UnifiedMesh& model, int max_levels, int max_points, std::shared_ptr<CombinedParams> params,
               NeuralPointTexture texture)
    : max_levels(max_levels), max_points(max_points), params(params)
{
    OctreeNode::params = params;

    std::cout << "Generating Octree..." << std::endl;
    AABB aabb = model.BoundingBox();
    vec3 s    = aabb.Size();
    //    int grid_size = 128;
    int grid_size = 1;
    for (int i = 1; i < max_levels; ++i)
    {
        grid_size *= 2;
    }
    vvvui counting_grid(grid_size, vvui(grid_size, vui(grid_size, 0)));
    std::vector<vvvson> nodes(max_levels);
    nodes[max_levels - 1] = vvvson(grid_size, vvson(grid_size, vson(grid_size)));
    vvvson lut(grid_size, vvson(grid_size, vson(grid_size)));

    for (int i = 0; i < grid_size; ++i)
    {
        for (int j = 0; j < grid_size; ++j)
        {
            for (int k = 0; k < grid_size; ++k)
            {
                vec3 min = aabb.min + vec3(i * s.x() / grid_size, j * s.y() / grid_size, k * s.z() / grid_size);
                vec3 max = aabb.min +
                           vec3((i + 1) * s.x() / grid_size, (j + 1) * s.y() / grid_size, (k + 1) * s.z() / grid_size);
                nodes[max_levels - 1][i][j][k] = std::make_shared<OctreeNode>(min, max);
            }
        }
    }

    std::cout << "\tCounting points..." << std::endl;
    uint64_t num_points   = model.NumVertices();
    float min_point_dist  = 1e10;
    float max_point_dist  = -1e10;
    double avg_point_dist = 0;
    std::vector<float> dist_to_closest;
    dist_to_closest.reserve(model.data.size());
    for (int i = 0; i < model.NumVertices(); ++i)
    {
        const vec3& p = model.position[i];

        vec3 pos_rel      = p - aabb.min;
        vec3 pos_rel_01   = vec3(pos_rel.x() / s.x(), pos_rel.y() / s.y(), pos_rel.z() / s.z());
        ivec3 pos_in_grid = pos_rel_01 * grid_size;
        nodes[max_levels - 1][min(pos_in_grid.x(), grid_size - 1)][min(pos_in_grid.y(), grid_size - 1)]
             [min(pos_in_grid.z(), grid_size - 1)]
                 ->point_count++;
        nodes[max_levels - 1][min(pos_in_grid.x(), grid_size - 1)][min(pos_in_grid.y(), grid_size - 1)]
             [min(pos_in_grid.z(), grid_size - 1)]
                 ->avg_point_dist += model.data[i][0];
        min_point_dist = min(min_point_dist, model.data[i][0]);
        max_point_dist = max(max_point_dist, model.data[i][0]);
        avg_point_dist += double(model.data[i][0]) / model.NumVertices();
        dist_to_closest.push_back(model.data[i][0]);
    }

    auto it_median_dist = dist_to_closest.begin() + dist_to_closest.size() / 2;
    std::nth_element(dist_to_closest.begin(), it_median_dist, dist_to_closest.end());
    double median_point_dist = dist_to_closest[dist_to_closest.size() / 2];

    for (int i = 0; i < grid_size; ++i)
    {
        for (int j = 0; j < grid_size; ++j)
        {
            for (int k = 0; k < grid_size; ++k)
            {
                lut[i][j][k] = nodes[max_levels - 1][i][j][k];
                nodes[max_levels - 1][i][j][k]->avg_point_dist /= nodes[max_levels - 1][i][j][k]->point_count;
            }
        }
    }

    std::cout << "\tMerging sparse nodes..." << std::endl;
    bool poisson_dispersion = true;
    // in both cases we just want to merge so we have the densest nodes possible.
    if (!poisson_dispersion || poisson_dispersion)
    {
        int step_size = 1;
        for (int level = max_levels - 1; level > 0; level--)
        {
            int level_grid_size = grid_size / step_size;
            step_size *= 2;
            int level_down_grid_size = grid_size / step_size;
            nodes[level - 1] = vvvson(level_down_grid_size, vvson(level_down_grid_size, vson(level_down_grid_size)));

            for (int i = 0; i < level_grid_size; i += 2)
            {
                for (int j = 0; j < level_grid_size; j += 2)
                {
                    for (int k = 0; k < level_grid_size; k += 2)
                    {
                        spOctreeNode o000  = nodes[level][i][j][k];
                        spOctreeNode o001  = nodes[level][i][j][k + 1];
                        spOctreeNode o010  = nodes[level][i][j + 1][k];
                        spOctreeNode o011  = nodes[level][i][j + 1][k + 1];
                        spOctreeNode o100  = nodes[level][i + 1][j][k];
                        spOctreeNode o101  = nodes[level][i + 1][j][k + 1];
                        spOctreeNode o110  = nodes[level][i + 1][j + 1][k];
                        spOctreeNode o111  = nodes[level][i + 1][j + 1][k + 1];
                        uint64_t point_sum = o000->point_count + o001->point_count + o010->point_count +
                                             o011->point_count + o100->point_count + o101->point_count +
                                             o110->point_count + o111->point_count;
                        if (point_sum < 1.125 * max_points)
                        {
                            // merge the nodes
                            nodes[level - 1][i / 2][j / 2][k / 2] =
                                std::make_shared<OctreeNode>(o000, o001, o010, o011, o100, o101, o110, o111, false);

                            // point the look-up table to the new node
                            for (int ii = i * step_size / 2; ii < i * step_size / 2 + step_size; ++ii)
                            {
                                for (int jj = j * step_size / 2; jj < j * step_size / 2 + step_size; ++jj)
                                {
                                    for (int kk = k * step_size / 2; kk < k * step_size / 2 + step_size; ++kk)
                                    {
                                        lut[ii][jj][kk] = nodes[level - 1][i / 2][j / 2][k / 2];
                                    }
                                }
                            }
                        }
                        else
                        {
                            // insert a parent node
                            nodes[level - 1][i / 2][j / 2][k / 2] =
                                std::make_shared<OctreeNode>(o000, o001, o010, o011, o100, o101, o110, o111, true);
                        }
                    }
                }
            }
        }
    }
    else
    {
        bool merge_all = true;
        int step_size  = 1;

        for (int level = max_levels - 1; level > 0; level--)
        {
            int level_grid_size = grid_size / step_size;
            step_size *= 2;
            int level_down_grid_size = grid_size / step_size;
            nodes[level - 1] = vvvson(level_down_grid_size, vvson(level_down_grid_size, vson(level_down_grid_size)));

            for (int i = 0; i < level_grid_size; i += 2)
            {
                if (!merge_all) break;

                for (int j = 0; j < level_grid_size; j += 2)
                {
                    if (!merge_all) break;

                    for (int k = 0; k < level_grid_size; k += 2)
                    {
                        if (!merge_all) break;

                        spOctreeNode o000  = nodes[level][i][j][k];
                        spOctreeNode o001  = nodes[level][i][j][k + 1];
                        spOctreeNode o010  = nodes[level][i][j + 1][k];
                        spOctreeNode o011  = nodes[level][i][j + 1][k + 1];
                        spOctreeNode o100  = nodes[level][i + 1][j][k];
                        spOctreeNode o101  = nodes[level][i + 1][j][k + 1];
                        spOctreeNode o110  = nodes[level][i + 1][j + 1][k];
                        spOctreeNode o111  = nodes[level][i + 1][j + 1][k + 1];
                        uint64_t point_sum = o000->point_count + o001->point_count + o010->point_count +
                                             o011->point_count + o100->point_count + o101->point_count +
                                             o110->point_count + o111->point_count;
                        if (point_sum < 1.125 * max_points)
                        {
                            // merge the nodes
                        }
                        else
                        {
                            // insert a parent node
                            merge_all = false;
                        }
                    }
                }
            }

            for (int i = 0; i < level_grid_size; i += 2)
            {
                for (int j = 0; j < level_grid_size; j += 2)
                {
                    for (int k = 0; k < level_grid_size; k += 2)
                    {
                        spOctreeNode o000  = nodes[level][i][j][k];
                        spOctreeNode o001  = nodes[level][i][j][k + 1];
                        spOctreeNode o010  = nodes[level][i][j + 1][k];
                        spOctreeNode o011  = nodes[level][i][j + 1][k + 1];
                        spOctreeNode o100  = nodes[level][i + 1][j][k];
                        spOctreeNode o101  = nodes[level][i + 1][j][k + 1];
                        spOctreeNode o110  = nodes[level][i + 1][j + 1][k];
                        spOctreeNode o111  = nodes[level][i + 1][j + 1][k + 1];
                        uint64_t point_sum = o000->point_count + o001->point_count + o010->point_count +
                                             o011->point_count + o100->point_count + o101->point_count +
                                             o110->point_count + o111->point_count;
                        if (merge_all && point_sum < 1.125 * max_points)
                        {
                            // merge the nodes
                            nodes[level - 1][i / 2][j / 2][k / 2] =
                                std::make_shared<OctreeNode>(o000, o001, o010, o011, o100, o101, o110, o111, false);

                            // point the look-up table to the new node
                            for (int ii = i * step_size / 2; ii < i * step_size / 2 + step_size; ++ii)
                            {
                                for (int jj = j * step_size / 2; jj < j * step_size / 2 + step_size; ++jj)
                                {
                                    for (int kk = k * step_size / 2; kk < k * step_size / 2 + step_size; ++kk)
                                    {
                                        lut[ii][jj][kk] = nodes[level - 1][i / 2][j / 2][k / 2];
                                    }
                                }
                            }
                        }
                        else
                        {
                            // insert a parent node
                            nodes[level - 1][i / 2][j / 2][k / 2] =
                                std::make_shared<OctreeNode>(o000, o001, o010, o011, o100, o101, o110, o111, true);
                        }
                    }
                }
            }
        }
    }

    root = nodes[0][0][0][0];

    std::cout << "\tInserting points..." << std::endl;
    if (!model.HasNormal())
    {
        std::cout << "\t\tThe model does not seem to have normals! Using n = (0,1,0) instead." << std::endl;
    }
    // inset the points into the nodes
    for (int i = 0; i < model.NumVertices(); ++i)
    {
        //        float x = Random::sampleDouble(aabb.min.x(), aabb.max.x());
        //        float y = Random::sampleDouble(aabb.min.y(), aabb.max.y());
        //        float z = Random::sampleDouble(aabb.min.z(), aabb.max.z());
        const vec3& p = model.position[i];
        //        vec3 p = vec3(x, y, z);
        vec3 pos_rel      = p - aabb.min;
        vec3 pos_rel_01   = vec3(pos_rel.x() / s.x(), pos_rel.y() / s.y(), pos_rel.z() / s.z());
        ivec3 pos_in_grid = pos_rel_01 * grid_size;
        spOctreeNode on   = lut[min(pos_in_grid.x(), grid_size - 1)][min(pos_in_grid.y(), grid_size - 1)]
                             [min(pos_in_grid.z(), grid_size - 1)];
        on->insert_point(p, i);

        if (model.NumVertices() == model.normal.size())
        {
            on->insert_normal(model.normal[i]);
        }
        else
        {
            if (!model.HasNormal())
            {
                // this could be replaced by scene->dataset_params.scene_up_vector but we dont have access right now
                on->insert_normal(vec3(0, 1, 0));
            }
        }
        if (model.NumVertices() == model.color.size())
        {
            on->insert_color(model.color[i]);
        }
        if (model.NumVertices() == model.data.size())
        {
            on->insert_data(model.data[i]);
        }
    }

    std::cout << (*this) << std::endl;

    // BFS on inner nodes
    std::vector<spOctreeNode> bottom_up_list;
    std::vector<int> layer;  // gives the depth in the tree for each node
    bottom_up_list.push_back(root);
    layer.push_back(0);
    for (int i = 0; i < bottom_up_list.size(); ++i)
    {
        spOctreeNode on = bottom_up_list[i];
        for (int j = 0; j < on->child_count; ++j)
        {
            if (!on->children[j]->is_leaf)
            {
                bottom_up_list.push_back(on->children[j]);
                layer.push_back(layer[i] + 1);
            }
        }
    }

    // generate a list of nodes for each layer, so we can process each layer in parallel
    std::vector<std::vector<spOctreeNode>> node_list_per_layer(layer[layer.size() - 1] + 1);
    node_list_per_layer[0].push_back(root);
    for (int i = 0; i < node_list_per_layer.size(); ++i)
    {
        for (int j = 0; j < node_list_per_layer[i].size(); ++j)
        {
            spOctreeNode on = node_list_per_layer[i][j];
            for (int c = 0; c < on->child_count; ++c)
            {
                if (!on->children[c]->is_leaf)
                {
                    node_list_per_layer[i + 1].push_back(on->children[c]);
                }
            }
        }
    }

    std::cout << "\tDispersing points to parents..." << std::endl;
    if (!poisson_dispersion)
    {
        ScopedTimerPrintLine tim("\tDispersing points to parents...");
        /*
2 0.0244503 	16: 2056 of 8286 part: 0.248129
2 0.0244503 	15: 11939 of 50769 part: 0.235163
2 0.0244503 	14: 1304 of 5411 part: 0.240991
2 0.0244503 	13: 4038 of 16731 part: 0.241348
2 0.0244503 	12: 14238 of 59406 part: 0.239673
2 0.0244503 	11: 12555 of 131373 part: 0.0955676
2 0.0244503 	10: 2609 of 75050 part: 0.0347635
2 0.0244503 	9: 14662 of 62607 part: 0.234191
2 0.0244503 	8: 6209 of 25451 part: 0.243959
2 0.0244503 	7: 15722 of 63993 part: 0.245683
2 0.0244503 	6: 11570 of 49375 part: 0.234329
2 0.0244503 	5: 1910 of 7736 part: 0.246898
1 0.0489005 	4: 3394 of 13996 part: 0.242498
1 0.0489005 	3: 7784 of 32136 part: 0.242221
1 0.0489005 	2: 5939 of 76564 part: 0.0775691
1 0.0489005 	1: 7135 of 29266 part: 0.243798
0 0.0978011 	0: 5920 of 24255 part: 0.244073
         */
        // iterate backwards through list
        for (int i = bottom_up_list.size() - 1; i >= 0; --i)
        {
            spOctreeNode on = bottom_up_list[i];
            // count how many points are in the leaf nodes and calculate the number of points to be taken from each
            // child
            int point_sum   = 0;
            int points_left = max_points;
            std::vector<bool> fully_absorbable;
            int counter = 0;
            for (int j = 0; j < on->child_count; ++j)
            {
                spOctreeNode c = on->children[j];
                fully_absorbable.push_back(c->is_leaf && c->point_cloud.points.size() <= max_points / 8);
                if (fully_absorbable[j])
                {
                    points_left -= c->point_cloud.points.size();
                }
                else
                {
                    point_sum += c->point_cloud.points.size();
                    counter++;
                }
            }
            // this is the fraction of how many points we need to take out of every node
            float part = 0.5;  // if we have less points in children than we would need, just take 50% from each, so
                               // we still have enough points in each node to be efficient. Otherwise, there could
                               // be nodes with 0 points
            if (points_left < point_sum)
            {
                part = ((float)points_left) / (point_sum);
            }


            for (int j = 0; j < on->child_count; ++j)
            {
                spOctreeNode c = on->children[j];
                if (c->is_leaf && c->point_cloud.points.size() <= max_points / 8)
                {
                    // remove node and take all the points into the inner node
                    on->point_cloud.points.insert(on->point_cloud.points.end(), c->point_cloud.points.begin(),
                                                  c->point_cloud.points.end());
                    on->point_cloud.normal.insert(on->point_cloud.normal.end(), c->point_cloud.normal.begin(),
                                                  c->point_cloud.normal.end());
                    on->point_cloud.color.insert(on->point_cloud.color.end(), c->point_cloud.color.begin(),
                                                 c->point_cloud.color.end());
                    on->point_cloud.data.insert(on->point_cloud.data.end(), c->point_cloud.data.begin(),
                                                c->point_cloud.data.end());
                    on->children.erase(on->children.begin() + j);
                    on->child_count--;
                    j--;
                    if (on->child_count == 0)
                    {
                        on->is_leaf = true;
                    }
                    continue;
                }

                int child_actual_points = c->point_cloud.points.size();

                //  1. create an index vector of the same size as the point_cloud points vector.
                //  2. shuffle the index vector
                //  3. create a new temporary vector for the child
                //  4. insert m/8 points into parent.
                //  5. put the rest into the tmp vectors
                //  6. overwrite the child vectors with the tmp vectors

                // Seed the random number generator
                std::random_device rd;
                std::mt19937 gen(rd());
                // gen.seed(42);

                // Randomly select m/8 indices from the original vector
                std::vector<int> indices(child_actual_points);
                std::iota(indices.begin(), indices.end(), 0);  // Initialize indices with 0 to n-1
                std::shuffle(indices.begin(), indices.end(), gen);

                std::vector<PositionIndex> points_child;
                std::vector<vec4> normal_child;
                std::vector<vec4> color_child;
                std::vector<vec4> data_child;
                vec3 mx = vec3(-1000, -1000, -1000);
                vec3 mn = vec3(1000, 1000, 1000);

                int points_taken_from_child = c->point_cloud.points.size() * part;

                for (int k = 0; k < indices.size(); ++k)
                {
                    if (k < points_taken_from_child)
                    {
                        on->point_cloud.points.push_back(c->point_cloud.points[indices[k]]);
                        on->point_cloud.normal.push_back(c->point_cloud.normal[indices[k]]);
                        on->point_cloud.color.push_back(c->point_cloud.color[indices[k]]);
                        on->point_cloud.data.push_back(c->point_cloud.data[indices[k]]);
                    }
                    else
                    {
                        points_child.push_back(c->point_cloud.points[indices[k]]);
                        normal_child.push_back(c->point_cloud.normal[indices[k]]);
                        color_child.push_back(c->point_cloud.color[indices[k]]);
                        data_child.push_back(c->point_cloud.data[indices[k]]);

                        //                    mx.x() = max(mx.x(), c->point_cloud.points[indices[k]].position.x());
                        //                    mx.y() = max(mx.y(), c->point_cloud.points[indices[k]].position.y());
                        //                    mx.z() = max(mx.z(), c->point_cloud.points[indices[k]].position.z());
                        //
                        //                    mn.x() = min(mn.x(), c->point_cloud.points[indices[k]].position.x());
                        //                    mn.y() = min(mn.y(), c->point_cloud.points[indices[k]].position.y());
                        //                    mn.z() = min(mn.z(), c->point_cloud.points[indices[k]].position.z());
                    }
                }
                c->point_count -= points_taken_from_child;
                c->point_cloud.points = std::move(points_child);
                c->point_cloud.normal = std::move(normal_child);
                c->point_cloud.color  = std::move(color_child);
                c->point_cloud.data   = std::move(data_child);

                //            std::cout << "min(" << mn.x() << ", " << mn.x() << ", " << mn.x() << "), max(" <<
                //            mx.x()
                //            << ", " << mx.y()
                //                      << ", " << mx.z() << ")" << std::endl;
                // ALTERNATIVE:
                // basically do the same as above but with every nth_element assuming that the points are already
                // randomized enough
                //            int nth_elem            = c->point_cloud.points.size() / (max_points / 8);
                //            for (int k = 0; k < max_points / 8 && k < c->point_count; ++k)
                //            {
                //            }
            }
        }
    }
    else
    {
        ScopedTimerPrintLine tim("\tDispersing points to parents (poisson)...");
        std::cout << std::endl;
        // calculate the radius for all layers
        int deepest_layer            = layer[layer.size() - 1];
        float radius_increase_factor = 2.0;
        std::vector<float> radius(deepest_layer + 1);
        radius[deepest_layer] = radius_increase_factor * avg_point_dist;
        for (int i = deepest_layer - 1; i >= 0; --i)
        {
            radius[i] = radius_increase_factor * radius[i + 1];
        }
        // TODO: instead of over list, iterate over a layered data-structure (like the "nodes" array) amd use pragma omp
        //  parallel for

        // TODO: update point count in nodes
        // TODO: merge sparse children with neighbors (not with parents because we want to keep the correct densities)

        for (int l = node_list_per_layer.size() - 1; l >= 0; --l)
        {
            // this seems to work :)
#pragma omp parallel for
            for (int i = node_list_per_layer[l].size() - 1; i >= 0; --i)
            {
                spOctreeNode on = node_list_per_layer[l][i];
                if (on->is_leaf) continue;

                const vec3 center = on->getPosition();

                std::vector<std::tuple<float, int, int>> distance_index_list;

                for (int j = 0; j < on->child_count; ++j)
                {
                    spOctreeNode c = on->children[j];
                    for (int k = 0; k < c->point_cloud.points.size(); ++k)
                    {
                        const vec3& p = c->point_cloud.points[k].position;
                        float dist    = distance(p, center);
                        distance_index_list.emplace_back(dist, j, k);
                    }
                }

                std::sort(distance_index_list.begin(), distance_index_list.end(),
                          [](auto& left, auto& right) { return std::get<0>(left) < std::get<0>(right); });

                std::vector<std::tuple<float, int, int>> accepted;
                std::vector<std::tuple<float, int, int>> rejected;
                float poisson_disk_dist  = radius[l];
                int start_accepted_index = 0;
                //        int end_accepted_index   = 1;
                accepted.push_back(distance_index_list[0]);
                float outer_ring_dist = 0;

                for (int j = 1; j < distance_index_list.size(); ++j)
                {
                    float dist;
                    int cid, pid;
                    std::tie(dist, cid, pid) = distance_index_list[j];

                    outer_ring_dist = dist;
                    // adjust the searched points so the ones outside the radius are skipped
                    for (int a = start_accepted_index; a < accepted.size(); ++a)
                    {
                        float dist_a;
                        int cid_a, pid_a;
                        std::tie(dist_a, cid_a, pid_a) = accepted[a];
                        float inner_ring_dist          = outer_ring_dist - poisson_disk_dist;
                        if (dist_a < inner_ring_dist)
                        {
                            start_accepted_index++;
                        }
                        else
                        {
                            break;
                        }
                    }

                    vec3& p         = on->children[cid]->point_cloud.points[pid].position;
                    bool acceptable = true;
                    // test if the current point can be accepted into the higher level node.
                    for (int a = start_accepted_index; a < accepted.size(); ++a)
                    {
                        float dist_a;
                        int cid_a, pid_a;
                        std::tie(dist_a, cid_a, pid_a) = accepted[a];
                        vec3& p_a                      = on->children[cid_a]->point_cloud.points[pid_a].position;
                        if (distance(p_a, p) < poisson_disk_dist)
                        {
                            acceptable = false;
                            break;
                        }
                    }
                    if (acceptable)
                    {
                        accepted.push_back(distance_index_list[j]);
                    }
                    else
                    {
                        rejected.push_back(distance_index_list[j]);
                    }
                }
                std::cout << l << " " << radius[l] << " \t" << i << ": " << accepted.size() << " of "
                          << distance_index_list.size()
                          << " part: " << float(accepted.size()) / distance_index_list.size() << std::endl;
                for (int j = 0; j < accepted.size(); ++j)
                {
                    float dist_a;
                    int cid_a, pid_a;
                    std::tie(dist_a, cid_a, pid_a) = accepted[j];
                    PositionIndex pi               = {on->children[cid_a]->point_cloud.points[pid_a].position, j};
                    on->point_cloud.points.push_back(pi);
                    on->point_cloud.normal.push_back(on->children[cid_a]->point_cloud.normal[pid_a]);
                    on->point_cloud.color.push_back(on->children[cid_a]->point_cloud.color[pid_a]);
                    on->point_cloud.data.push_back(on->children[cid_a]->point_cloud.data[pid_a]);
                    on->point_count = 0;  // points in the current node are already included because the child point
                                          // counts have not been adjusted yet
                    for (int c = 0; c < on->child_count; ++c)
                    {
                        on->point_count += on->children[c]->point_count;
                    }
                    //                    on->point_count -= rejected.size();
                }

                std::vector<std::vector<PositionIndex>> cild_pos_new(8);
                std::vector<std::vector<vec4>> cild_norm_new(8);
                std::vector<std::vector<vec4>> cild_col_new(8);
                std::vector<std::vector<vec4>> cild_dat_new(8);
                for (int j = 0; j < rejected.size(); ++j)
                {
                    float dist_r;
                    int cid_r, pid_r;
                    std::tie(dist_r, cid_r, pid_r) = rejected[j];
                    PositionIndex pi               = {on->children[cid_r]->point_cloud.points[pid_r].position,
                                                      static_cast<int>(cild_pos_new[cid_r].size())};
                    cild_pos_new[cid_r].push_back(pi);
                    cild_norm_new[cid_r].push_back(on->children[cid_r]->point_cloud.normal[pid_r]);
                    cild_col_new[cid_r].push_back(on->children[cid_r]->point_cloud.color[pid_r]);
                    cild_dat_new[cid_r].push_back(on->children[cid_r]->point_cloud.data[pid_r]);
                }
                for (int c = 0; c < on->child_count; ++c)
                {
                    on->children[c]->point_cloud.points = cild_pos_new[c];
                    on->children[c]->point_cloud.normal = cild_norm_new[c];
                    on->children[c]->point_cloud.color  = cild_col_new[c];
                    on->children[c]->point_cloud.data   = cild_dat_new[c];
                    on->children[c]->point_count        = cild_pos_new[c].size();
                    for (int c2 = 0; c2 < on->children[c]->child_count; ++c2)
                    {
                        on->children[c]->point_count += on->children[c]->children[c2]->point_count;
                    }
                }

                for (int j = 0; j < on->child_count; ++j)
                {
                    spOctreeNode c = on->children[j];
                    if (c->is_leaf && c->point_cloud.points.size() <= 100)
                    {
                        // remove node and take all the points into the inner node
                        on->point_cloud.points.insert(on->point_cloud.points.end(), c->point_cloud.points.begin(),
                                                      c->point_cloud.points.end());
                        on->point_cloud.normal.insert(on->point_cloud.normal.end(), c->point_cloud.normal.begin(),
                                                      c->point_cloud.normal.end());
                        on->point_cloud.color.insert(on->point_cloud.color.end(), c->point_cloud.color.begin(),
                                                     c->point_cloud.color.end());
                        on->point_cloud.data.insert(on->point_cloud.data.end(), c->point_cloud.data.begin(),
                                                    c->point_cloud.data.end());
                        on->children.erase(on->children.begin() + j);
                        on->child_count--;
                        j--;
                        if (on->child_count == 0)
                        {
                            on->is_leaf = true;
                        }
                        continue;
                    }
                }
            }
        }
    }
    std::cout << std::endl << "AFTER BOTTOM-UP INNER NODE FILLING:" << std::endl;
    std::cout << (*this) << std::endl;


    // store the tree in a bfs vector (this is later used for the debug view)
    std::vector<int> h_nodes_in_layer(max_levels);
    std::vector<int> h_layer_start_index(max_levels);

    // add the nodes to the vector in a BFS fashion.
    bfs_tree.emplace_back(0, root);
    int current_layer = -1;
    for (int bfs_index = 0; bfs_index < bfs_tree.size(); bfs_index++)
    {
        int l           = bfs_tree[bfs_index].first;
        spOctreeNode on = bfs_tree[bfs_index].second;
        on->node_file   = to_string(bfs_index);
        for (int c = 0; c < on->child_count; c++)
        {
            bfs_tree.emplace_back(l + 1, on->children[c]);
        }
        h_nodes_in_layer[l]++;
        if (l != current_layer)
        {
            h_layer_start_index[l] = bfs_index;
            current_layer          = l;
        }
    }

    if (texture)
    {
        init_texture(texture->TextureChannels());
        set_texture_from(texture);
    }
    else
    {
        if (params)
        {
            if (params->train_params.texture_color_init)
            {
                init_texture(3, params->train_params.texture_random_init, params->pipeline_params.log_texture, false);
            }
            else
            {
                init_texture(4, params->train_params.texture_random_init, params->pipeline_params.log_texture, false);
            }
        }
        else
        {
            std::runtime_error("Params was not set for octree");
        }
        //        set_texture_from(texture);
    }
}

std::ostream& operator<<(std::ostream& os, const std::shared_ptr<Octree>& ot)
{
    os << *ot;
    return os;
}

std::ostream& operator<<(std::ostream& os, const Octree& ot)
{
    using namespace std;
    cout << "max_levels: " << ot.max_levels << endl;
    cout << "max_points: " << ot.max_points << endl;
    cout << "OCTREE: " << endl;
    std::vector<pair<int, spOctreeNode>> ov;
    ov.emplace_back(0, ot.root);
    int node_count      = 0;
    int leaf_node_count = 0;
    while (!ov.empty())
    {
        node_count++;
        auto op = ov.back();
        ov.pop_back();
        int layer         = op.first;
        auto on           = op.second;
        int actual_points = on->point_cloud.points.size();
        if (on->point_cloud_cuda)
        {
            actual_points = on->point_cloud_cuda->Size();
        }
        printf("%d", layer);
        cout << string(layer * 4, ' ') << "Node points: " << on->point_count << "\t actual points: " << actual_points;
        if (!on->is_leaf)
        {
            cout << endl;
            for (int i = on->child_count - 1; i >= 0; --i)
            {
                ov.emplace_back(layer + 1, on->children[i]);
            }
        }
        else
        {
            cout << " ♠" << endl;
            leaf_node_count++;
            if (on->point_count != actual_points)
            {
                cerr << "point sizes dont match for node " << node_count << " leaf " << leaf_node_count << endl
                     << on->point_count << " vs " << on->point_cloud.points.size() << endl;
            }
        }
    }

    // 281, 5: 229, 7: 847, 7bu: 580, after optim: 7: 786, 7bu: 555
    cout << "Total number of nodes: " << node_count << endl;
    // 246, 5: 194, 7: 711, 7bu: 444, after optim: 7: 660, 7bu: 429
    cout << "Number of leaf nodes:  " << leaf_node_count << endl;

    return os;
}

void Octree::init_texture()
{
    if (params)
    {
        if (params->train_params.texture_color_init)
        {
            init_texture(3, params->train_params.texture_random_init, params->pipeline_params.log_texture, false);
        }
        else
        {
            init_texture(4, params->train_params.texture_random_init, params->pipeline_params.log_texture, false);
        }
    }
    else
    {
        std::runtime_error("Params was not set for octree");
    }
}


void Octree::init_texture(int num_channels, bool random_init, bool log_texture, bool empty)
{
    // BFS on nodes
    std::vector<spOctreeNode> nodes;
    nodes.push_back(root);
    for (int i = 0; i < nodes.size(); ++i)
    {
        spOctreeNode on = nodes[i];
        on->init_texture(num_channels, random_init, log_texture, empty);
        for (int j = 0; j < on->child_count; ++j)
        {
            nodes.push_back(on->children[j]);
        }
    }
}

void Octree::set_texture_from(NeuralPointTexture& tex)
{  // BFS on nodes
    std::vector<spOctreeNode> nodes;
    nodes.push_back(root);
    for (int i = 0; i < nodes.size(); ++i)
    {
        spOctreeNode on = nodes[i];
        on->set_texture_from(tex);
        CUDA_SYNC_CHECK_ERROR();
        CHECK_CUDA_ERROR(cudaGetLastError());
        for (int j = 0; j < on->child_count; ++j)
        {
            nodes.push_back(on->children[j]);
        }
    }
}

void Octree::align_index_to_id()
{
    for (int bfs_index = 0; bfs_index < bfs_tree.size(); bfs_index++)
    {
        spOctreeNode on = bfs_tree[bfs_index].second;
        on->align_index_to_id();
    }
}

void Octree::save(const std::string& path, bool only_trainable)
{
    std::cout << "Saving Octree..." << std::endl;
    // save the structure of the octree in the scene directory as a json.
    json j(*this);
    std::string scene_dir = path;
    if (params)
    {
        scene_dir = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    }
    std::string octree_dir = scene_dir + "/octree";
    std::filesystem::create_directory(octree_dir);
    std::ofstream ot_scene(octree_dir + "/octree.json");
    ot_scene << j << std::endl;

    // if the scene has not yet been saved as an octree, save it as such
    if (!std::filesystem::exists(octree_dir + "/0.position"))
    {
        for (int i = 0; i < bfs_tree.size(); ++i)
        {
            auto& node = bfs_tree[i].second;
            node->to(torch::kCPU);
            std::cout << "\rSaving node id " << i << " / " << (bfs_tree.size() - 1) << " ";
            node->save(octree_dir);
        }
        std::cout << std::endl;
    }

    // save the nodes in the checkpoint dir
    std::string checkpoint_octree_dir = path + "/octree";
    // this should be correct but let's look at other issues first
    //    if (checkpoint_octree_dir == octree_dir)
    //    {
    //        return;
    //    }
    if (path == "")
    {
        checkpoint_octree_dir = octree_dir;
    }
    std::filesystem::create_directory(checkpoint_octree_dir);

    Saiga::ProgressBar bar(std::cout, "Saving nodes ", bfs_tree.size(), 30, false, 5000, "nodes");
    std::atomic_int num_points = 0;
    // #pragma omp parallel for
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        //        std::cout << "\rSaving node id " << i << " / " << (bfs_tree.size() - 1) << " ";
        auto& node = bfs_tree[i].second;

        if (!node->point_cloud_cuda)
        {
            num_points += node->point_cloud.points.size();
        }
        else
        {
            num_points += node->point_cloud_cuda->t_position.size(0);
        }
        if (!node->device.is_cpu())
        {
            node->to(torch::kCPU);
        }
        if (only_trainable)
        {
            node->save_trainable(checkpoint_octree_dir);
            node->save_optimizer(checkpoint_octree_dir);
        }
        else
        {
            node->save(checkpoint_octree_dir);
        }
        bar.addProgress(1);
        bar.SetPostfix("Saving node id " + std::to_string(i) + " / " + std::to_string(bfs_tree.size() - 1));
    }
    bar.Quit();

    std::cout << std::endl;

    std::cout << "=============================================================" << std::endl;
    std::cout << "NUMBER OF POINTS: " << num_points << std::endl;
    std::cout << "=============================================================" << std::endl;

    if (path != "")
    {
        std::string point_count_file_path = path + "/" + std::to_string(num_points) + "_points.txt";
        std::cout << point_count_file_path << std::endl;
        std::ofstream point_count_file(point_count_file_path);
        if (point_count_file.is_open())
        {
            point_count_file << std::to_string(num_points) + " points\n";
            point_count_file.close();
        }
    }

    std::cout << std::endl;
}


void Octree::save2(const std::string& path, bool only_trainable)
{
    std::cout << "Saving Octree..." << std::endl;
    // save the structure of the octree in the scene directory as a json.
    json j(*this);
    std::string scene_dir = path;
    if (params)
    {
        scene_dir = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    }
    std::string octree_dir = scene_dir + "/octree";
    std::filesystem::create_directory(octree_dir);
    std::ofstream ot_scene(octree_dir + "/octree.json");
    ot_scene << j << std::endl;

    std::vector<torch::Tensor> tensors_tex;
    std::vector<torch::Tensor> tensors_pos;
    std::vector<torch::Tensor> tensors_norm;
    std::vector<torch::Tensor> tensors_data;
    std::vector<torch::Tensor> tensors_color;
    std::vector<torch::Tensor> tensors_index;

    // if the scene has not yet been saved as an octree, save it as such
    if (!std::filesystem::exists(octree_dir + "/0.position"))
    {
        for (int i = 0; i < bfs_tree.size(); ++i)
        {
            auto& node = bfs_tree[i].second;
            node->to(torch::kCPU);
            std::cout << "\rSaving node id " << i << " / " << (bfs_tree.size() - 1) << " ";
            node->save_to_vectors(tensors_tex, tensors_pos, tensors_norm, tensors_data, tensors_color, tensors_index);
        }
        std::cout << std::endl;
        torch::save(tensors_tex, path + "/total_octree_tex.pt");
        torch::save(tensors_pos, path + "/total_octree_pos.pt");
        torch::save(tensors_norm, path + "/total_octree_norm.pt");
        torch::save(tensors_data, path + "/total_octree_data.pt");
        torch::save(tensors_color, path + "/total_octree_color.pt");
        torch::save(tensors_index, path + "/total_octree_index.pt");
    }

    tensors_tex.clear();
    tensors_pos.clear();
    tensors_norm.clear();
    tensors_data.clear();
    tensors_color.clear();
    tensors_index.clear();

    // save the nodes in the checkpoint dir
    std::string checkpoint_octree_dir = path + "/octree";
    // this should be correct but let's look at other issues first
    //    if (checkpoint_octree_dir == octree_dir)
    //    {
    //        return;
    //    }
    if (path == "")
    {
        checkpoint_octree_dir = octree_dir;
    }
    std::filesystem::create_directory(checkpoint_octree_dir);

    Saiga::ProgressBar bar(std::cout, "Saving nodes ", bfs_tree.size(), 30, false, 5000, "nodes");
    std::atomic_int num_points = 0;
    // #pragma omp parallel for
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        //        std::cout << "\rSaving node id " << i << " / " << (bfs_tree.size() - 1) << " ";
        auto& node = bfs_tree[i].second;

        if (!node->point_cloud_cuda)
        {
            num_points += node->point_cloud.points.size();
        }
        else
        {
            num_points += node->point_cloud_cuda->t_position.size(0);
        }
        if (!node->device.is_cpu())
        {
            node->to(torch::kCPU);
        }
        if (only_trainable)
        {
            node->save_trainable_to_vectors(tensors_tex, tensors_pos, tensors_norm, tensors_data, tensors_color,
                                            tensors_index);
            node->save_optimizer(checkpoint_octree_dir);
        }
        else
        {
            node->save_to_vectors(tensors_tex, tensors_pos, tensors_norm, tensors_data, tensors_color, tensors_index);
        }
        bar.addProgress(1);
        bar.SetPostfix("Saving node id " + std::to_string(i) + " / " + std::to_string(bfs_tree.size() - 1));
    }
    bar.Quit();

    std::cout << std::endl;

    std::cout << "=============================================================" << std::endl;
    std::cout << "NUMBER OF POINTS: " << num_points << std::endl;
    std::cout << "=============================================================" << std::endl;

    if (tensors_tex.size() > 0) torch::save(tensors_tex, checkpoint_octree_dir + "/total_octree_tex.pt");
    torch::save(tensors_pos, checkpoint_octree_dir + "/total_octree_pos.pt");
    torch::save(tensors_norm, checkpoint_octree_dir + "/total_octree_norm.pt");
    torch::save(tensors_data, checkpoint_octree_dir + "/total_octree_data.pt");
    torch::save(tensors_color, checkpoint_octree_dir + "/total_octree_color.pt");
    torch::save(tensors_index, checkpoint_octree_dir + "/total_octree_index.pt");

    if (path != "")
    {
        std::string point_count_file_path = path + "/" + std::to_string(num_points) + "_points.txt";
        std::cout << point_count_file_path << std::endl;
        std::ofstream point_count_file(point_count_file_path);
        if (point_count_file.is_open())
        {
            point_count_file << std::to_string(num_points) + " points\n";
            point_count_file.close();
        }
    }

    std::cout << std::endl;
}

template <typename... SaveToArgs>
void save_map_to_archive(const std::map<std::string, torch::Tensor>& tensor_map, SaveToArgs&&... args)
{
    torch::serialize::OutputArchive archive(std::make_shared<torch::jit::CompilationUnit>());
    for (const auto& x : tensor_map)
    {
        archive.write(x.first, x.second);
    }
    archive.save_to(std::forward<SaveToArgs>(args)...);
}

void Octree::save3_to_scene(const std::string& path)
{
    std::cout << "Saving Octree..." << std::endl;
    // save the structure of the octree in the scene directory as a json.
    json j(*this);
    std::string scene_dir = path;
    if (params)
    {
        scene_dir = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    }
    std::string octree_dir = scene_dir + "/octree";
    std::filesystem::create_directory(octree_dir);
    std::ofstream ot_scene(octree_dir + "/octree.json");
    ot_scene << j << std::endl;
    std::ofstream octree_version(octree_dir + "/v3");
    octree_version << "V3: Octree saved with tensor map." << std::endl;

    std::map<std::string, torch::Tensor> tensor_map;

    // if the scene has not yet been saved as an octree, save it as such
    if (std::filesystem::exists(octree_dir + "/total_octree.pt"))
    {
        std::cout << "!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!" << std::endl;
        std::cout << "WARNING!! total_octree already exists" << std::endl;
        std::cout << "!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!" << std::endl;
        std::cout << "moving to total_octree_old" << std::endl;
        std::cout << "!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!-!" << std::endl;
        std::filesystem::copy(octree_dir + "/total_octree.pt", octree_dir + "/total_octree_old.pt");
    }

    // ... but only if the points are in the original position and registered as untrainable.
    if (params && params->optimizer_params.fix_points)
    {
        for (int i = 0; i < bfs_tree.size(); ++i)
        {
            auto& node = bfs_tree[i].second;
            node->to(torch::kCPU);
            std::cout << "\rSaving node id " << i << " / " << (bfs_tree.size() - 1) << " ";
            node->save_untrainable_to_map(tensor_map);
        }
        std::cout << std::endl;
        save_map_to_archive(tensor_map, octree_dir + "/total_octree.pt");
    }
}

void Octree::save3(const std::string& path, bool only_trainable)
{
    std::cout << "Saving Octree..." << std::endl;
    // save the structure of the octree in the scene directory as a json.
    json j(*this);
    std::string scene_dir = path;
    if (params)
    {
        scene_dir = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    }
    std::string octree_dir = scene_dir + "/octree";
    std::filesystem::create_directory(octree_dir);
    std::ofstream ot_scene(octree_dir + "/octree.json");
    ot_scene << j << std::endl;
    std::ofstream octree_version(octree_dir + "/v3");
    octree_version << "V3: Octree saved with tensor map." << std::endl;

    std::map<std::string, torch::Tensor> tensor_map;

    // if the scene has not yet been saved as an octree, save it as such
    if (!std::filesystem::exists(octree_dir + "/total_octree.pt"))
    {
        // ... but only if the points are in the original position and registered as untrainable.
        if (params && params->optimizer_params.fix_points)
        {
            std::cout << "Saving octree v3 to scene as it hadn't been saved there before" << std::endl;
            for (int i = 0; i < bfs_tree.size(); ++i)
            {
                auto& node = bfs_tree[i].second;
                node->to(torch::kCPU);
                std::cout << "\rSaving node id " << i << " / " << (bfs_tree.size() - 1) << " ";
                node->save_untrainable_to_map(tensor_map);
            }
            std::cout << std::endl;
            save_map_to_archive(tensor_map, octree_dir + "/total_octree.pt");
        }
    }

    tensor_map.clear();
    torch::serialize::OutputArchive optimizer_master_archive;

    // save the nodes in the checkpoint dir
    std::string checkpoint_octree_dir = path + "/octree";
    // this should be correct but let's look at other issues first
    //    if (checkpoint_octree_dir == octree_dir)
    //    {
    //        return;
    //    }
    if (path == "")
    {
        checkpoint_octree_dir = octree_dir;
    }
    std::filesystem::create_directory(checkpoint_octree_dir);
    std::ofstream octree_version_checkpoint(checkpoint_octree_dir + "/v3");
    octree_version_checkpoint << "V3: Octree saved with tensor map." << std::endl;

    Saiga::ProgressBar bar(std::cout, "Saving nodes ", bfs_tree.size(), 30, false, 5000, "nodes");
    std::atomic_int num_points = 0;
    // #pragma omp parallel for
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        //        std::cout << "\rSaving node id " << i << " / " << (bfs_tree.size() - 1) << " ";
        auto& node = bfs_tree[i].second;

        if (!node->point_cloud_cuda)
        {
            num_points += node->point_cloud.points.size();
        }
        else
        {
            num_points += node->point_cloud_cuda->t_position.size(0);
        }
        if (!node->device.is_cpu())
        {
            node->to(torch::kCPU);
        }
        if (only_trainable)
        {
            node->save_trainable_to_map(tensor_map);
            node->save_optimizer_to_master_archive(optimizer_master_archive);
        }
        else
        {
            node->save_to_map(tensor_map);
        }
        bar.addProgress(1);
        bar.SetPostfix("Saving node id " + std::to_string(i) + " / " + std::to_string(bfs_tree.size() - 1));
    }
    bar.Quit();

    std::cout << std::endl;

    std::cout << "=============================================================" << std::endl;
    std::cout << "NUMBER OF POINTS: " << num_points << std::endl;
    std::cout << "=============================================================" << std::endl;

    std::cout << "Saving octree to disk. Path: " << checkpoint_octree_dir << "/total_octree.pt" << std::endl;
    save_map_to_archive(tensor_map, checkpoint_octree_dir + "/total_octree.pt");
    std::cout << "Saving optimizers to disk. Path: " << checkpoint_octree_dir << "/optimizers.pt" << std::endl;
    optimizer_master_archive.save_to(checkpoint_octree_dir + "/optimizers.pt");

    if (path != "")
    {
        std::string point_count_file_path = path + "/" + std::to_string(num_points) + "_points.txt";
        std::cout << point_count_file_path << std::endl;
        std::ofstream point_count_file(point_count_file_path);
        if (point_count_file.is_open())
        {
            point_count_file << std::to_string(num_points) + " points\n";
            point_count_file.close();
        }
    }

    std::cout << std::endl;
}

void Octree::load(const std::string& path)
{
    std::cout << "Loading Octree..." << std::endl;
    ScopedTimerPrintLine timer("Loading Octree");
    std::string scene_dir  = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    std::string octree_dir = scene_dir + "/octree";
    if (!std::filesystem::exists(octree_dir))
    {
        std::cerr << "The directory " << octree_dir << " does not exist!" << std::endl;
        throw std::runtime_error("The directory " + octree_dir + " does not exist!");
    }

    std::string checkpoint_octree_dir = path + "/octree";
    if (path == "")
    {
        checkpoint_octree_dir = octree_dir;
    }
    if (!std::filesystem::exists(checkpoint_octree_dir))
    {
        std::cerr << "The directory " << checkpoint_octree_dir << " does not exist!" << std::endl;
        throw std::runtime_error("The directory " + checkpoint_octree_dir + " does not exist!");
    }

    //    if (std::filesystem::exists(octree_dir + "/total_octree.pt") &&
    //        std::filesystem::exists(checkpoint_octree_dir + "/total_octree.pt"))
    //    {
    //        load3(path);
    //        return;
    //    }
    std::ifstream ot_scene(octree_dir + "/octree.json");
    json data = json::parse(ot_scene);
    data.at("max_levels").get_to(max_levels);
    data.at("max_points").get_to(max_points);
    auto bfs = data.at("bfs_tree");
    for (auto& node_pair : bfs)
    {
        int layer       = node_pair.at(0);
        auto node       = node_pair.at(1);
        spOctreeNode on = std::make_shared<OctreeNode>();
        from_json(node, on);
        bfs_tree.emplace_back(layer, on);
    }

    // set the children of the nodes
    int child_start_index = 1;
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        spOctreeNode& on = bfs_tree[i].second;
        for (int j = 0; j < on->child_count; ++j)
        {
            on->children.emplace_back(bfs_tree[child_start_index].second);
            child_start_index++;
        }
    }
    // load the data
    Saiga::ProgressBar bar(std::cout, "Loading nodes ", bfs_tree.size(), 30, false, 5000, "nodes");
    // #pragma omp parallel for
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        //        std::cout << "\rLoading node id " << i << " / " << (bfs_tree.size() - 1) << " ";
        spOctreeNode& on = bfs_tree[i].second;
        //        on->load(checkpoint_octree_dir);
        on->load_untrainable(octree_dir);
        on->load_trainable(checkpoint_octree_dir);
        on->load_optimizer(checkpoint_octree_dir);
        on->point_count_at_epoch.push_back({0, on->point_cloud_cuda->Size()});
        on->to(torch::kCPU);
        bar.addProgress(1);
        bar.SetPostfix("Loading node id " + std::to_string(i) + " / " + std::to_string(bfs_tree.size() - 1));
    }
    bar.Quit();
    std::cout << std::endl;
    root = bfs_tree[0].second;
}

void Octree::load3(const std::string& path)
{
    std::cout << "Loading Octree..." << std::endl;
    ScopedTimerPrintLine timer("Loading Octree");

    checkpoint_path        = path;
    std::string scene_dir  = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    std::string octree_dir = scene_dir + "/octree";
    if (!std::filesystem::exists(octree_dir))
    {
        std::cerr << "The directory " << octree_dir << " does not exist!" << std::endl;
        throw std::runtime_error("The directory " + octree_dir + " does not exist!");
    }

    std::string checkpoint_octree_dir = path + "/octree";
    if (path == "")
    {
        checkpoint_octree_dir = octree_dir;
    }
    if (!std::filesystem::exists(checkpoint_octree_dir))
    {
        std::cerr << "The directory " << checkpoint_octree_dir << " does not exist!" << std::endl;
        throw std::runtime_error("The directory " + checkpoint_octree_dir + " does not exist!");
    }

    std::cout << "\tLoading json..." << std::endl;
    std::ifstream ot_scene(octree_dir + "/octree.json");
    json data = json::parse(ot_scene);
    data.at("max_levels").get_to(max_levels);
    data.at("max_points").get_to(max_points);
    auto bfs = data.at("bfs_tree");
    for (auto& node_pair : bfs)
    {
        int layer       = node_pair.at(0);
        auto node       = node_pair.at(1);
        spOctreeNode on = std::make_shared<OctreeNode>();
        from_json(node, on);
        bfs_tree.emplace_back(layer, on);
    }

    // set the children of the nodes
    int child_start_index = 1;
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        spOctreeNode& on = bfs_tree[i].second;
        for (int j = 0; j < on->child_count; ++j)
        {
            on->children.emplace_back(bfs_tree[child_start_index].second);
            child_start_index++;
        }
    }

    // load the data
    std::cout << "\tOpening archives if they exist: scene octree... ";
    std::string total_octree_scene_dir = octree_dir + "/total_octree.pt";
    torch::serialize::InputArchive archive_scene_dir;
    bool scene_total_octree_exists = false;
    if (std::filesystem::exists(total_octree_scene_dir))
    {
        std::cout << "They did!" << std::endl;
        ScopedTimerPrintLine timer_archive("Loading Scene Octree");
        archive_scene_dir.load_from(total_octree_scene_dir);
        scene_total_octree_exists = true;
    }

    std::cout << std::endl << "\tOpening archives if they exist: checkpoint octree... ";
    std::string total_octree_checkpoint_dir = checkpoint_octree_dir + "/total_octree.pt";
    torch::serialize::InputArchive archive_checkpoint_dir;
    bool checkpoint_total_octree_exists = false;
    if (std::filesystem::exists(total_octree_checkpoint_dir))
    {
        std::cout << "They did!" << std::endl;
        ScopedTimerPrintLine timer_archive("Loading Checkpoint Octree");
        archive_checkpoint_dir.load_from(total_octree_checkpoint_dir);
        checkpoint_total_octree_exists = true;
    }
    std::cout << std::endl;

    //    std::cout << "\tOpening archives if they exist: checkpoint optimizer..." << std::endl;
    //    std::string total_optimizers_checkpoint_dir = checkpoint_octree_dir + "/optimizers.pt";
    //    torch::serialize::InputArchive optimizer_master_archive;
    //    bool optimizer_exists = false;
    //    if (std::filesystem::exists(total_optimizers_checkpoint_dir))
    //    {
    //        ScopedTimerPrintLine timer_archive("Loading Checkpoint Optimizers");
    //        optimizer_master_archive.load_from(total_optimizers_checkpoint_dir);
    //        optimizer_exists = true;
    //    }

    std::map<std::string, torch::Tensor> tensor_map_untrainable;
    std::map<std::string, torch::Tensor> tensor_map_trainable;

    //    torch::serialize::OutputArchive optimizer_master_archive_to_save;

    Saiga::ProgressBar bar(std::cout, "Loading nodes ", bfs_tree.size(), 30, false, 5000, "nodes");
    // #pragma omp parallel for
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        //        std::cout << "\rLoading node id " << i << " / " << (bfs_tree.size() - 1) << " ";
        spOctreeNode& on = bfs_tree[i].second;
        //        on->load(checkpoint_octree_dir);
        if (scene_total_octree_exists)
        {
            on->load_untrainable_from_map_archive(archive_scene_dir);
        }
        else
        {
            on->load_untrainable(octree_dir);
            if (params->optimizer_params.fix_points)
            {
                on->save_untrainable_to_map(tensor_map_untrainable);
            }
        }
        if (checkpoint_total_octree_exists)
        {
            on->load_trainable_from_map_archive(archive_checkpoint_dir);
        }
        else
        {
            on->load_trainable(checkpoint_octree_dir);
            on->save_trainable_to_map(tensor_map_trainable);
        }
        //        if (optimizer_exists)
        //        {
        //            on->load_optimizer_from_master_archive(optimizer_master_archive);
        //        }
        //        else
        //        {
        //            on->load_optimizer(checkpoint_octree_dir);
        //            on->save_optimizer_to_master_archive(optimizer_master_archive_to_save);
        //        }
        on->point_count_at_epoch.push_back({0, on->point_cloud_cuda->Size()});
        on->to(torch::kCPU);
        bar.addProgress(1);
        //        bar.SetPostfix("Loading node id " + std::to_string(i) + " / " + std::to_string(bfs_tree.size() - 1));
    }
    bar.Quit();
    std::cout << std::endl;

    if (checkpoint_octree_dir != octree_dir)
    {
        if (!scene_total_octree_exists && params->optimizer_params.fix_points)
        {
            std::cout << "Saving octree V3 to scene as it didn't exist already" << std::endl;
            save_map_to_archive(tensor_map_untrainable, octree_dir + "/total_octree.pt");
        }

        if (!checkpoint_total_octree_exists)
        {
            std::cout << "Saving octree V3 to checkpoint as it didn't exist already" << std::endl;
            save_map_to_archive(tensor_map_trainable, checkpoint_octree_dir + "/total_octree.pt");
        }

        //        if (!optimizer_exists)
        //        {
        //            std::cout << "Saving optimizer archive to checkpoint as it didn't exist already" << std::endl;
        //            optimizer_master_archive_to_save.save_to(checkpoint_octree_dir + "/optimizers.pt");
        //        }
    }


    root = bfs_tree[0].second;
}


void Octree::load_optimizers3()
{
    std::cout << "Loading Octree optimizers..." << std::endl;
    ScopedTimerPrintLine timer("Loading Octree optimizers");

    std::string path       = checkpoint_path;
    std::string scene_dir  = params->train_params.scene_base_dir + "/" + params->train_params.scene_names[0];
    std::string octree_dir = scene_dir + "/octree";
    if (!std::filesystem::exists(octree_dir))
    {
        std::cerr << "The directory " << octree_dir << " does not exist!" << std::endl;
        throw std::runtime_error("The directory " + octree_dir + " does not exist!");
    }

    std::string checkpoint_octree_dir = path + "/octree";
    if (path == "")
    {
        checkpoint_octree_dir = octree_dir;
    }
    if (!std::filesystem::exists(checkpoint_octree_dir))
    {
        std::cerr << "The directory " << checkpoint_octree_dir << " does not exist!" << std::endl;
        throw std::runtime_error("The directory " + checkpoint_octree_dir + " does not exist!");
    }

    std::cout << "\tOpening archives if they exist: checkpoint optimizer..." << std::endl;
    std::string total_optimizers_checkpoint_dir = checkpoint_octree_dir + "/optimizers.pt";
    torch::serialize::InputArchive optimizer_master_archive;
    bool optimizer_exists = false;
    if (std::filesystem::exists(total_optimizers_checkpoint_dir))
    {
        ScopedTimerPrintLine timer_archive("Loading Checkpoint Optimizers");
        optimizer_master_archive.load_from(total_optimizers_checkpoint_dir);
        optimizer_exists = true;
    }

    torch::serialize::OutputArchive optimizer_master_archive_to_save;

    Saiga::ProgressBar bar(std::cout, "Loading nodes ", bfs_tree.size(), 30, false, 5000, "nodes");
    // #pragma omp parallel for
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        spOctreeNode& on = bfs_tree[i].second;

        on->to(torch::kCPU);
        if (optimizer_exists)
        {
            on->load_optimizer_from_master_archive(optimizer_master_archive);
        }
        else
        {
            on->load_optimizer(checkpoint_octree_dir);
            on->save_optimizer_to_master_archive(optimizer_master_archive_to_save);
        }
        bar.addProgress(1);
    }
    bar.Quit();
    std::cout << std::endl;

    if (checkpoint_octree_dir != octree_dir)
    {
        if (!optimizer_exists)
        {
            std::cout << "Saving optimizer archive to checkpoint as it didn't exist already" << std::endl;
            optimizer_master_archive_to_save.save_to(checkpoint_octree_dir + "/optimizers.pt");
        }
    }

    has_loaded_optimizers = true;
}

int Octree::count_num_points()
{
    int num_points = 0;
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        //        std::cout << "\rLoading node id " << i << " / " << (bfs_tree.size() - 1) << " ";
        spOctreeNode& on = bfs_tree[i].second;
        num_points += on->point_cloud_cuda->t_position.size(0);
    }
    return num_points;
}

void to_json(json& j, const OctreeNode& on)
{
    j["node_file"]   = on.node_file;
    j["min"]         = {on.min.x(), on.min.y(), on.min.z()};
    j["max"]         = {on.max.x(), on.max.y(), on.max.z()};
    j["is_leaf"]     = on.is_leaf;
    j["point_count"] = on.point_count;
    j["child_count"] = on.child_count;
}

void to_json(json& j, const std::shared_ptr<OctreeNode>& on)
{
    j = json(*on);
}

void to_json(json& j, const Octree& ot)
{
    j["bfs_tree"]   = json(ot.bfs_tree);
    j["max_levels"] = ot.max_levels;
    j["max_points"] = ot.max_points;
}


void from_json(json& j, Octree& ot) {}

void from_json(json& j, OctreeNode& on)
{
    j.at("node_file").get_to(on.node_file);
    json j_min = j.at("min");
    on.min     = vec3(j_min.at(0), j_min.at(1), j_min.at(2));
    json j_max = j.at("max");
    on.max     = vec3(j_max.at(0), j_max.at(1), j_max.at(2));
    j.at("is_leaf").get_to(on.is_leaf);
    j.at("point_count").get_to(on.point_count);
    j.at("child_count").get_to(on.child_count);
}

void from_json(json& j, std::shared_ptr<OctreeNode>& on)
{
    from_json(j, *on);
}

OctreeCuda Octree::to_cuda()
{
    return OctreeCuda(*this);
}

void Octree::to(torch::Device device, bool non_blocking)
{
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        auto& node = bfs_tree[i].second;
        node->to(device, non_blocking);
    }
}

void Octree::update_lr(double factor, double total_factor)
{
    for (int i = 0; i < bfs_tree.size(); ++i)
    {
        auto on = bfs_tree[i].second;
        on->update_lr(factor, total_factor);
    }
}

OctreeCuda::OctreeCuda(const Octree& ot) : layers(ot.max_levels)
{
    std::vector<std::pair<int, spOctreeNode>> ov;
    std::vector<int> parent_index;
    std::vector<OctreeNodeCuda> hv_nodes;
    h_nodes_in_layer    = std::vector<int>(layers);
    h_layer_start_index = std::vector<int>(layers);

    // add the nodes to the vector in a BFS fashion.
    ov.emplace_back(0, ot.root);
    parent_index.push_back(-1);
    int current_layer = -1;
    for (int bfs_index = 0; bfs_index < ov.size(); bfs_index++)
    {
        int l           = ov[bfs_index].first;
        spOctreeNode on = ov[bfs_index].second;
        hv_nodes.emplace_back(on);
        hv_nodes[hv_nodes.size() - 1].parent = parent_index[bfs_index];
        for (int c = 0; c < on->child_count; c++)
        {
            hv_nodes[hv_nodes.size() - 1].children[c] = ov.size();
            ov.emplace_back(l + 1, on->children[c]);
            parent_index.push_back(bfs_index);
        }
        h_nodes_in_layer[l]++;
        if (l != current_layer)
        {
            h_layer_start_index[l] = bfs_index;
            current_layer          = l;
        }
    }
    num_nodes = hv_nodes.size();

    dv_layer_start_index = thrust::device_vector<int>(h_layer_start_index);
    d_layer_start_index  = ArrayView<int>(dv_layer_start_index);
    dv_nodes_in_layer    = thrust::device_vector<int>(h_nodes_in_layer);
    d_nodes_in_layer     = ArrayView<int>(dv_nodes_in_layer);



    //    dv_nodes = std::make_shared<thrust::device_vector<OctreeNodeCuda>>(hv_nodes);
    //    d_nodes  = ArrayView<OctreeNodeCuda>(*dv_nodes);

    size_t nodes_size    = hv_nodes.size() * sizeof(OctreeNodeCuda);
    OctreeNodeCuda* oncs = nullptr;
    //        dv_nodes = thrust::device_vector<OctreeNodeCuda>(hv_nodes);
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    CHECK_CUDA_ERROR(cudaMalloc((void**)&oncs, nodes_size));
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    CHECK_CUDA_ERROR(cudaMemcpy(oncs, hv_nodes.data(), nodes_size, cudaMemcpyHostToDevice));
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    d_nodes = ArrayView<OctreeNodeCuda>(oncs, hv_nodes.size());
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());

    hv_visible_particle_counts = std::vector<int>(hv_nodes.size());
    dv_visible_particle_counts = thrust::device_vector<int>(hv_nodes.size());

    dv_start_address = thrust::device_vector<int>(hv_nodes.size() + 1, 0);

    dv_screen_sizes     = thrust::device_vector<float>(hv_nodes.size(), 0);
    dv_node_ids_to_sort = thrust::device_vector<int>(hv_nodes.size(), 0);


    // TODO: this is not needed right now and not for training but it might accelerate the viewer
    //    max_point_count = 6e7;
    //    npcc_storage    = NeuralPointCloudCuda(max_point_count);
    //    if (ot.params->train_params.texture_color_init)
    //    {
    //        std::cout << "Using point color as texture" << std::endl;
    //        texture_storage = NeuralPointTexture(3, max_point_count, false, false, true);
    //    }
    //    else
    //    {
    //        texture_storage = NeuralPointTexture(4, max_point_count, false, false, true);
    //    }
    //    texture_storage->texture = texture_storage->texture.to(torch::kCUDA);
}

OctreeCuda::OctreeCuda(const std::shared_ptr<Octree>& ot) : OctreeCuda(*ot) {}

struct visibility_scan_struct
{
    HD int operator()(const int& count, const OctreeNodeCuda& on2)
    {
        return count + (on2.is_visible ? on2.point_cloud.n : 0);
    }
    HD int operator()(const OctreeNodeCuda& on1, const OctreeNodeCuda& on2)
    {
        return (on1.is_visible ? on1.point_cloud.n : 0) + (on2.is_visible ? on2.point_cloud.n : 0);
    }
    HD int operator()(const OctreeNodeCuda& on2, const int& count)
    {
        return count + (on2.is_visible ? on2.point_cloud.n : 0);
    }

    // I overwrote the 'operator int' for OctreeNode, so I can use it in the exclusive scan... dirty, but it should work
    HD int operator()(const int& c1, const int& c2) { return c1 + c2; }
} visibility_scan;


__global__ void copy_visible_child_kernel(OctreeNodeCuda on, const int start, DevicePointCloud points,
                                          StaticDeviceTensor<float, 2> in_texture)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= on.point_cloud.n) return;
    //        vec3 position;
    //        vec3 normal;
    //        float drop_out_radius;
    //        thrust::tie(position, normal, drop_out_radius) = on.point_cloud.GetPoint(i);
    points.position[start + id] = on.point_cloud.position[id];
    //                        printf("pos = (%.4f, %.4f, %.4f, %.4f) , (%d,%d,%d,%d)\n", position.x(), position.y(),
    //                        position.z(),
    //                               drop_out_radius, points.position[start + i].x, points.position[start + i].y,
    //                               points.position[start + i].z, points.position[start + i].w);
    points.normal[start + id] = on.point_cloud.normal[id];
    // use (start + i) as index because that is used to access the texture and the right texture colors should
    // be at the index location as the point (start + 1)
    points.index[start + id] = start + id;
    for (int c = 0; c < in_texture.sizes[0]; ++c)
    {
        in_texture(c, start + id) = on.texture(c, id);  // NOTE: this might be slow and there could be a
                                                        // torch function that does this faster
    }
}

__global__ void copy_visible_kernel_individual(int index, ArrayView<OctreeNodeCuda> nodes, ArrayView<int> start_address,
                                               DevicePointCloud points, StaticDeviceTensor<float, 2> in_texture)
{
    OctreeNodeCuda& on = nodes[index];
    int start          = start_address[index];

    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= on.point_cloud.n || start + id >= points.n) return;

    points.position[start + id] = on.point_cloud.position[id];
    points.normal[start + id]   = on.point_cloud.normal[id];
    points.index[start + id]    = start + id;  // use (start + i) as index because that is used to access the texture
                                               // and the right texture colors should be at the index location as the
                                               // point (start + 1)

    //         vec3 position;
    //         vec3 normal;
    //         float drop_out_radius;
    //         thrust::tie(position, normal, drop_out_radius) = on.point_cloud.GetPoint(i);
    //                         printf("pos = (%.4f, %.4f, %.4f, %.4f) , (%d,%d,%d,%d)\n", position.x(), position.y(),
    //                         position.z(),
    //                                drop_out_radius, points.position[start + i].x, points.position[start + i].y,
    //                                points.position[start + i].z, points.position[start + i].w);

    for (int c = 0; c < in_texture.sizes[0]; ++c)
    {
        in_texture(c, start + id) = on.texture(c, id);  // NOTE: this might be slow and there could be a
                                                        // torch function that does this faster
    }
}

__global__ void copy_visible_kernel(ArrayView<OctreeNodeCuda> nodes, ArrayView<int> start_address,
                                    DevicePointCloud points, StaticDeviceTensor<float, 2> in_texture)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nodes.size()) return;

    OctreeNodeCuda& on = nodes[id];
    if (on.is_visible)
    {
        int start = start_address[id];
        //        printf("start_address[%d] = %d \t end = %d\n", id, start, start + on.point_cloud.n);
        //        printf("on: min = (%f, %f, %f), max = (%f, %f, %f), n = %d, points = %p", on.min.x(), on.min.y(),
        //        on.min.z(),
        //               on.max.x(), on.max.y(), on.max.z(), on.point_cloud.n, on.point_cloud.position);
        int c = iDivUp(on.point_cloud.n, 256);
        //        copy_visible_child_kernel<<<c, 256>>>(on, start, points, in_texture);

        for (int i = 0; i < on.point_cloud.n; ++i)
        {
            //            vec3 position;
            //            vec3 normal;
            //            float drop_out_radius;
            //            thrust::tie(position, normal, drop_out_radius) = on.point_cloud.GetPoint(i);

            points.position[start + i] = on.point_cloud.position[i];
            //                        printf("pos = (%.4f, %.4f, %.4f, %.4f) , (%d,%d,%d,%d)\n", position.x(),
            //                        position.y(), position.z(),
            //                               drop_out_radius, points.position[start + i].x, points.position[start +
            //                               i].y, points.position[start + i].z, points.position[start + i].w);
            points.normal[start + i] = on.point_cloud.normal[i];
            // use (start + i) as index because that is used to access the texture and the right texture colors should
            // be at the index location as the point (start + 1)
            points.index[start + i] = start + i;
            for (int c = 0; c < in_texture.sizes[0]; ++c)
            {
                in_texture(c, start + i) = on.texture(c, i);  // NOTE: this might be slow and there could be a
                                                              // torch function that does this faster
            }
        }
    }
}

__global__ void check_index_equal_index_sanity_check(DevicePointCloud points, StaticDeviceTensor<float, 2> in_texture)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= points.n) return;
    int texture_index = points.GetIndex(id);
    CUDA_KERNEL_ASSERT(texture_index >= 0);
    CUDA_KERNEL_ASSERT(id < in_texture.sizes[1]);
    CUDA_KERNEL_ASSERT(texture_index == id);
    CUDA_KERNEL_ASSERT(texture_index < in_texture.sizes[1]);
}

struct node_to_point_count
{
    HD int operator()(const OctreeNodeCuda& on) { return on.is_visible ? on.point_cloud.n : 0; }
} n2pc;

void OctreeCuda::getVisibleParticleCounts()
{
    thrust::transform(d_nodes.begin(), d_nodes.end(), dv_visible_particle_counts.begin(), n2pc);
    thrust::copy(dv_visible_particle_counts.begin(), dv_visible_particle_counts.end(),
                 hv_visible_particle_counts.begin());

    thrust::inclusive_scan(thrust::device, dv_visible_particle_counts.begin(), dv_visible_particle_counts.end(),
                           dv_start_address.begin() + 1, visibility_scan);
    visible_num_particles = 0;
    thrust::copy(&dv_start_address.back(), (&dv_start_address.back()) + 1, &visible_num_particles);
}

void OctreeCuda::getVisibleParticleCountsTimed(NeuralRenderInfo* info)
{
    SAIGA_OPTIONAL_TIME_MEASURE("getVisibleParticleCountsTimed", info->timer_system);
    getVisibleParticleCounts();
}

std::pair<NeuralPointCloudCuda, NeuralPointTexture> OctreeCuda::createTensorsFromVisible()
{
    getVisibleParticleCounts();

    thrust::inclusive_scan(thrust::device, dv_visible_particle_counts.begin(), dv_visible_particle_counts.end(),
                           dv_start_address.begin() + 1, visibility_scan);
    visible_num_particles = 0;
    thrust::copy(&dv_start_address.back(), (&dv_start_address.back()) + 1, &visible_num_particles);



    /*
    torch::Tensor position =
        torch::empty({visible_num_particles, 4}, torch::TensorOptions()
                                                     .device(torch::kCUDA)
                                                     .memory_format(torch::MemoryFormat::Contiguous)
                                                     .dtype(torch::kFloat32));
    torch::Tensor normal  = torch::empty({visible_num_particles, 1}, torch::TensorOptions()
                                                                         .device(torch::kCUDA)
                                                                         .memory_format(torch::MemoryFormat::Contiguous)
                                                                         .dtype(torch::kInt32));
    torch::Tensor index   = torch::empty({visible_num_particles, 1}, torch::TensorOptions()
                                                                         .device(torch::kCUDA)
                                                                         .memory_format(torch::MemoryFormat::Contiguous)
                                                                         .dtype(torch::kInt32));
    torch::Tensor texture = torch::empty({visible_num_particles, 4}, torch::TensorOptions()
                                                                         .device(torch::kCUDA)
                                                                         .memory_format(torch::MemoryFormat::Contiguous)
                                                                         .dtype(torch::kFloat32));
     */
    //    NeuralPointCloudCuda npc(visible_num_particles);
    NeuralPointTexture texture = NeuralPointTexture();
    texture->texture           = texture_storage->texture.slice(1, 0, visible_num_particles);

    NeuralPointCloudCuda npc = NeuralPointCloudCuda();
    npc->t_position          = npcc_storage->t_position.slice(0, 0, visible_num_particles);
    npc->t_normal            = npcc_storage->t_normal.slice(0, 0, visible_num_particles);
    npc->t_index             = npcc_storage->t_index.slice(0, 0, visible_num_particles);

    //        int c = iDivUp(d_nodes.size(), default_block_size);
    //        copy_visible_kernel<<<c, default_block_size>>>(d_nodes, dv_start_address, npc, texture->texture);
    for (int i = 0; i < d_nodes.size(); ++i)
    {
        if (hv_visible_particle_counts[i] != 0)
        {
            int c_individual = iDivUp(hv_visible_particle_counts[i], default_block_size);
            copy_visible_kernel_individual<<<c_individual, default_block_size>>>(i, d_nodes, dv_start_address, npc,
                                                                                 texture->texture);
        }
    }

    //    PrintTensorInfo(npc->t_position);
    //    PrintTensorInfo(texture->texture);
    int c_sanity = iDivUp(visible_num_particles, default_block_size);
    check_index_equal_index_sanity_check<<<c_sanity, default_block_size>>>(npc, texture->texture);
    CUDA_SYNC_CHECK_ERROR();
    CHECK_CUDA_ERROR(cudaGetLastError());
    return std::make_pair(npc, texture);
}

__global__ void check_device_point_cloud_kernel(DevicePointCloud pc)
{
    uint id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id > pc.n) return;
    vec3 position;
    vec3 normal;
    float drop_out_radius;
    thrust::tie(position, normal, drop_out_radius) = pc.GetPoint(id);
    //    printf("pos = (%.4f, %.4f, %.4f, %.4f) , (%d,%d,%d,%d)\n", position.x(), position.y(), position.z(),
    //           drop_out_radius, pc.position[id].x, pc.position[id].y,
    //           pc.position[id].z, pc.position[id].w);
    printf("on: n = %d, points = %p\n", pc.n, pc.position);
}
void OctreeNodeCuda::check_device_point_cloud()
{
    int c = iDivUp(point_cloud.n, default_block_size);
    check_device_point_cloud_kernel<<<c, default_block_size>>>(point_cloud);
}

/*
\begin{table}[]
\begin{tabular}{lccc}
                \textbf{Scene} & \textbf{Method} & \textbf{LPIPS} & \textbf{PSNR} & \textbf{SSIM} \\
                \hline
                \multirow{7}{*}{09c1414f1b} & 3DGS              & 0.220          & \textbf{32.37} & 0.942          \\
                                            & Hier3DGS\_C (t=0) & 0.223          & 31.67          & \textbf{0.946} \\
                                            & Hier3DGS\_C (t=9) & 0.250          & 30.89          & 0.931          \\
                                            & Hier3DGS\_L (t=0) & \textbf{0.218} & 31.63          & 0.942          \\
                                            & Hier3DGS\_L (t=9) & 0.247          & 30.78          & 0.926          \\
                                            & ADOP              & 0.227          & 27.85          & 0.905          \\
                                            & NePo              & 0.225          & 29.72          & 0.918 \\ \hline
                \multirow{7}{*}{21d970d8de} & 3DGS              & \textbf{0.239} & \textbf{27.19} & \textbf{0.901} \\
                                            & Hier3DGS\_C (t=0) & 0.259          & 25.85          & 0.893          \\
                                            & Hier3DGS\_C (t=9) & 0.267          & 25.77          & 0.891          \\
                                            & Hier3DGS\_L (t=0) & 0.241          & 27.19          & 0.899          \\
                                            & Hier3DGS\_L (t=9) & 0.255          & 27.05          & 0.897          \\
                                            & ADOP              & 0.244          & 25.21          & 0.877          \\
                                            & NePo              & 0.247          & 24.85          & 0.875 \\ \hline
                \multirow{7}{*}{6115eddb86} & 3DGS              & \textbf{0.237} & 32.03          & 0.955          \\
                                            & Hier3DGS\_C (t=0) & 0.253          & 32.35          & 0.953          \\
                                            & Hier3DGS\_C (t=9) & 0.262          & 32.00          & 0.949          \\
                                            & Hier3DGS\_L (t=0) & 0.247          & \textbf{32.74} & \textbf{0.962} \\
                                            & Hier3DGS\_L (t=9) & 0.258          & 32.29          & 0.958          \\
                                            & ADOP              & 0.248          & 27.53          & 0.939          \\
                                            & NePo              & 0.247          & 27.60          & 0.940 \\ \hline
                \multirow{7}{*}{9071e139d9} & 3DGS              & \textbf{0.173} & \textbf{33.89} & \textbf{0.961} \\
                                            & Hier3DGS\_C (t=0) & 0.194          & 31.65          & 0.956          \\
                                            & Hier3DGS\_C (t=9) & 0.207          & 31.18          & 0.951          \\
                                            & Hier3DGS\_L (t=0) & 0.183          & 32.51          & 0.959          \\
                                            & Hier3DGS\_L (t=9) & 0.201          & 31.91          & 0.953          \\
                                            & ADOP              & 0.219          & 27.11          & 0.929          \\
                                            & NePo              & 0.207          & 27.79          & 0.935 \\ \hline
                \multirow{7}{*}{578511c8a9} & 3DGS              & \textbf{0.203} & \textbf{30.68} & \textbf{0.945} \\
                                            & Hier3DGS\_C (t=0) & 0.244          & 25.48          & 0.933          \\
                                            & Hier3DGS\_C (t=9) & 0.258          & 25.31          & 0.928          \\
                                            & Hier3DGS\_L (t=0) & 0.223          & 28.60          & 0.941          \\
                                            & Hier3DGS\_L (t=9) & 0.244          & 28.23          & 0.933          \\
                                            & ADOP              & 0.223          & 25.52          & 0.907          \\
                                            & NePo              & 0.215          & 26.83          & 0.916 \\ \hline
                \multirow{7}{*}{5942004064} & 3DGS              & \textbf{0.206} & \textbf{33.75} & \textbf{0.963} \\
                                            & Hier3DGS\_C (t=0) & 0.222          & 30.75          & 0.958          \\
                                            & Hier3DGS\_C (t=9) & 0.235          & 30.40          & 0.952          \\
                                            & Hier3DGS\_L (t=0) & 0.215          & 31.22          & 0.961          \\
                                            & Hier3DGS\_L (t=9) & 0.231          & 30.70          & 0.954          \\
                                            & ADOP              & 0.240          & 25.94          & 0.910          \\
                                            & NePo              & 0.230          & 26.60          & 0.916 \\ \hline
                \multirow{7}{*}{a8bf42d646} & 3DGS              & \textbf{0.205} & \textbf{30.76} & \textbf{0.933} \\
                                            & Hier3DGS\_C (t=0) & 0.230          & 26.35          & 0.917          \\
                                            & Hier3DGS\_C (t=9) & 0.253          & 26.18          & 0.908          \\
                                            & Hier3DGS\_L (t=0) & 0.214          & 27.41          & 0.924          \\
                                            & Hier3DGS\_L (t=9) & 0.240          & 27.16          & 0.914          \\
                                            & ADOP              & 0.254          & 23.72          & 0.863          \\
                                            & NePo              & 0.247          & 24.07          & 0.871 \\ \hline
                \multirow{7}{*}{a24f64f7fb} & 3DGS              & \textbf{0.186} & \textbf{35.56} & \textbf{0.971} \\
                                            & Hier3DGS\_C (t=0) & 0.235          & 29.12          & 0.960          \\
                                            & Hier3DGS\_C (t=9) & 0.249          & 29.28          & 0.956          \\
                                            & Hier3DGS\_L (t=0) & 0.220          & 31.50          & 0.967          \\
                                            & Hier3DGS\_L (t=9) & 0.236          & 30.90          & 0.961          \\
                                            & ADOP              & 0.213          & 27.19          & 0.943          \\
                                            & NePo              & 0.194          & 28.95          & 0.946 \\ \hline
                \multirow{7}{*}{c4c04e6d6c} & 3DGS              & 0.229          & \textbf{31.96} & 0.950          \\
                                            & Hier3DGS\_C (t=0) & 0.227          & 30.39          & 0.951          \\
                                            & Hier3DGS\_C (t=9) & 0.233          & 30.23          & 0.948          \\
                                            & Hier3DGS\_L (t=0) & \textbf{0.209} & 31.74          & \textbf{0.956} \\
                                            & Hier3DGS\_L (t=9) & 0.218          & 31.49          & 0.953          \\
                                            & ADOP              & 0.252          & 27.54          & 0.930          \\
                                            & NePo              & 0.249          & 27.78          & 0.929 \\ \hline
                \multirow{7}{*}{fb5a96b1a2} & 3DGS              & \textbf{0.245} & 29.70          & 0.933          \\
                                            & Hier3DGS\_C (t=0) & 0.247          & \textbf{31.29} & \textbf{0.938} \\
                                            & Hier3DGS\_C (t=9) & 0.253          & 31.20          & 0.934          \\
                                            & Hier3DGS\_L (t=0) & 0.248          & 29.96          & 0.933          \\
                                            & Hier3DGS\_L (t=9) & 0.256          & 29.68          & 0.928          \\
                                            & ADOP              & 0.255          & 28.21          & 0.910          \\
                                            & NePo              & 0.247          & 28.53          & 0.912
                \end{tabular}
\end{table}
 */