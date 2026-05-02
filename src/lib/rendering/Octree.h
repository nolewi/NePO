/**
* Copyright (c) 2026 Noah Lewis
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */
#pragma once
#include "saiga/core/math/math.h"
#include "saiga/core/sophus/Sophus.h"
#include "saiga/cuda/cuda.h"
#include "saiga/cuda/thrust_helper.h"
#include "saiga/normal_packing.h"
#include "saiga/vision/torch/CudaHelper.h"
#include "saiga/vision/torch/TorchHelper.h"

#include "json.hpp"
using json = nlohmann::json;

class Octree;
struct OctreeCuda;

#include "PointRenderer.h"
#include "config.h"
#include "data/SceneData.h"
#include "models/MyAdam.h"
#include "rendering/NeuralPointCloudCuda.h"

#include <torch/torch.h>
#include <thrust/pair.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include "cuda_fp16.h"


class HD OctreeNode
{
   public:
    bool is_leaf         = true;
    bool is_loaded       = false;
    int point_count      = 0;  // point count over entire branch so all children are included
    int child_count      = 0;
    float avg_point_dist = 0;
    std::vector<std::pair<int, int>> point_count_at_epoch;
    std::vector<std::shared_ptr<OctreeNode>> children;
    vec3 min = vec3(0, 0, 0);
    vec3 max = vec3(0, 0, 0);
    //    std::vector<uint64_t> point_indices;
    std::string node_file;
    NeuralPointCloud point_cloud;
    NeuralPointCloudCuda point_cloud_cuda       = nullptr;
    NeuralPointTexture texture                  = nullptr;
    std::shared_ptr<torch::optim::MyAdam> optim = nullptr;
    torch::Tensor gradient_sum;
    torch::Device device = torch::kCPU;

    static std::shared_ptr<CombinedParams> params;

   public:
    OctreeNode();
    OctreeNode(const vec3& min, const vec3& max) : min(min), max(max) {}
    OctreeNode(OctreeNode o000, OctreeNode o001, OctreeNode o010, OctreeNode o011, OctreeNode o100, OctreeNode o101,
               OctreeNode o110, OctreeNode o111, bool as_parent);
    OctreeNode(std::shared_ptr<OctreeNode> o000, std::shared_ptr<OctreeNode> o001, std::shared_ptr<OctreeNode> o010,
               std::shared_ptr<OctreeNode> o011, std::shared_ptr<OctreeNode> o100, std::shared_ptr<OctreeNode> o101,
               std::shared_ptr<OctreeNode> o110, std::shared_ptr<OctreeNode> o111, bool as_parent);
    void insert_child(std::shared_ptr<OctreeNode> o);
    void insert_child(const OctreeNode& o);
    void insert_child(int x, int y, int z, std::shared_ptr<OctreeNode> o);
    void insert_child(int x, int y, int z, OctreeNode& o);
    void split();
    void insert_point(const vec3& position, const int& i);
    void insert_normal(const vec3& normal);
    void insert_color(const vec4& color);
    void insert_data(const vec4& data);
    vec3 getPosition() const;
    vec3 cornerPoint(int i) const;
    bool contains(const vec3& p) const;
    thrust::pair<vec3, float> BoundingSphere() const;

    void init_texture(int num_channels, bool random_init = false, bool log_texture = false, bool empty = false);
    void init_texture();
    void set_texture_from(NeuralPointTexture& tex);

    void align_index_to_id();

    void save(const std::string& path);
    void load(const std::string& path);
    void save_to_vectors(std::vector<torch::Tensor>& tensors_tex, std::vector<torch::Tensor>& tensors_pos,
                         std::vector<torch::Tensor>& tensors_norm, std::vector<torch::Tensor>& tensors_data,
                         std::vector<torch::Tensor>& tensors_color, std::vector<torch::Tensor>& tensors_index);
    void load_from_vectors_archive(torch::serialize::InputArchive& input_archive);
    void save_to_map(std::map<std::string, torch::Tensor>& tensors_map);
    void load_from_map_archive(torch::serialize::InputArchive& input_archive);
    // TODO: split up save into saving the trainable members (position and texture) and the untrainable members (normal,
    //  index, color, data). And maybe an extra function to save the position because that is needed when initially
    //  converting to octree.
    //  Do the same with loading.
    void save_untrainable(const std::string& path);
    void save_trainable(const std::string& path);
    void load_untrainable(const std::string& path);
    void load_trainable(const std::string& path);

    void save_untrainable_to_vectors(std::vector<torch::Tensor>& tensors_tex, std::vector<torch::Tensor>& tensors_pos,
                                     std::vector<torch::Tensor>& tensors_norm, std::vector<torch::Tensor>& tensors_data,
                                     std::vector<torch::Tensor>& tensors_color,
                                     std::vector<torch::Tensor>& tensors_index);
    void save_trainable_to_vectors(std::vector<torch::Tensor>& tensors_tex, std::vector<torch::Tensor>& tensors_pos,
                                   std::vector<torch::Tensor>& tensors_norm, std::vector<torch::Tensor>& tensors_data,
                                   std::vector<torch::Tensor>& tensors_color,
                                   std::vector<torch::Tensor>& tensors_index);
    void load_untrainable_from_vector_archive(torch::serialize::InputArchive& input_archive);
    void load_trainable_from_vector_archive(torch::serialize::InputArchive& input_archive);

    void save_untrainable_to_map(std::map<std::string, torch::Tensor>& tensors_map);
    void save_trainable_to_map(std::map<std::string, torch::Tensor>& tensors_map);
    void load_untrainable_from_map_archive(torch::serialize::InputArchive& input_archive);
    void load_trainable_from_map_archive(torch::serialize::InputArchive& input_archive);

    void save_optimizer(const std::string& path);
    void load_optimizer(const std::string& path);

    void save_optimizer_to_master_archive(torch::serialize::OutputArchive& master_archive);
    void load_optimizer_from_master_archive(torch::serialize::InputArchive& master_archive);
    void load();
    void free();
    void save_and_free(const std::string& path);
    void save_and_free();

    void update_lr(double factor, double total_factor);
    std::shared_ptr<torch::optim::MyAdam> optimizer();
    std::shared_ptr<torch::optim::MyAdam> optimizer3();

    void to(torch::Device new_device, bool non_blocking = false)
    {
        device = new_device;
        if (texture)
        {
            texture->to(new_device, non_blocking);
        }
        else
        {
            std::cerr << "We did not have a texture?? for node " << node_file << std::endl;
        }

        if (optim)
        {
            optim->to(new_device, non_blocking);
        }
        if (point_cloud_cuda)
        {
            point_cloud_cuda->to(new_device, non_blocking);
        }
        if (gradient_sum.defined())
        {
            gradient_sum = gradient_sum.to(new_device, non_blocking);
        }
    }

    OctreeNode* operator()()
    {
        load();
        return this;
    }
};


class Octree
{
   public:
    int max_levels = 5;      // 9
    int max_points = 10000;  // 10k
    std::string checkpoint_path;
    bool has_loaded_optimizers = false;

    std::shared_ptr<OctreeNode> root;
    std::vector<std::pair<int, std::shared_ptr<OctreeNode>>> bfs_tree;
    std::shared_ptr<CombinedParams> params;

    Octree() = default;
    Octree(std::shared_ptr<CombinedParams> params) : params(params) { OctreeNode::params = params; }
    Octree(const Saiga::UnifiedMesh& model, int max_levels, int max_points, std::shared_ptr<CombinedParams> params,
           NeuralPointTexture texture);

    OctreeCuda to_cuda();
    void to(torch::Device device, bool non_blocking = false);
    SAIGA_CORE_API friend std::ostream& operator<<(std::ostream& os, const Octree& ot);
    SAIGA_CORE_API friend std::ostream& operator<<(std::ostream& os, const std::shared_ptr<Octree>& ot);

    void init_texture();
    void init_texture(int num_channels = 4, bool random_init = false, bool log_texture = false, bool empty = true);
    void set_texture_from(NeuralPointTexture& tex);

    void align_index_to_id();

    void save(const std::string& path, bool only_trainable = false);
    void load(const std::string& path);
    // save and load from vectors archive
    void save2(const std::string& path, bool only_trainable = false);
    void load2(const std::string& path);
    // save and load from map archive
    void save3_to_scene(const std::string& path);
    void save3(const std::string& path, bool only_trainable = false);
    void load3(const std::string& path);
    void load_optimizers3();

    int count_num_points();

    void update_lr(double factor, double total_factor);
};

void to_json(json& j, const Octree& ot);
void to_json(json& j, const OctreeNode& on);
void to_json(json& j, const std::shared_ptr<OctreeNode>& on);

void from_json(json& j, Octree& ot);
void from_json(json& j, OctreeNode& on);
void from_json(json& j, std::shared_ptr<OctreeNode>& on);

// struct to be used in a linear array [0, 1,1,1,1, 2,2,2,2, 2,2,2,2, 2,2,2,2, 2,2,2,2, ...]
struct SAIGA_ALIGN(16) OctreeNodeCuda
{
    bool is_leaf            = true;
    int subtree_point_count = 0;  // point count over entire branch so all children are included
    int child_count         = 0;
    int parent              = -1;                                // index of parent node
    int children[8]         = {-1, -1, -1, -1, -1, -1, -1, -1};  // space for the child indices in the array
    vec3 min                = vec3(0, 0, 0);
    vec3 max                = vec3(0, 0, 0);

    bool is_visible              = false;
    float screen_size            = 0;
    bool point_cloud_loaded      = false;
    DevicePointCloud point_cloud = DevicePointCloud();
    StaticDeviceTensor<float, 2> texture;

    OctreeNodeCuda() = default;
    OctreeNodeCuda(OctreeNode& on)
    {
        is_leaf             = on.is_leaf;
        subtree_point_count = on.point_count;
        child_count         = on.child_count;

        min = on.min;
        max = on.max;

        bool node_was_cuda = true;
        if (!on.device.is_cuda())
        {
            node_was_cuda = false;
            on.to(torch::kCUDA);
        }

        if (!on.point_cloud_cuda)
        {
            on.point_cloud_cuda = NeuralPointCloudCuda(on.point_cloud);
            //            PrintTensorInfo(on.point_cloud_cuda->t_position);
        }
        if (on.params && on.params->optimizer_params.fix_points)
        {
            on.point_cloud_cuda->t_position.set_requires_grad(false);
        }
        point_cloud = DevicePointCloud(on.point_cloud_cuda);
        //        check_device_point_cloud(); //0x7ffe199af800 //0x7ffe199af800
        // TODO: texture needs to be initialized when loading the octree the first time from the scene directory.
        if (!on.texture->texture.is_cuda())
        {
            on.texture->to(torch::kCUDA);
        }
        texture = on.texture->texture;
        if (!node_was_cuda)
        {
            on.to(torch::kCPU);
        }
    }

    OctreeNodeCuda(std::shared_ptr<OctreeNode> on) : OctreeNodeCuda(*on) {}

    void check_device_point_cloud();
    HD inline vec3 cornerPoint(int cornerIndex) const
    {
        //        SAIGA_ASSERT(0 <= cornerIndex && cornerIndex <= 7);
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

    HD vec3 getPosition() const { return 0.5f * (min + max); }

    HD thrust::pair<vec3, float> BoundingSphere() const
    {
        vec3 center  = getPosition();
        vec3 diag    = max - min;
        float radius = diag.norm() * 0.5f;
        return {center, radius};
    }

    HD operator int() { return is_visible ? point_cloud.n : 0; }
};

struct OctreeCuda
{
    //    OctreeNode* nodes;
    int layers;
    int num_nodes;
    std::vector<int> h_layer_start_index;
    thrust::device_vector<int> dv_layer_start_index;
    ArrayView<int> d_layer_start_index;

    std::vector<int> h_nodes_in_layer;
    thrust::device_vector<int> dv_nodes_in_layer;
    ArrayView<int> d_nodes_in_layer;

    int max_point_count                = 1e7;
    NeuralPointCloudCuda npcc_storage  = nullptr;
    NeuralPointTexture texture_storage = nullptr;


    std::shared_ptr<thrust::device_vector<OctreeNodeCuda>> dv_nodes = nullptr;
    ArrayView<OctreeNodeCuda> d_nodes;

    std::vector<int> hv_visible_particle_counts;
    thrust::device_vector<int> dv_visible_particle_counts;

    thrust::device_vector<float> dv_screen_sizes;
    thrust::device_vector<int> dv_node_ids_to_sort;

    thrust::device_vector<int> dv_start_address;
    int visible_num_particles = 0;

    int screen_size_cutoff = 1000;
    int point_budget       = -1;

    bool limit_layers              = false;
    int render_layer               = 0;
    bool render_layer_and_parents  = false;
    bool render_layer_and_children = false;

    OctreeCuda() = default;
    __host__ OctreeCuda(const Octree& ot);
    __host__ OctreeCuda(const std::shared_ptr<Octree>& ot);

    void getVisible(int batch, NeuralRenderInfo* info);
    bool getNodeVisible(int batch, int node, NeuralRenderInfo* info);

    void getVisibleParticleCounts();
    void getVisibleParticleCountsTimed(NeuralRenderInfo* info);
    std::pair<NeuralPointCloudCuda, NeuralPointTexture> createTensorsFromVisible();
};

class OctreeNodeLoader
{
   public:
    std::shared_ptr<OctreeNode> node;

    OctreeNodeLoader(std::shared_ptr<OctreeNode> on) : node(on) { node->load(); }

    ~OctreeNodeLoader() { node->save_and_free(); }
};