// Profiling target for nsys:
// nsys profile --stats=true --gpu-metrics-device=all --output=corgi_chainmm ./chain_relu_execution_nsys > output.txt

// Standard library
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

// POSIX / system
#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

// CUDA
#include <cuda_runtime_api.h>
#include <driver_types.h>

// Project
#include "../src/autoplace/apart.h"
#include "../src/autoplace/alocate.h"
#include "../src/base/args.h"
#include "../src/base/copyregion.h"
#include "../src/base/placement.h"
#include "../src/einsummable/graph.h"
#include "../src/einsummable/gwriter.h"
#include "../src/einsummable/taskgraph.h"
#include "../../src/engine/exec_graph.h"
#include "GPU_correctness.cc"
#include "gpu_kernel_manager.h"
#include "utility.h"


// ============================================================
// RL Feature Collection
// ============================================================

void collect_feat_for_rl(graph_t graph, vector<partition_t> parts) {
  relationwise_t gwise(graph, parts);

  std::map<rid_t, std::set<rid_t>> xin_rl_graph_dict;
  std::map<rid_t, int> key_node_idx_dict;
  std::vector<int> input_list;
  std::vector<int> output_list;

  for(int gid = 0; gid != graph.nodes.size(); ++gid) {
    auto const& ginfo = gwise.ginfos[gid];
    int nbid = ginfo.locations.size();
    for(int bid = 0; bid != nbid; ++bid) {
      auto const& join = ginfo.joins[bid];
      rid_t rid_key {gid, bid};
      for(auto const& rid: join.deps) {
        xin_rl_graph_dict[rid].insert(rid_key);
      }
      key_node_idx_dict[rid_key] = 0;
    }
  }

  gwise.print_info();

  int cnt = 0;
  for(auto const& [key, _]: key_node_idx_dict) {
    key_node_idx_dict[key] = cnt++;
  }

  for(auto const& [key, value]: xin_rl_graph_dict) {
    int node_idx = key_node_idx_dict[key];
    for(auto const& val: value) {
      input_list.push_back(node_idx);
      output_list.push_back(key_node_idx_dict[val]);
    }
  }

  std::ofstream graph_feature_file("collect_graph_features.txt");
  graph_feature_file << cnt << std::endl;
  for(auto const& inn: input_list) {
    graph_feature_file << inn << ", ";
  }
  graph_feature_file << std::endl;
  for(auto const& out: output_list) {
    graph_feature_file << out << ", ";
  }
  graph_feature_file << std::endl;

  int count_total_nodes = 0;
  for(auto const& part: parts) {
    std::cout << "part: " << part << std::endl;
    for(int i = 0; i < part.num_parts(); i++) {
      vector<long unsigned int> part_shape = part.total_shape();
      if(part_shape.size() < 3) {
        part_shape.push_back(1);
      }
      std::cout << part_shape << std::endl;
      count_total_nodes += 1;
    }
  }
  DOUT("Count part nodes: " << count_total_nodes);
}


// ============================================================
// Placement Utilities
// ============================================================

vector<placement_t> pre_assign_loc(vector<partition_t> const& parts, vector<int> placement) {
  vector<placement_t> ret;
  ret.reserve(parts.size());
  int i = 0;
  for(auto const& part: parts) {
    ret.emplace_back(part);
    for(int& loc: ret.back().locations.get()) {
      loc = placement[i++];
    }
  }
  return ret;
}


// ============================================================
// Buffer Utilities
// ============================================================

buffer_t make_out(vector<uint64_t> const& shape) {
  dbuffer_t dbuffer = make_dbuffer(dtype_t::f32, product(shape));
  return dbuffer.data;
}

buffer_t make_data(vector<uint64_t> const& shape) {
  buffer_t ret = make_out(shape);
  dbuffer_t(dtype_t::f32, ret).random("-0.00001", "0.00001");
  return ret;
}


// ============================================================
// Execution
// ============================================================

void execute_einsummable(
  gpu_mg_server_t* server,
  int num_gpus,
  std::vector<int> rl_placements,
  int episode,
  communicator_t* c,
  graph_t graph,
  vector<partition_t> parts)
{
  std::vector<placement_t> placements = pre_assign_loc(parts, rl_placements);

  for(int gid = 0; gid != graph.nodes.size(); ++gid) {
    auto const& node = graph.nodes[gid];
    if(node.op.is_input()) {
      auto const& input = node.op.get_input();
      dbuffer_t tensor = make_dbuffer(input.dtype, product(input.shape));
      tensor.random("-0.01", "0.01");
      server->insert_tensor(gid, placements[gid], tensor);
    }
  }
  std::cout << "start execute graph." << std::endl;

  server->execute_graph(graph, placements);
  server->shutdown();
}

std::vector<int> stringToIntVector(const std::string& str) {
  std::vector<int> result;
  std::stringstream ss(str);
  std::string item;
  while (std::getline(ss, item, ',')) {
    try {
      result.push_back(std::stoi(item));
    } catch (const std::invalid_argument&) {
      std::cerr << "Invalid argument: " << item << std::endl;
    } catch (const std::out_of_range&) {
      std::cerr << "Out of range: " << item << std::endl;
    }
  }
  return result;
}

int main_rank_zero(
  gpu_mg_server_t* server,
  int num_gpus,
  bool is_rank_zero,
  communicator_t* c,
  graph_t graph,
  vector<partition_t> parts,
  int num_episodes,
  int episode_id,
  float* running_time)
{
  std::vector<int> rl_placements = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3
  };

  std::cout << "start executing einsummable." << std::endl;
  execute_einsummable(server, num_gpus, rl_placements, episode_id, c, graph, parts);
  std::cout << "finish executing einsummable." << std::endl;

  std::ifstream inFile("running_time.txt");
  inFile >> *running_time;
  std::cout << "Assignment: " << rl_placements << std::endl;
  std::cout << "Running time: " << *running_time << " miliseconds" << std::endl;

  return 0;
}


// ============================================================
// Main
// ============================================================

int main(int argc, char** argv) {

  int num_partition = 16;
  set_default_dtype(dtype_t::f16);

  string addr_zero  = "0.0.0.0";
  bool is_rank_zero = true;
  int world_size    = 1;
  int num_gpus      = 8;
  uint64_t mem_size = 15lu * 1000lu * 1000lu * 1000lu;

  uint64_t mm_dim = 10000;

  graph_t const& graph = generate_chain_mm(mm_dim);
  vector<partition_t> parts = apart01(graph, num_partition);

  communicator_t c(addr_zero, is_rank_zero, world_size);

  int num_episodes = 1;
  float running_time = 0.0;

  for(int r = 0; r < num_episodes; r++) {
    vector<uint64_t> buffer_sizes(num_gpus, mem_size);
    gpu_mg_server_t server(c, buffer_sizes);
    server.set_split_off_inputs(true);

    if(is_rank_zero) {
      main_rank_zero(&server, num_gpus, is_rank_zero, &c, graph, parts, num_episodes, r, &running_time);
    } else {
      server.listen();
    }
  }

  return 0;
}
