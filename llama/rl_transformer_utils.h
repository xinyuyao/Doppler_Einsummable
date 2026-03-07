#pragma once

// Standard library
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

// POSIX / system
#include <cstdint>
#include <cstdlib>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

// CUDA
#include <cuda_runtime_api.h>
#include <driver_types.h>

// Llama
#include "modules.h"
#include "gpu_kernel_manager.h"
#include "utility.h"

// Project
#include "../src/autoplace/apart.h"
#include "../src/autoplace/alocate.h"
#include "../src/base/args.h"
#include "../src/base/copyregion.h"
#include "../src/base/placement.h"
#include "../src/einsummable/graph.h"
#include "../src/einsummable/gwriter.h"
#include "../src/einsummable/taskgraph.h"
#include "../src/engine/communicator.h"
#include "../src/engine/resource_manager.h"
#include "../src/server/gpu/server.h"
#include "../../src/engine/exec_graph.h"

using tensor_t = graph_writer_t::tensor_t;


// ============================================================
// Graph Builders
// ============================================================

inline graph_t full_graph(int argc, char** argv) {
  args_t pargs(argc, argv);

  model_args_t margs = model_args_t::llama(1, 1);

  pargs.set_default<int>("max_n_layers", 1);
  {
    int n_layers = pargs.get<int>("max_n_layers");
    DLINEOUT("n_layers " << n_layers);
    if(n_layers >= 0) {
      margs.n_layers = std::min(margs.n_layers, n_layers);
    }
  }

  pargs.set_default<uint64_t>("batch_size", 1);
  margs.batch_size = pargs.get<uint64_t>("batch_size");

  pargs.set_default<uint64_t>("sequence_length", 4096);
  margs.max_seq_len = pargs.get<uint64_t>("sequence_length");

  graph_writer_t writer;
  transformer_t model(&writer, margs, 0);

  tensor_t embeddings = writer.input(full_shape_t({
    full_dim_t::singleton(margs.batch_size),
    full_dim_t::singleton(margs.max_seq_len),
    margs.full_dim()
  }));

  tensor_t predictions = model.forward(embeddings);
  predictions.save_inplace();

  return writer.get_graph();
}

inline graph_t one_block(int argc, char** argv) {
  args_t pargs(argc, argv);

  model_args_t margs = model_args_t::llama(1, 1);

  pargs.set_default<uint64_t>("batch_size", 1);
  margs.batch_size = pargs.get<uint64_t>("batch_size");

  pargs.set_default<uint64_t>("sequence_length", 4096);
  margs.max_seq_len = pargs.get<uint64_t>("sequence_length");

  graph_writer_t writer;
  transformer_block_t block(&writer, 0, margs, 0, std::nullopt);

  tensor_t x = writer.input(full_shape_t({
    full_dim_t::singleton(margs.batch_size),
    full_dim_t::singleton(margs.max_seq_len),
    margs.full_dim()
  }));

  tensor_t freqs_cis = writer.input(
    { margs.max_seq_len, uint64_div(margs.head_dim(), 2) },
    dtype_t::c64);

  tensor_t y = block.forward(x, freqs_cis, std::nullopt);
  y.save_inplace();

  return writer.get_graph();
}


// ============================================================
// Graph Visualization
// ============================================================

inline void print_two_layer_graph(
  string filename,
  graph_t const& graph,
  vector<partition_t> const parts,
  vector<int> loc_assignment,
  vector<int> input,
  bool skip_index)
{
  relationwise_t rw(graph, parts);

  std::ofstream out(filename);

  using std::endl;
  string tab = "  ";
  out << "digraph {" << endl;

  auto make_join_label = [](int gid, int bid) {
    return "join_" + write_with_ss(gid) + "_" + write_with_ss(bid);
  };
  auto make_refi_label = [](int gid, int rid) {
    return "refi_" + write_with_ss(gid) + "_" + write_with_ss(rid);
  };

  int loc_id = 0;
  int cnt = 0;

  std::unordered_map<std::string, std::vector<std::string>> inputs;
  std::unordered_map<std::string, std::vector<std::string>> outputs;

  for(int gid = 0; gid != graph.nodes.size(); ++gid) {
    auto const& ginfo = rw.ginfos[gid];
    int nbid = ginfo.joins.size();

    auto const& gnode = graph.nodes.at(gid);
    std::string description = gnode.get_description();
    std::cout << description << std::endl;

    for(int bid = 0; bid != nbid; ++bid) {
      int index = skip_index ? loc_id : cnt;

      std::string color;
      if (std::find(input.begin(), input.end(), cnt) != input.end()) {
        color = "lightgrey";
      } else if(loc_assignment[index] == 0) {
        color = "yellow";   loc_id += 1;
      } else if(loc_assignment[index] == 1) {
        color = "pink";     loc_id += 1;
      } else if(loc_assignment[index] == 2) {
        color = "lightgreen"; loc_id += 1;
      } else if(loc_assignment[index] == 3) {
        color = "lightblue"; loc_id += 1;
      } else if(loc_assignment[index] == 4) {
        color = "red";      loc_id += 1;
      } else if(loc_assignment[index] == 5) {
        color = "purple";   loc_id += 1;
      } else if(loc_assignment[index] == 6) {
        color = "orange";   loc_id += 1;
      } else {
        color = "brown";    loc_id += 1;
      }

      string label = make_join_label(gid, bid);
      out << tab << label
        << " [style=filled, fontsize=30, shape=rect, label=\"" << description << "\",color=" << color << "]"
        << endl;
      cnt += 1;
    }

    for(int bid = 0; bid != nbid; ++bid) {
      auto const& join = ginfo.joins[bid];
      string jlabel = make_join_label(gid, bid);
      for(int const& rid: join.outs) {
        string rlabel = make_refi_label(gid, rid);
        inputs[rlabel].push_back(jlabel);
      }
      for(rid_t const& rid: join.deps) {
        string rlabel = make_refi_label(rid.gid, rid.bid);
        outputs[rlabel].push_back(jlabel);
      }
    }
  }

  for (const auto& [input_key, input_values] : inputs) {
    if (outputs.find(input_key) != outputs.end()) {
      const auto& output_values = outputs.at(input_key);
      for (const auto& in_val : input_values) {
        for (const auto& out_val : output_values) {
          out << tab << in_val << " -> " << out_val
            << "[label=\"\", penwidth=1]" << endl;
        }
      }
    }
  }

  out << "}" << endl;
  std::cout << "number of nodes for assignment: " << cnt << std::endl;
}

inline void create_graphviz_file(vector<int> input_nodes, vector<int> output_nodes, string file_name) {
  std::ofstream file(file_name);
  if (!file) {
    std::cerr << "Error opening file!" << std::endl;
    return;
  }

  file << "digraph G {\n";
  for (size_t i = 0; i < input_nodes.size(); ++i) {
    file << "    " << input_nodes[i] << " -> " << output_nodes[i] << ";\n";
  }
  file << "}\n";

  file.close();
  std::cout << "Graphviz file created successfully!" << std::endl;
}


// ============================================================
// RL Feature Collection
// ============================================================

inline void write_node_feat_to_file(
  std::vector<int> input_op_node_list,
  vector<partition_t> parts,
  std::ofstream* graph_feature_file)
{
  int count_total_nodes = 0;
  int communicate_compute_factor = 4;

  for(auto const& part: parts) {
    for(int i = 0; i < part.num_parts(); i++) {
      auto it = std::find(input_op_node_list.begin(), input_op_node_list.end(), count_total_nodes);
      count_total_nodes += 1;
      if (it != input_op_node_list.end()) {
        continue;
      }

      vector<long unsigned int> part_shape = part.total_shape();
      long unsigned int compute_size = 1;
      for(long unsigned int j = 0; j < part_shape.size(); j++) {
        compute_size *= part_shape[j];
      }
      long unsigned int communicate_size = compute_size * communicate_compute_factor;
      *graph_feature_file << compute_size << "," << communicate_size << std::endl;
    }
  }
}

inline void write_rl_features(
  std::map<int, std::set<int>> join_join_dict,
  std::vector<int> input_op_node_list,
  int total_num_nodes,
  vector<partition_t> parts,
  std::string file_name)
{
  std::ofstream graph_feature_file(file_name);

  std::vector<int> input_list;
  std::vector<int> output_list;
  for(auto const& [key, value]: join_join_dict) {
    for (auto const& val: value) {
      input_list.push_back(key);
      output_list.push_back(val);
    }
  }

  graph_feature_file << total_num_nodes << std::endl;

  for(auto const& node: input_op_node_list) {
    graph_feature_file << node << ", ";
  }
  graph_feature_file << std::endl;

  for(auto const& inn: input_list) {
    graph_feature_file << inn << ", ";
  }
  graph_feature_file << std::endl;

  for(auto const& out: output_list) {
    graph_feature_file << out << ", ";
  }
  graph_feature_file << std::endl;

  write_node_feat_to_file(input_op_node_list, parts, &graph_feature_file);
  create_graphviz_file(input_list, output_list, "viz_graph_file.dot");

  graph_feature_file.close();
}

inline void collect_feat_for_rl(graph_t graph, vector<partition_t> parts, string filename) {
  relationwise_t rw(graph, parts);

  std::map<int, std::set<std::tuple<int, int>>> join_key_dict;
  std::map<std::tuple<int, int>, std::set<int>> refi_key_dict;
  std::vector<int> input_op_node_list;

  int node_idx = 0;
  int rl_node_idx = 0;
  for(int gid = 0; gid != graph.nodes.size(); ++gid) {
    auto const& ginfo = rw.ginfos[gid];
    auto const& node = graph.nodes[gid];
    int nbid = ginfo.joins.size();

    for(int bid = 0; bid != nbid; ++bid) {
      if(node.op.is_input()) {
        input_op_node_list.push_back(node_idx);
        node_idx += 1;
        continue;
      }
      auto const& join = ginfo.joins[bid];
      for(int const& rid: join.outs) {
        join_key_dict[rl_node_idx].insert(std::make_tuple(gid, rid));
      }
      for(rid_t const& rid: join.deps) {
        std::tuple<int, int> refi_key = std::make_tuple(rid.gid, rid.bid);
        refi_key_dict[refi_key].insert(rl_node_idx);
      }
      node_idx += 1;
      rl_node_idx += 1;
    }
  }

  // Merge join->refi and refi->join maps into direct join->join mapping
  std::map<int, std::set<int>> join_join_dict;
  for (const auto& [key, vec] : join_key_dict) {
    std::set<int> join_list;
    for (std::tuple<int, int> intermediate_refi_key : vec) {
      for(int out_node: refi_key_dict[intermediate_refi_key]) {
        join_list.insert(out_node);
      }
    }
    join_join_dict[key] = join_list;
  }

  write_rl_features(join_join_dict, input_op_node_list, node_idx, parts, filename);
}


// ============================================================
// Placement Utilities
// ============================================================

inline vector<placement_t> pre_assign_loc(
  vector<partition_t> const& parts,
  vector<int> input_list,
  vector<int> placement)
{
  vector<placement_t> ret;
  ret.reserve(parts.size());
  int i = 0;
  int rl_idx = 0;
  std::cout << "Assignments: {";
  for(auto const& part: parts) {
    ret.emplace_back(part);
    for(int& loc: ret.back().locations.get()) {
      auto it = std::find(input_list.begin(), input_list.end(), i);
      loc = (it != input_list.end()) ? 0 : placement[rl_idx++];
      i += 1;
      std::cout << loc << ",";
    }
  }
  std::cout << "}" << std::endl;
  return ret;
}

inline vector<placement_t> create_same_loc_placements(vector<partition_t> const& parts) {
  vector<placement_t> ret;
  ret.reserve(parts.size());
  for(auto const& part: parts) {
    ret.emplace_back(part);
  }
  return ret;
}


// ============================================================
// Buffer Utilities
// ============================================================

inline buffer_t make_out(vector<uint64_t> const& shape) {
  dbuffer_t dbuffer = make_dbuffer(dtype_t::f32, product(shape));
  return dbuffer.data;
}

inline buffer_t make_data(vector<uint64_t> const& shape) {
  buffer_t ret = make_out(shape);
  dbuffer_t(dtype_t::f32, ret).random("-0.00001", "0.00001");
  return ret;
}


// ============================================================
// File I/O & RL Communication
// ============================================================

struct RemoteConfig {
  std::string user;
  std::string ip;
  std::string path;
  std::string password;
};

// Loads remote config from a KEY=VALUE env file.
// Blank lines and lines starting with '#' are ignored.
inline RemoteConfig load_remote_config(const std::string& env_file = "remote.env") {
  std::ifstream file(env_file);
  if (!file) {
    throw std::runtime_error("Cannot open env file: " + env_file);
  }

  std::map<std::string, std::string> kv;
  std::string line;
  while (std::getline(file, line)) {
    auto comment = line.find('#');
    if (comment != std::string::npos) line = line.substr(0, comment);
    auto start = line.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) continue;
    line = line.substr(start);
    auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    std::string key = line.substr(0, eq);
    std::string val = line.substr(eq + 1);
    key.erase(key.find_last_not_of(" \t") + 1);
    val.erase(val.find_last_not_of(" \t\r\n") + 1);
    kv[key] = val;
  }

  RemoteConfig cfg;
  cfg.user     = kv.at("REMOTE_USER");
  cfg.ip       = kv.at("REMOTE_IP");
  cfg.path     = kv.at("REMOTE_PATH");
  cfg.password = kv.at("REMOTE_PASSWORD");
  return cfg;
}

inline void waitForFile(const std::string& filePath) {
  while (!std::filesystem::exists(filePath)) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

inline void sendFile(
  const std::string& localPath,
  const std::string& remoteUser,
  const std::string& remoteIP,
  const std::string& remotePath,
  const std::string& password)
{
  std::string command = "sshpass -p \"" + password + "\" scp "
    + localPath + " " + remoteUser + "@" + remoteIP + ":" + remotePath;
  int result = std::system(command.c_str());
  if (result == 0) {
    std::cout << "Command executed successfully." << std::endl;
  } else {
    std::cerr << "Command failed." << std::endl;
  }
}

// Reads all lines from file (printing each), returns the last line.
inline std::string read_file(const std::string& file_path) {
  std::ifstream file(file_path);
  if (!file) {
    std::cerr << "Error opening file: " << file_path << std::endl;
    return "";
  }
  std::string line;
  while (std::getline(file, line)) {
    std::cout << line << std::endl;
  }
  return line;
}

inline std::string read_rl_assignment() {
  std::string pythonFilePath = "rl_assignment.txt";
  waitForFile(pythonFilePath);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  std::string content = read_file(pythonFilePath);
  std::cout << "Received assignment from Python: " << content << std::endl;

  std::filesystem::remove(pythonFilePath);
  return content;
}

inline std::vector<int> stringToIntVector(const std::string& str) {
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
