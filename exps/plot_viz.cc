// Standard library
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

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


// Variant of pre_assign_loc that assigns input nodes to specified locations
// rather than always placing them on GPU 0.
vector<placement_t> pre_assign_loc(
  vector<partition_t> const& parts,
  vector<int> input_list,
  vector<int> input_list_loc,
  vector<int> placement)
{
  vector<placement_t> ret;
  ret.reserve(parts.size());
  int i = 0;
  int rl_idx = 0;
  int input_idx = 0;
  std::cout << "Assignments: {";
  for(auto const& part: parts) {
    ret.emplace_back(part);
    for(int& loc: ret.back().locations.get()) {
      auto it = std::find(input_list.begin(), input_list.end(), i);
      if (it != input_list.end()) {
        loc = input_list_loc[input_idx++];
      } else {
        loc = placement[rl_idx++];
      }
      i += 1;
      std::cout << loc << ",";
    }
  }
  std::cout << "}" << std::endl;
  return ret;
}

// Parses a .gv file and extracts source/dest node indices from edges of the
// form "n<src> -> n<dst>".
void extractInputOutputLists(
  const std::string& filename,
  std::vector<int>& inputList,
  std::vector<int>& outputList)
{
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cerr << "Error: Unable to open file " << filename << std::endl;
    return;
  }

  std::regex pattern(R"(n(\d+)\s*->\s*n(\d+))");
  std::string line;
  while (std::getline(file, line)) {
    std::smatch matches;
    std::string::const_iterator search_start(line.cbegin());
    while (std::regex_search(search_start, line.cend(), matches, pattern)) {
      inputList.push_back(std::stoi(matches[1].str()));
      outputList.push_back(std::stoi(matches[2].str()));
      search_start = matches.suffix().first;
    }
  }
  file.close();
}

// Reads a comma-separated device assignment file where each line is one episode.
std::vector<std::vector<int>> get_device_assignment(string filePath) {
  std::ifstream inputFile(filePath);
  std::vector<std::vector<int>> data;

  if (!inputFile) {
    std::cerr << "Error opening file: " << filePath << std::endl;
    return data;
  }

  std::string line;
  while (std::getline(inputFile, line)) {
    std::stringstream ss(line);
    std::vector<int> numbers;
    int number;
    while (ss >> number) {
      numbers.push_back(number);
      if (ss.peek() == ',') ss.ignore();
    }
    data.push_back(numbers);
  }
  inputFile.close();

  std::cout << "Loaded data:" << std::endl;
  for (const auto& row : data) {
    for (const int num : row) std::cout << num << " ";
    std::cout << std::endl;
  }
  return data;
}


int main(int argc, char** argv) {

  // FFNN dimensions
  uint64_t batch_size   = pow(2, 15);
  uint64_t H_2          = 1 << 16;
  uint64_t output_class = 1 << 5;
  uint64_t input_dim    = 1 << 5;
  int num_partition     = 16;

  vector<uint64_t> dims = {input_dim, H_2, output_class};
  graph_t const& graph = generate_ffnn(batch_size, dims);
  vector<partition_t> parts = apart01(graph, num_partition);

  for(int i = 0; i < 1; i++) {
    std::vector<int> input_list     = {0, 1, 2, 3, 4, 5, 6, 7, 56, 57, 58, 59};
    std::vector<int> input_list_loc = {0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0, 0};
    std::vector<int> rl_placements  = {
      0, 1, 2, 3, 0, 2, 0, 1, 3, 3, 3, 3, 1, 3, 2, 1, 0, 1, 2, 3, 0, 2, 0, 1, 3, 
      0, 3, 3, 1, 3, 2, 1, 2, 1, 2, 3, 0, 2, 0, 1, 3, 0, 3, 3, 1, 3, 2, 1, 2, 2, 
      2, 2, 0, 2, 0, 1, 3, 0, 3, 3, 1, 0, 2, 1, 2, 1, 3, 1, 2, 2, 2, 2, 0, 0, 1, 
      1, 3, 0, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 1, 1, 3, 0, 3, 3, 1, 1, 1, 1, 
      2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 3, 3, 1, 1, 1, 0, 2, 2, 2, 2, 0, 0, 1, 1, 0, 
      0, 3, 3, 1, 1, 1, 0, 2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 3, 3, 1, 1, 1, 0, 2, 2, 
      2, 2, 0, 0, 1, 1, 0, 0, 3, 3, 1, 1, 1, 0, 2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 3, 
      3, 1, 1, 1, 0
    };

    std::vector<placement_t> placements = pre_assign_loc(parts, input_list, input_list_loc, rl_placements);

    auto [inn_gid_to_tids, out_gid_to_tids, part_graph] = taskgraph_t::make(graph, placements);

    std::string out_path = "ffnn_doppler_placement.gv";
    std::ofstream f(out_path);
    if (!f.is_open()) {
      std::cerr << "Error opening output file: " << out_path << std::endl;
      return 1;
    }
    part_graph.print_graphviz(f);
    f.close();
  }

  std::cout << "File write successful." << std::endl;
  return 0;
}
