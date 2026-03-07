#include "rl_transformer_utils.h"

int main(int argc, char** argv) {

  // Pass a RL assignment string directly for evaluation
  std::string rl_str = "1, 2, 1, 0, 0, 2, 3, 3, 0, 2, 3, 3, 0, 2, 3, 3, 3, 3, \
                        3, 3, 3, 0, 0, 2, 3, 0, 0, 2, 3, 0, 0, 2, 3, 0, 1, 2, \
                        2, 0, 1, 2, 2, 3, 0, 1, 3, 0, 3, 0, 1, 1, 0, 0, 0, 0, \
                        1, 2, 2, 0, 1, 2, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, \
                        2, 0, 3, 0, 3, 0, 3, 0, 3, 3, 3, 2, 3, 3, 2, 2, 3, 3, \
                        2, 0, 3, 3, 2, 0, 3, 3, 2, 0, 3, 3, 2, 0, 3, 3, 2, 0, \
                        3, 3, 1, 0, 3, 3, 2, 0, 3, 3, 2, 0, 3, 3, 2, 0, 3, 3, \
                        2, 0, 3, 3, 2, 2, 3, 3, 2, 1, 3, 0, 2, 1, 3, 3, 2, 1, \
                        3, 3, 1, 3, 3, 3, 3, 3, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, \
                        3, 3, 3, 1, 3, 1, 3, 1, 3, 3, 0, 1, 3, 3, 0, 2, 3, 3, \
                        0, 2, 0, 1, 2, 2, 0, 1, 2, 2, 3, 3, 0, 2, 3, 3, 0, 3, \
                        3, 3, 3, 3, 3, 3, 3, 2, 3, 0, 3, 2, 3, 0, 3, 3, 3, 3, \
                        3, 3, 3, 3, 3, 0, 0, 3, 0, 0, 0, 3, 0";

  set_default_dtype(dtype_t::f16);

  string addr_zero  = "0.0.0.0";
  bool is_rank_zero = true;
  int world_size    = 1;
  int num_gpus      = 4;
  uint64_t mem_size = 14lu * 1000lu * 1000lu * 1000lu;
  int num_partition = num_gpus;

  graph_t const& graph = full_graph(argc, argv);

  std::vector<int> input_list = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31,
  };

  vector<partition_t> parts = apart01(graph, num_partition);

  // Set up GPU server
  communicator_t c(addr_zero, is_rank_zero, world_size);
  vector<uint64_t> buffer_sizes(num_gpus, mem_size);
  gpu_mg_server_t server(c, buffer_sizes);
  server.set_split_off_inputs(true);

  // Evaluate a fixed RL assignment (11 reps, skip warmup, average 10)
  std::vector<int> rl_placements = stringToIntVector(rl_str);
  std::cout << rl_placements.size() << std::endl;
  std::vector<placement_t> placements = pre_assign_loc(parts, input_list, rl_placements);

  float running_time = 0.0;
  float total_running_time = 0.0;
  std::ofstream outRunningFile("10_running_time.txt");
  std::string cppFilePath = "einsum_running_time.txt";

  for(int rep = 0; rep < 11; rep++) {
    for(int gid = 0; gid != graph.nodes.size(); ++gid) {
      auto const& node = graph.nodes[gid];
      if(node.op.is_input()) {
        auto const& input = node.op.get_input();
        dbuffer_t tensor = make_dbuffer(input.dtype, product(input.shape));
        tensor.random("-0.01", "0.01");
        server.insert_tensor(gid, placements[gid], tensor);
      }
    }
    server.execute_graph(graph, placements);

    if(rep == 0) continue; // skip warmup

    std::ifstream inFile("running_time.txt");
    inFile >> running_time;
    inFile.close();
    outRunningFile << float(running_time) << std::endl;
    std::cout << "Running time: " << running_time << " miliseconds" << std::endl;
    total_running_time += running_time;
  }

  float avg_running_time = total_running_time / 10;
  std::ofstream outFile(cppFilePath);
  outFile << avg_running_time;
  outFile.close();
  std::cout << "Average running time: " << avg_running_time << " miliseconds" << std::endl;

  server.shutdown();
  return 0;
}
