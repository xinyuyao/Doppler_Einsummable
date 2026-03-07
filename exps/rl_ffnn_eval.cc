#include "rl_utils.h"

int main(int argc, char** argv) {

  // Pass a RL assignment string directly for evaluation
  std::string rl_str = "0, 1, 2, 3, 0, 2, 0, 1, 3, 3, 3, 3, 1, 3, \
                        2, 1, 0, 1, 2, 3, 0, 2, 0, 1, 3, 0, 3, 3, \
                        1, 3, 2, 1, 2, 1, 2, 3, 0, 2, 0, 1, 3, 0, \
                        3, 3, 1, 3, 2, 1, 2, 2, 2, 2, 0, 2, 0, 1, \
                        3, 0, 3, 3, 1, 0, 2, 1, 2, 1, 3, 1, 2, 2, \
                        2, 2, 0, 0, 1, 1, 3, 0, 3, 3, 1, 1, 1, 1, \
                        2, 2, 2, 2, 0, 0, 1, 1, 3, 0, 3, 3, 1, 1, \
                        1, 1, 2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 3, 3, \
                        1, 1, 1, 0, 2, 2, 2, 2, 0, 0, 1, 1, 0, 0, \
                        3, 3, 1, 1, 1, 0, 2, 2, 2, 2, 0, 0, 1, 1, \
                        0, 0, 3, 3, 1, 1, 1, 0";
  // Partition config
  int num_partition = 16;

  set_default_dtype(dtype_t::f16);

  // Einsummable cluster config
  string addr_zero  = "0.0.0.0";
  bool is_rank_zero = true;
  int world_size    = 1;
  int num_gpus      = 4;
  uint64_t mem_size = 16lu * 1000lu * 1000lu * 1000lu;

  // FFNN dimensions
  uint64_t batch_size   = pow(2, 15);
  uint64_t H_2          = 1 << 16;
  uint64_t output_class = 1 << 5;
  uint64_t input_dim    = 1 << 5;

  vector<uint64_t> dims = {input_dim, H_2, output_class};
  graph_t const& graph = generate_ffnn(batch_size, dims);

  std::vector<int> input_list = {0, 1, 2, 3, 4, 5, 6, 7, 56, 57, 58, 59};

  vector<partition_t> parts = apart01(graph, num_partition);

  // Set up GPU server
  communicator_t c(addr_zero, is_rank_zero, world_size);
  vector<uint64_t> buffer_sizes(num_gpus, mem_size);
  gpu_mg_server_t server(c, buffer_sizes);
  server.set_split_off_inputs(true);

  // Evaluate a fixed RL assignment (11 reps, skip warmup, average 10)
  std::vector<int> rl_placements = stringToIntVector(rl_str);
  std::vector<placement_t> placements = pre_assign_loc(parts, input_list, rl_placements);

  float running_time = 0.0;
  float total_running_time = 0.0;
  std::ofstream outRunningFile("10_running_time.txt");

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
    outRunningFile << running_time << std::endl;
    std::cout << "Running time: " << running_time << " miliseconds" << std::endl;
    total_running_time += running_time;
  }

  float avg_running_time = total_running_time / 10;
  std::cout << "========== Average running time: " << avg_running_time << " miliseconds" << std::endl;

  server.shutdown();
  return 0;
}
