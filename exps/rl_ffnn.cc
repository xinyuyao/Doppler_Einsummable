#include "rl_utils.h"

int main(int argc, char** argv) {

  // Remote communication config
  RemoteConfig remote = load_remote_config("remote.env");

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
  uint64_t H_1          = 1 << 5;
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

  // RL training loop
  float running_time = 0.0;
  int total_num_episodes = 10000;
  std::string cppFilePath = "einsum_running_time.txt";

  int total_locs = 0;
  for(auto const& part: parts) { total_locs += part.num_parts(); }
  int expected_assignments = total_locs - (int)input_list.size();

  for(int i = 0; i < total_num_episodes; i++) {
    std::string rl_str = read_rl_assignment();
    std::vector<int> rl_placements = stringToIntVector(rl_str);
    if((int)rl_placements.size() != expected_assignments) {
      std::cerr << "Warning: compute graph mismatch — received assignment from a different compute graph." << std::endl;
      exit(1);
    }
    std::vector<placement_t> placements = pre_assign_loc(parts, input_list, rl_placements);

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

    std::ifstream inFile("running_time.txt");
    inFile >> running_time;
    inFile.close();
    std::cout << "Running time: " << running_time << " miliseconds" << std::endl;

    std::ofstream outFile(cppFilePath);
    outFile << running_time;
    outFile.close();
    sendFile(cppFilePath, remote.user, remote.ip, remote.path, remote.password);
  }

  server.shutdown();
  return 0;
}
