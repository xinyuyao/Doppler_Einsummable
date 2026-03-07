#include "rl_transformer_utils.h"

int main(int argc, char** argv) {

  // Remote communication config
  RemoteConfig remote = load_remote_config("remote.env");

  set_default_dtype(dtype_t::f16);

  // Einsummable cluster config
  string addr_zero  = "0.0.0.0";
  bool is_rank_zero = true;
  int world_size    = 1;
  int num_gpus      = 4;
  uint64_t mem_size = 16lu * 1000lu * 1000lu * 1000lu;
  int num_partition = num_gpus;

  graph_t const& graph = one_block(argc, argv);
  std::vector<int> input_list = {};

  if(num_gpus == 8){
    input_list = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 
        30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 
        44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 
      };
  }
  else if(num_gpus == 4){
    input_list = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 
        30, 31, 32
      };
  }
  else{
    std::cerr << "Error: Unsupported number of GPUs. Only 4 or 8 GPUs are supported." << std::endl;
    exit(1);
  }
  

  vector<partition_t> parts = apart01(graph, num_partition);

  // Set up GPU server
  communicator_t c(addr_zero, is_rank_zero, world_size);
  vector<uint64_t> buffer_sizes(num_gpus, mem_size);
  gpu_mg_server_t server(c, buffer_sizes);
  server.set_split_off_inputs(true);

  // RL training loop
  float running_time = 0.0;
  int total_num_episodes = 2000; // change here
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
