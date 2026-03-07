#include "rl_transformer_utils.h"

// Variant of print_two_layer_graph that shows the GPU assignment in each node label.
void print_two_layer_graph_labeled(
  string filename,
  graph_t const& graph,
  vector<partition_t> const parts,
  vector<int> loc_assignment,
  vector<int> input)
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
      std::string color;
      if (std::find(input.begin(), input.end(), cnt) != input.end()) {
        color = "grey";
      } else if(loc_assignment[loc_id] == 0) {
        color = "yellow";
      } else if(loc_assignment[loc_id] == 1) {
        color = "red";
      } else if(loc_assignment[loc_id] == 2) {
        color = "green";
      } else {
        color = "blue";
      }

      string label = make_join_label(gid, bid);
      out << tab << label
        << " [style=filled, label=\"" << description << "@" << loc_assignment[loc_id] << "\",color=" << color << "]"
        << endl;
      loc_id += 1;

      for(int const& rid: ginfo.joins[bid].outs) {
        inputs[make_refi_label(gid, rid)].push_back(label);
      }
      for(rid_t const& rid: ginfo.joins[bid].deps) {
        outputs[make_refi_label(rid.gid, rid.bid)].push_back(label);
      }
      cnt += 1;
    }
  }

  for (const auto& [input_key, input_values] : inputs) {
    if (outputs.find(input_key) != outputs.end()) {
      const auto& output_values = outputs.at(input_key);
      for (const auto& in_val : input_values) {
        for (const auto& out_val : output_values) {
          out << tab << in_val << " -> " << out_val << "[label=\"\"]" << endl;
        }
      }
    }
  }

  out << "}" << endl;
  std::cout << "number of nodes for assignment: " << cnt << std::endl;
}


int main(int argc, char** argv) {

  set_default_dtype(dtype_t::f16);

  string addr_zero  = "0.0.0.0";
  bool is_rank_zero = true;
  int world_size    = 1;
  int num_gpus      = 4;
  uint64_t mem_size = 14lu * 1000lu * 1000lu * 1000lu;
  int num_partition = 4;

  // Select graph (change here)
  graph_t const& graph = one_block(argc, argv);
  // graph_t const& graph = full_graph(argc, argv);

  std::vector<int> one_block_input_list = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
  };
  std::vector<int> full_graph_input_list = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
  };
  std::vector<int> input_list = one_block_input_list; // change here

  vector<partition_t> parts = apart01(graph, num_partition);

  vector<placement_t> placements = alocate01(graph, parts, 4, 1000);
  std::cout << "Einsum placement: {";
  for(auto placement: placements) {
    for(auto loc: placement.locations.get()) {
      std::cout << loc << ",";
    }
  }
  std::cout << "}" << std::endl;

  return 0;
}
