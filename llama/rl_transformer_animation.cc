#include "rl_transformer_utils.h"

// Animation variant: highlights only nodes in color_node, others shown as white.
void print_two_layer_graph_animation(
  string filename,
  graph_t const& graph,
  vector<partition_t> const parts,
  vector<int> loc_assignment,
  vector<int> input,
  bool skip_index,
  vector<int> color_node)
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

    for(int bid = 0; bid != nbid; ++bid) {
      int index = skip_index ? loc_id : cnt;

      std::string color;
      if (std::find(input.begin(), input.end(), cnt) != input.end()) {
        color = "lightgrey";
      } else if (std::find(color_node.begin(), color_node.end(), index) != color_node.end()) {
        if(loc_assignment[index] == 0)      { color = "yellow";     loc_id += 1; }
        else if(loc_assignment[index] == 1) { color = "pink";       loc_id += 1; }
        else if(loc_assignment[index] == 2) { color = "lightgreen"; loc_id += 1; }
        else                                { color = "lightblue";  loc_id += 1; }
      } else {
        color = "white"; // not yet visited
        loc_id += 1;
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
        inputs[make_refi_label(gid, rid)].push_back(jlabel);
      }
      for(rid_t const& rid: join.deps) {
        outputs[make_refi_label(rid.gid, rid.bid)].push_back(jlabel);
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


int main(int argc, char** argv) {

  set_default_dtype(dtype_t::f16);
  int num_partition = 8;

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

  std::string rl_str = "0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 2, 0, 2, 0, 2, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 3, 1, 3, 1, 3, 0, 0, 2, 2, 0, 0, 2, 2, 3, 1, 2, 0, 3, 1, 2, 0, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 0, 2, 0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 1, 0, 1, 3, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1, 2, 0, 3, 1, 2, 0, 0";
  std::vector<int> rl_placements = stringToIntVector(rl_str);

  std::string node_ordering_str = "0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 24, 26, 27, 28, 29, 36, 30, 31, 39, 32, 33, 38, 37, 34, 35, 41, 40, 42, 43, 64, 65, 62, 52, 63, 53, 54, 68, 66, 67, 55, 69, 72, 73, 70, 56, 76, 71, 57, 74, 75, 77, 59, 58, 81, 78, 45, 79, 44, 46, 80, 47, 60, 61, 84, 85, 82, 83, 89, 88, 86, 87, 90, 92, 91, 93, 94, 95, 96, 97, 98, 99, 102, 100, 101, 103, 104, 105, 106, 107, 108, 109, 111, 110, 115, 112, 113, 114, 116, 117, 118, 119, 121, 120, 123, 124, 125, 122, 49, 51, 50, 48, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 139, 138, 141, 140, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 165, 166, 167, 164, 156, 157, 158, 159, 168, 169, 170, 171, 160, 162, 163, 161, 172, 173, 174, 175, 179, 176, 177, 178, 180, 181";
  std::vector<int> node_ordering = stringToIntVector(node_ordering_str);

  for(int i = 0; i <= (int)node_ordering.size(); i++) {
    std::vector<int> subvec(node_ordering.begin(), node_ordering.begin() + i);
    std::string file_name = "Llama_block_animation/Llama_block_animation_" + std::to_string(i) + ".gv";
    print_two_layer_graph_animation(file_name, graph, parts, rl_placements, input_list, true, subvec);
    std::cout << "Generated frame " << i << " / " << node_ordering.size() << std::endl;
  }

  return 0;
}
