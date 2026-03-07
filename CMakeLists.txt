cmake_minimum_required(VERSION 3.2)

project(einsummable)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(Protobuf REQUIRED)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/src/proto)
include_directories(${PROJECT_SOURCE_DIR}/thirdparty/half-2.2.0/include)
include_directories(${Protobuf_INCLUDE_DIRS})

add_subdirectory(src/proto)

if(${GPU_EXECUTION_ENGINE})
  enable_language(CUDA)

  find_package(CUDA 11.8 REQUIRED)
  include_directories("${CUDA_INCLUDE_DIRS}")
  include_directories(${CUTENSOR_ROOT}/include)
  include_directories(${PROJECT_SOURCE_DIR}/src/engine)
  include_directories(${PROJECT_SOURCE_DIR}/src/engine/gpu)
  include_directories(${PROJECT_SOURCE_DIR}/src/server)
  include_directories(${PROJECT_SOURCE_DIR}/src/server/gpu)

  add_compile_definitions(GPU_EXEC)

  set(UCX_PATH "/opt/ucx")
  if(NOT DEFINED UCX_PATH)
    message(SEND_ERROR "Please define UCX_PATH")
  endif()
  set(UCX_DIR "${UCX_PATH}/lib/cmake/ucx")
  include_directories(${UCX_PATH}/include)
  find_package(UCX REQUIRED COMPONENTS ucp uct ucs)

  # Set the right GPU architecture
  include(FindCUDA/select_compute_arch)
  CUDA_DETECT_INSTALLED_GPUS(INSTALLED_GPU_CCS_1)
  string(STRIP "${INSTALLED_GPU_CCS_1}" INSTALLED_GPU_CCS_2)
  string(REPLACE " " ";" INSTALLED_GPU_CCS_3 "${INSTALLED_GPU_CCS_2}")
  string(REPLACE "." "" CUDA_ARCH_LIST "${INSTALLED_GPU_CCS_3}")
  SET(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH_LIST})
  SET(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_60")
  set_property(GLOBAL PROPERTY CUDA_ARCHITECTURES "${CUDA_ARCH_LIST}")

  file(GLOB BA_FILES ${PROJECT_SOURCE_DIR}/src/base/*.cc)
  file(GLOB ES_FILES ${PROJECT_SOURCE_DIR}/src/einsummable/*.cc)
  file(GLOB MG_FILES ${PROJECT_SOURCE_DIR}/src/matrixgraph/*.cc)
  file(GLOB AP_FILES ${PROJECT_SOURCE_DIR}/src/autoplace/*.cc)
  file(GLOB CU_FILES ${PROJECT_SOURCE_DIR}/src/engine/gpu/*.cu)
  file(GLOB EG_FILES ${PROJECT_SOURCE_DIR}/src/engine/*.cc)
  file(GLOB GP_FILES ${PROJECT_SOURCE_DIR}/src/engine/gpu/*.cc)
  file(GLOB SE_FILES ${PROJECT_SOURCE_DIR}/src/server/*.cc)
  file(GLOB SS_FILES ${PROJECT_SOURCE_DIR}/src/server/gpu/*.cc)

  add_library(cutensor SHARED IMPORTED)
  set_target_properties(cutensor PROPERTIES
    IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/libcutensor/12/libcutensor.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include")

  add_library(gpu_execution_engine
    STATIC
    ${BA_FILES}
    ${ES_FILES}
    ${MG_FILES}
    ${AP_FILES}
    ${CU_FILES}
    ${EG_FILES}
    ${GP_FILES}
    ${SE_FILES}
    ${SS_FILES}
  )

  set(GPU_LINK_LIBS
    gpu_execution_engine
    proto
    ${Protobuf_LIBRARIES}
    ${CUDA_LIBRARIES}
    cutensor
    ${CUDA_TOOLKIT_ROOT_DIR}/lib64/libcudart.so
    ${CUDA_TOOLKIT_ROOT_DIR}/lib64/libcublasLt.so
    ${CUDA_TOOLKIT_ROOT_DIR}/lib64/libcublas.so
    ucx::ucp ucx::ucs)

  function(add_gpu_application exec dir filename)
    add_executable(${exec} ${dir}/${filename}.cc)
    target_link_libraries(${exec} ${GPU_LINK_LIBS})
  endfunction()

  function(add_gpu_llama_application exec filename)
    add_executable(${exec} llama/${filename}.cc
      llama/modules.cc llama/builder.cc llama/misc.cc llama/reader.cc
      llama/dataset_reader.cc llama/piper.cc)
    target_link_libraries(${exec} ${GPU_LINK_LIBS})
  endfunction()

  # exps RL targets
  add_gpu_application("rl_ffnn"                  "exps" "rl_ffnn")
  add_gpu_application("rl_chainmm"               "exps" "rl_chainmm")
  add_gpu_application("rl_ffnn_eval"             "exps" "rl_ffnn_eval")
  add_gpu_application("rl_chainmm_eval"          "exps" "rl_chainmm_eval")
  add_gpu_application("chain_relu_execution_nsys" "exps" "chain_relu_execution_nsys")
  add_gpu_application("plot_viz"                 "exps" "plot_viz")

  # llama RL targets
  add_gpu_llama_application("rl_transformer_block"     "rl_transformer_block")
  add_gpu_llama_application("rl_transformer_layer"     "rl_transformer_layer")
  add_gpu_llama_application("rl_graph_transformer"     "rl_graph_transformer")
  add_gpu_llama_application("rl_transformer_layer_eval" "rl_transformer_layer_eval")
  add_gpu_llama_application("rl_transformer_block_eval" "rl_transformer_block_eval")
  add_gpu_llama_application("rl_transformer_animation" "rl_transformer_animation")

endif()
