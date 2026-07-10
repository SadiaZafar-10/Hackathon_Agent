cmake_minimum_required(VERSION 3.18)
project(toy_cuda_project LANGUAGES CXX)

find_package(CUDA REQUIRED)
enable_language(CUDA)

CUDA_ADD_EXECUTABLE(matmul src/matmul.cu)
target_link_libraries(matmul cublas)
