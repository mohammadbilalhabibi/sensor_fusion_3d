cmake_minimum_required(VERSION 3.16)
project(detect CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The header files of ONNX Runtime, the same version as the Python package in requirements-dev.txt. They are
# loaded once from the official repository (MIT licence) and checked, unless another folder is given.
set(ONNXRUNTIME_INCLUDE "" CACHE PATH "folder with onnxruntime_cxx_api.h")
set(HEADERS "${ONNXRUNTIME_INCLUDE}")
if(NOT HEADERS)
  set(HEADERS "${CMAKE_BINARY_DIR}/include")
  set(FILES
    onnxruntime_c_api.h 4a8df643e1667147db6a9de16570aac452cc17fb2423984530c964363d6ff5f8
    onnxruntime_cxx_api.h ff6d027e767d8249942c075789aedbb0a2bbeef826cb87064a276c5abf4fa265
    onnxruntime_cxx_inline.h 58f9c4ca7a329fc398743fde87bfa16d3f768f0de6c30fca5532c2787a9dbeb0
    onnxruntime_ep_c_api.h 7ca769301114baeb8cb7e0aed901b44a0b3726079fd908daada68fb47bd33bb2
    onnxruntime_error_code.h 5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721
    onnxruntime_float16.h 88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0
  )
  while(FILES)
    list(POP_FRONT FILES NAME HASH)
    file(DOWNLOAD
      "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/include/onnxruntime/core/session/${NAME}"
      "${HEADERS}/${NAME}" EXPECTED_HASH SHA256=${HASH} TLS_VERIFY ON)
  endwhile()
endif()

add_executable(detect main.cpp)
target_include_directories(detect SYSTEM PRIVATE "${HEADERS}")
if(MSVC)
  target_compile_options(detect PRIVATE /W4 /EHsc)
else()
  target_compile_options(detect PRIVATE -Wall -Wextra)
  target_link_libraries(detect PRIVATE ${CMAKE_DL_LIBS})
endif()
