cmake_minimum_required (VERSION 3.10)
project (KGRAPH)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -Wall -msse2 -O3 -std=c++17 -fPIC -march=native")

find_package(OpenMP REQUIRED)
if (OPENMP_FOUND)
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

find_package(Boost CONFIG REQUIRED COMPONENTS timer program_options)

set(LIB_SRC kgraph.cpp)
include_directories(${KGRAPH_SOURCE_DIR} ${KGRAPH_SOURCE_DIR}/3rd/xsimd/include)
add_library(kgraph SHARED ${LIB_SRC})
add_library(kgrapha STATIC ${LIB_SRC})
target_link_libraries(kgraph PRIVATE Boost::timer)
target_link_libraries(kgrapha PUBLIC Boost::timer)
set_target_properties(kgrapha PROPERTIES OUTPUT_NAME kgraph)
add_executable(index index.cpp)
add_executable(search search.cpp)
set(TOOLS index search)
foreach(TOOL ${TOOLS})
	target_include_directories(${TOOL} PRIVATE "${KGRAPH_SOURCE_DIR}/3rd/CLI11/include")
	target_link_libraries(${TOOL} kgrapha Boost::program_options rt)
endforeach(TOOL)
install (FILES kgraph.h kgraph-data.h DESTINATION include) 
install (TARGETS kgraph kgrapha
	 LIBRARY DESTINATION lib
	 ARCHIVE DESTINATION lib)
