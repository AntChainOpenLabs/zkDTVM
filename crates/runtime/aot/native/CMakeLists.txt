cmake_minimum_required(VERSION 3.28.0)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

project(rv64tox86 LANGUAGES CXX)
include(GNUInstallDirs)

include(FetchContent)
FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt.git
  # fmt 9.1.0
  GIT_TAG a33701196adfad74917046096bf5a2aa0ab0bb50
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(fmt)

file(GLOB_RECURSE SOURCE CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)

add_executable(rv64tox86 ${SOURCE})
target_include_directories(rv64tox86 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rv64tox86 PRIVATE fmt::fmt)
target_compile_options(rv64tox86 PRIVATE -Wall -Wextra -Wpedantic)
install(TARGETS rv64tox86 RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
