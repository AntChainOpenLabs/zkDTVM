# include <fstream>
# include <utility>
# include <cerrno>
# include <cctype>
# include <cstdlib>
# include <string_view>
# include <program/normalized.h>
# include <rv64tox86/asm_format.h>
# include <getopt.h>
# include <fmt/core.h>
# include <lib.h>
# include <filesystem>
# include <exception>

int main(int argc, char *argv[]) {
    using namespace rv64tox86;
    opterr = 0;

    const char short_opt[] = ":hi:o:b:";
    const struct option long_opt[] = {
        {"help", no_argument, 0, 'h'},
        {"input", required_argument, 0, 'i'},
        {"output", required_argument, 0, 'o'},
        {"memory_range", required_argument, 0, 'b'},
        {0, 0, 0, 0},
    };

    std::filesystem::path input_file_path;
    std::filesystem::path output_file_path;
    AsmFormatConfig config { MemoryRange { 32, 0x7f000004LU } };

    int opt;
    int opt_idx = 0;

    while ((opt = getopt_long(argc, argv, short_opt, long_opt, &opt_idx)) != -1) {
        switch (opt) {
            case 'h': {
                fmt::print("Usage help:\n");
                fmt::print(" -h, --help                 show this help message\n");
                fmt::print(" -i, --input ARG            set the path of the input NormalizedProgram\n");
                fmt::print(" -o, --output ARG           set the path of the output x86-64 assembly file\n");
                fmt::print(" -b, --memory_range L:H     set the memory range as [L, H), default is [32, 0x7f000004)\n");
                return 0;
            }
            case 'i': {
                log_info("specify NormalizedProgram path {}", optarg);
                static bool flag = false;
                if (flag) {
                    log_warning("-i or --input option is specified for multiple times, previous specification will be ignored");
                } else flag = true;
                input_file_path = optarg;
                break;
            }
            case 'o': {
                log_info("specify output x86 assembly file path {}", optarg);
                static bool flag = false;
                if (flag) {
                    log_warning("-o or --output option is specified for multiple times, previous specification will be ignored");
                } else flag = true;
                output_file_path = optarg;
                break;
            }
            case 'b': {
                log_info("specify memory range {}", optarg);
                static bool flag = false;
                if (flag) {
                    log_warning("-b or --memory_range option is specified for multiple times, previous specification will be ignored");
                } else flag = true;
                const auto parse_bound = [](const char *start, char **end, unsigned long long &value) {
                    errno = 0;
                    value = std::strtoull(start, end, 0);
                    const bool valid = start != *end && errno == 0 &&
                        std::string_view(start, static_cast<size_t>(*end - start)).find('-') == std::string_view::npos;
                    while (std::isspace(static_cast<unsigned char>(**end))) ++*end;
                    return valid;
                };
                unsigned long long lo = 0, hi = 0;
                char *end = nullptr;
                if (!parse_bound(optarg, &end, lo) || *end != ':' ||
                    !parse_bound(end + 1, &end, hi) || *end != '\0') {
                    log_error("invalid memory range arg: {}, use L:H to specify memory range [L, H)", optarg);
                    panic();
                }
                config.range = MemoryRange{lo, hi};
                if (!check_memory_range(config.range)) {
                    log_error("invalid memory range [{:#x}, {:#x})", config.range.lower_bound, config.range.higher_bound);
                    panic();
                }
                break;
            }
            case '?': {
                log_error("unknown option \"{}\", use -h or --help option to print help message", argv[optind - 1]);
                panic();
            }
            default: {
               log_error("option \"{}\" needs an arg, use -h or --help option to print help message", argv[optind - 1]);
               panic(); 
            }
        }
    }

    if (optind < argc) {
        log_error("unknown arg \"{}\", use -h or --help option to print help message", argv[optind]);
        panic();
    }

    if (input_file_path.empty()) {
        log_error("missing NormalizedProgram path; specify it with -i or --input");
        panic();
    }

    if (output_file_path.empty()) {
        output_file_path = input_file_path;
        output_file_path.replace_extension(".S");
        log_warning("output x86 assembly file path is not specified, use the automatically generated path: {}", output_file_path.c_str());
    }

    std::ifstream input(input_file_path, std::ios::binary);
    if (!input) {
        log_error("cannot open NormalizedProgram {}", input_file_path.c_str());
        return 1;
    }
    Program program{};
    try {
        program = read_normalized_program(input);
    } catch (const std::exception &error) {
        log_error("{}: {}", input_file_path.c_str(), error.what());
        return 1;
    }

    if (std::filesystem::exists(output_file_path)) {
        if (std::filesystem::is_directory(output_file_path)) {
            log_error("{} already exists and is a directory", output_file_path.c_str());
            panic();
        } else {
            log_warning("file {} already exists and will be overwritten", output_file_path.c_str());
        }
    } else if (output_file_path.has_parent_path()) {
        std::filesystem::path output_file_parent = output_file_path.parent_path();
        log_warning("directory {} not exists and will be created", output_file_parent.c_str());
        std::filesystem::create_directories(output_file_parent);
    }

    std::ofstream assembly_file(output_file_path.c_str());
    if (!assembly_file.is_open()) {
        log_error("fail to open output x86 assembly file {}", output_file_path.c_str());
        panic();
    } else {
        log_info("successfully create output x86 assembly file {}", output_file_path.c_str());
    }

    std::string assembly_str;
    asm_format(std::back_inserter(assembly_str), std::move(program), config);
    assembly_file << assembly_str;
    assembly_file.flush();
    if (!assembly_file) {
        log_error("failed to write x86 assembly file {}", output_file_path.c_str());
        return 1;
    }

    log_info("successfully write x86 assembly file {}", output_file_path.c_str());
}
