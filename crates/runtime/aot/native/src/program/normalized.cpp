#include <algorithm>
#include <array>
#include <istream>
#include <stdexcept>

#include <program/normalized.h>
#include <rv64tox86/executor_entry.h>

namespace rv64tox86 {
namespace {

constexpr std::array<uint8_t, 8> magic{'D', 'T', 'R', 'V', '2', 'X', '8', '6'};
constexpr uint32_t abi_version = 3;
constexpr size_t header_bytes = magic.size() + 12;
constexpr size_t instruction_bytes = 12;

constexpr bool binary(Opcode op) {
    return (op >= Opcode::ADD && op <= Opcode::REMU) ||
           op == Opcode::ADDW || op == Opcode::SUBW ||
           (op >= Opcode::SLLW && op <= Opcode::MULW) ||
           (op >= Opcode::DIVW && op <= Opcode::REMUW);
}

uint32_t little_endian_word(const uint8_t *bytes) {
    return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) |
           (uint32_t(bytes[2]) << 16) | (uint32_t(bytes[3]) << 24);
}

} // namespace

Program read_normalized_program(std::istream &input) {
    input.seekg(0, std::ios::end);
    const std::streamoff bytes = input.tellg();
    input.seekg(0);
    std::array<uint8_t, header_bytes> header;
    if (!input.read(reinterpret_cast<char *>(header.data()), header.size()) ||
        !std::equal(magic.begin(), magic.end(), header.begin()) ||
        little_endian_word(header.data() + magic.size()) != abi_version) {
        throw std::runtime_error("invalid NormalizedProgram header or ABI version");
    }
    const uint32_t base = little_endian_word(header.data() + 12);
    const uint32_t count = little_endian_word(header.data() + 16);
    if (base % sizeof(uint32_t) != 0 || count == 0 ||
        uint64_t(base) + uint64_t(count) * sizeof(uint32_t) > 0x100000000ULL ||
        bytes != std::streamoff(header_bytes + uint64_t(count) * instruction_bytes)) {
        throw std::runtime_error("invalid NormalizedProgram executable extent");
    }

    Program program{base, {}};
    program.instructions.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        std::array<uint8_t, instruction_bytes> record;
        if (!input.read(reinterpret_cast<char *>(record.data()), record.size())) {
            throw std::runtime_error("truncated NormalizedProgram instruction");
        }
        const uint8_t flags = record[2];
        const uint32_t op_b = little_endian_word(record.data() + 4);
        const uint32_t op_c = little_endian_word(record.data() + 8);
        const bool imm_b = (flags & 1) != 0;
        const bool imm_c = (flags & 2) != 0;
        if (record[0] > static_cast<uint8_t>(Opcode::REMUW) ||
            record[1] >= 32 || flags > 3 || record[3] != 0 ||
            (!imm_b && op_b >= 32) || (!imm_c && op_c >= 32)) {
            throw std::runtime_error("invalid NormalizedProgram instruction");
        }
        const auto opcode = static_cast<Opcode>(record[0]);
        // Only LUI is emitted without reading a left register.
        if (imm_b && binary(opcode) && !(opcode == Opcode::ADD && imm_c && op_b == 0)) {
            throw std::runtime_error("unsupported binary left immediate");
        }
        program.instructions.push_back(
            {opcode, record[1], op_b, op_c, imm_b, imm_c});
    }
    return program;
}

} // namespace rv64tox86
