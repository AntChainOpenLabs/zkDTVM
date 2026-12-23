#include "native_byte_counts.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace
{
using U = uint32_t;
using Word = uint64_t;

constexpr unsigned BLOCK = 256;
constexpr U blocks(U n) { return (n + BLOCK - 1) / BLOCK; }
__device__ U index() { return blockIdx.x * blockDim.x + threadIdx.x; }

// Same 4-byte alignment and stride as rv64::witness::RamRecord.
// No unaligned Word loads, including odd record indices and peer tails.
struct Effect
{
    static constexpr U KIND_MASK = 7;
    static constexpr U IMPORT = 3;

    U address_kind;
    uint16_t address_hi, site;
    U step, after_lo, after_hi;

    __device__ Word address() const
    {
        return (Word(address_hi) << 32) | (address_kind & ~KIND_MASK);
    }
    __device__ U kind() const { return address_kind & KIND_MASK; }
    __device__ Word after() const { return (Word(after_hi) << 32) | after_lo; }
    __device__ Word before(Word previous) const
    {
        return kind() == 0 ? after() : (kind() == 1 ? previous : Word(0));
    }
};
static_assert(sizeof(Effect) == 20 && alignof(Effect) == 4);
static_assert(offsetof(Effect, address_kind) == 0 && offsetof(Effect, address_hi) == 4);
static_assert(offsetof(Effect, site) == 6 && offsetof(Effect, step) == 8);
static_assert(offsetof(Effect, after_lo) == 12 && offsetof(Effect, after_hi) == 16);

__global__ void record_addresses(const Effect *records, Word *keys, U *indices, unsigned count)
{
    const unsigned i = index();
    if (i < count)
    {
        keys[i] = records[i].address() >> 3;
        indices[i] = i;
    }
}

struct ReplayTile
{
    const Effect *source;
    unsigned target, count;
};

__global__ void replay_assemble(const ReplayTile *tiles, Effect *records, Word *keys, U *indices)
{
    const auto tile = tiles[blockIdx.x];
    for (unsigned i = threadIdx.x; i < tile.count; i += blockDim.x)
    {
        const auto record = tile.source[i];
        const unsigned target = tile.target + i;
        records[target] = record;
        keys[target] = record.address() >> 3;
        indices[target] = target;
    }
}
} // namespace

extern "C" cudaError_t native_ram_assemble(const ReplayTile *tiles, unsigned count, Effect *records,
                                           Word *keys, U *indices, cudaStream_t stream)
{
    replay_assemble<<<count, BLOCK, 0, stream>>>(tiles, records, keys, indices);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_sort(void *temp, size_t *temp_size, const Effect *input,
                                       int count, int bits, Word *keys_in, Word *keys_out,
                                       U *indices_in, U *indices_out, int *selector,
                                       cudaStream_t stream)
{
    if (temp && input)
    {
        record_addresses<<<blocks(count), BLOCK, 0, stream>>>(input, keys_in, indices_in, count);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess)
            return status;
    }
    // Sort only the row indices. Move the compact records once, after radix sorting.
    cub::DoubleBuffer<Word> keys(keys_in, keys_out);
    cub::DoubleBuffer<U> values(indices_in, indices_out);
    // Equal addresses retain the producer's (step, site) order.
    const auto status =
        cub::DeviceRadixSort::SortPairs(temp, *temp_size, keys, values, count, 0, bits, stream);
    if (status == cudaSuccess && temp)
        *selector = values.selector;
    return status;
}

namespace
{
enum : U
{
    HasPrev = 1,
    InGap = 2,
    HasImport = 4,
    Accessed = 8
};
constexpr U ACCESS_EVENTS = 4;
constexpr U NOT_FOUND = UINT32_MAX;

struct Image
{
    Word lower, upper, value;
};
struct Cut
{
    Word addr;
    U step;
    Word after, upper;
    U site, flags;
};
struct Unit
{
    Cut end;
    U segment, effect;
};
struct Segment
{
    Word addr;
    U first, image;
};
static_assert(sizeof(Unit) == 48 && sizeof(Segment) == 16 && sizeof(Image) == 24);

// Gather the stable permutation once, concurrently deriving the address run mask.
__global__ void mark_addresses(const Word *addresses, const U *indices, const Effect *input,
                               Effect *output, U count, U *masks, U *sizes, U *invalid)
{
    constexpr U IMPORT_SITE = 256;

    const U i = index();
    const bool head = i < count && (i == 0 || addresses[i] != addresses[i - 1]);
    const U mask = __ballot_sync(0xffffffffu, head);
    if (i < count)
    {
        const auto event = input[indices[i]];
        output[i] = event;
        // Alignment and 48-bit range are enforced at pack time. Also verify
        // the gathered address against the sorted key, including bucket 127.
        if (event.address() < 32 || (event.address() >> 3) != addresses[i] ||
            event.kind() > Effect::IMPORT ||
            (event.kind() == Effect::IMPORT && (!head || event.site != IMPORT_SITE)) ||
            (head && i && addresses[i] < addresses[i - 1]))
            atomicOr(invalid, 1u);
        if ((i & 31) == 0)
        {
            masks[i >> 5] = mask;
            sizes[i >> 5] = __popc(mask);
        }
    }
    if (i == 0)
        sizes[(count + 31) >> 5] = 0;
}

__device__ U access_group(U i, U mask, const U *prefix)
{
    return prefix[i >> 5] + __popc(mask & (0xffffffffu >> (31 - (i & 31)))) - 1;
}

__global__ void gather_access_groups(const Effect *effects, const U *masks, const U *prefix,
                                      U count, Segment *segments, U segment_count, U *access,
                                      U *invalid)
{
    const U i = index();
    if (i == 0)
        access[segment_count] = count;
    if (i >= count)
        return;
    const U mask = masks[i >> 5];
    if ((mask >> (i & 31)) & 1u)
    {
        const U group = access_group(i, mask, prefix);
        segments[group] = {effects[i].address(), i, 0};
        access[group] = i;
    }
    else
    {
        // Equal addresses preserve the producer order under stable radix sort.
        const Effect prev = effects[i - 1], next = effects[i];
        if (prev.step > next.step || (prev.step == next.step && prev.site >= next.site))
            atomicOr(invalid, 2u);
    }
}

__device__ bool is_gap(Image entry) { return entry.lower != entry.upper; }

__global__ void locate_images(Segment *segments, U count, const Image *image, U images,
                              const Effect *effects, U *invalid)
{
    const U i = index();
    if (i >= count)
        return;
    const Word addr = segments[i].addr;
    U lo = 0, hi = images;
    while (lo < hi)
    {
        const U mid = (lo + hi) / 2;
        const Image entry = image[mid];
        if (entry.upper < addr || (entry.upper == addr && is_gap(entry)))
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == images || (is_gap(image[lo]) && addr <= image[lo].lower) ||
        (!is_gap(image[lo]) && addr != image[lo].upper))
    {
        segments[i].image = NOT_FOUND;
        atomicOr(invalid, 4u);
        return;
    }
    const Segment s = segments[i];
    if (effects[s.first].kind() == Effect::IMPORT && !is_gap(image[lo]))
    {
        segments[i].image = NOT_FOUND;
        atomicOr(invalid, 4u);
        return;
    }
    segments[i].image = lo;
}

__device__ bool exit_before(const Segment *segments, const Image *image, U i)
{
    return i != 0 && segments[i - 1].image != NOT_FOUND &&
           segments[i - 1].image != segments[i].image && is_gap(image[segments[i - 1].image]);
}

__global__ void count_rows(const Segment *segments, U count, const Image *image, U *origin,
                           U *image_used)
{
    const U i = index();
    if (i == count)
        origin[i] = 0;
    if (i >= count)
        return;
    const Segment s = segments[i];
    if (s.image == NOT_FOUND)
    {
        origin[i] = 0;
        return;
    }
    const bool final_exit = i + 1 == count && is_gap(image[s.image]);
    origin[i] = 1 + exit_before(segments, image, i) + final_exit;
    if (i == 0 || segments[i - 1].image != s.image)
        image_used[s.image] = 1;
}

__device__ Cut initial(Segment s, Image image)
{
    const bool gap = is_gap(image);
    return {s.addr, 0, image.value, gap ? image.upper : 1, 0, HasPrev | (gap ? InGap : 0)};
}

__device__ Cut with_access(Cut state, const Effect &effect)
{
    state.step = effect.step;
    state.site = effect.site;
    state.after = effect.after();
    state.flags |= effect.kind() == Effect::IMPORT ? HasImport : Accessed;
    return state;
}

__device__ Cut after_exit(Cut state)
{
    state.upper = 0;
    state.flags &= ~InGap;
    return state;
}

__device__ Cut first_of_segment(Segment s, const Image *image, const Effect *effects)
{
    return with_access(initial(s, image[s.image]), effects[s.first]);
}

__global__ void extract_cuts(const Segment *segments, U segments_count, const U *offsets,
                             const Image *image, const Effect *effects, U capacity, U tail_split,
                             U units, Unit *cuts, bool origin)
{
    const U i = index();
    if (i >= units)
        return;
    const U total = offsets[segments_count];
    const U end = tail_split && i == total / capacity ? tail_split : min((i + 1) * capacity, total);
    const U row = end - 1;
    U lo = 0, hi = segments_count;
    while (lo + 1 < hi)
    {
        const U mid = (lo + hi) / 2;
        if (offsets[mid] <= row)
            lo = mid;
        else
            hi = mid;
    }
    const Segment s = segments[lo];
    const U local = row - offsets[lo];
    if (origin)
    {
        const U has_exit = exit_before(segments, image, lo);
        if (local < has_exit)
        {
            const auto previous = first_of_segment(segments[lo - 1], image, effects);
            cuts[i] = {after_exit(previous), lo, 0};
            return;
        }
        const auto first = first_of_segment(s, image, effects);
        cuts[i] = {local == has_exit ? first : after_exit(first), lo, 0};
        return;
    }
    auto cut = with_access(initial(s, image[s.image]), effects[row]);
    if (effects[s.first].kind() == Effect::IMPORT)
        cut.flags |= HasImport;
    cuts[i] = {cut, lo, end};
}

using Cell = uint16_t;
struct OriginState
{
    Cell addr[3], in_gap, upper[3];
};
struct OriginEvent
{
    Cell static_init, gap_enter, gap_reuse, gap_exit, hint, write, cmp[2], cmp_lower[2];
    Cell lower[3], initial[4], before[4], after[4], step[2], site, byte_a, byte_b;
};
static_assert(sizeof(OriginState) == 7 * sizeof(Cell) && sizeof(OriginEvent) == 30 * sizeof(Cell));

struct AccessState
{
    Cell addr[3], step[2], site, after[4];
};
struct AccessEvent
{
    Cell first, access, write, cmp, delta, before[4];
};
static_assert(sizeof(AccessState) == 10 * sizeof(Cell) && sizeof(AccessEvent) == 9 * sizeof(Cell));

template <unsigned N> __device__ void word(Cell (&dest)[N], Word value)
{
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        dest[i] = Cell(value >> (16 * i));
}

__device__ OriginState origin_columns(Cut s)
{
    OriginState r{};
    word(r.addr, s.addr);
    r.in_gap = (s.flags & InGap) != 0;
    word(r.upper, !r.in_gap && s.upper != 0 ? s.addr : s.upper);
    return r;
}

__device__ AccessState access_columns(Cut s)
{
    AccessState r{};
    word(r.addr, s.addr);
    word(r.step, s.step);
    r.site = s.site;
    word(r.after, s.after);
    return r;
}

struct Writer
{
    U first, count;
    const U *columns;
    uint8_t *output;
    U *byte_counts;
    __device__ bool in_range(U row) const { return row >= first && row - first < count; }
    template <typename Columns> __device__ void write(U row, U start, const Columns &values) const
    {
        const Cell *cells = reinterpret_cast<const Cell *>(&values);
#pragma unroll
        for (U col = 0; col < sizeof(Columns) / sizeof(Cell); ++col)
        {
            const U encoded = columns[start + col];
            uint8_t *p = output + (encoded >> 1);
            if (encoded & 1)
                reinterpret_cast<Cell *>(p)[row] = cells[col];
            else
                p[row] = cells[col];
        }
    }
    static constexpr U STATE = sizeof(AccessState) / sizeof(Cell);
    static constexpr U EVENT = sizeof(AccessEvent) / sizeof(Cell);
    static constexpr U EVENT_START = (ACCESS_EVENTS + 1) * STATE;
    static constexpr U PREV_ACTIVE = EVENT_START + ACCESS_EVENTS * EVENT;
    static_assert(PREV_ACTIVE + 1 == 87);
    __device__ void access(U global, Cut before, Cut after, const AccessEvent &values) const
    {
        const U local = global - first;
        const U row = local / ACCESS_EVENTS;
        const U lane = local % ACCESS_EVENTS;
        const auto next = access_columns(after);
        if (lane == 0)
        {
            write(row, 0, access_columns(before));
            write(row, PREV_ACTIVE, Cell(1));
        }
        if (local + 1 == count)
        {
            for (U unused = lane + 1; unused < ACCESS_EVENTS; ++unused)
            {
                write(row, (unused + 1) * STATE, next);
                write(row, EVENT_START + unused * EVENT, AccessEvent{});
            }
        }
        write(row, (lane + 1) * STATE, next);
        write(row, EVENT_START + lane * EVENT, values);
    }
    __device__ void origin(U global, Cut before, Cut after, const OriginEvent &event) const
    {
        constexpr U width = sizeof(OriginState) / sizeof(Cell);
        const U row = global - first;
        write(row, 0, origin_columns(before));
        write(row, width, origin_columns(after));
        write(row, 2 * width, event);
    }
    __device__ Cell range(Cell value, U bits = 16) const
    {
        if (byte_counts)
        {
            const U slot = bits == 16
                               ? native_byte::slot(value, native_byte::U16Range)
                               : native_byte::slot((1u << bits) + value, native_byte::BitRange);
            const U same = __match_any_sync(__activemask(), slot);
            if ((threadIdx.x & 31) == U(__ffs(same) - 1))
            {
                atomicAdd(byte_counts + slot, __popc(same));
            }
        }
        return value;
    }
    __device__ Cell difference(Word low, Word high, Cell (&equal)[2]) const
    {
        equal[0] = (low >> 32) == (high >> 32);
        equal[1] = (low >> 16) == (high >> 16);
        const U shift = equal[1] ? 0 : equal[0] ? 16 : 32;
        return range(Cell(high >> shift) - Cell(low >> shift) - 1);
    }
    __device__ Cell difference(U low, U high, Cell &equal_high) const
    {
        equal_high = (low >> 16) == (high >> 16);
        return range(equal_high ? Cell(high) - Cell(low) - 1 : (high >> 16) - (low >> 16) - 1);
    }
};

__device__ void order_access(Writer writer, AccessEvent &event, Cut before, Cut after)
{
    if (before.step == after.step)
    {
        event.cmp = 2;
        event.delta = writer.range(after.site - before.site - 1);
    }
    else
    {
        event.delta = writer.difference(before.step, after.step, event.cmp);
    }
}

__device__ void write_exit(Writer writer, U i, Cut pre)
{
    if (!writer.in_range(i))
        return;
    OriginEvent row{};
    row.gap_exit = 1;
    row.byte_a = writer.difference(pre.addr, pre.upper, row.cmp);
    const auto closed = after_exit(pre);
    writer.origin(i, pre, closed, row);
}

__global__ void expand_origins(const Segment *segments, U count, U begin, U finish,
                               const U *offsets, const Image *image, const Effect *effects,
                               Writer writer)
{
    const U i = begin + index();
    if (i >= finish)
        return;
    const Segment s = segments[i];
    const Image entry = image[s.image];
    U out = offsets[i];
    const auto first = first_of_segment(s, image, effects);
    Cut prev = i == 0 ? Cut{} : first_of_segment(segments[i - 1], image, effects);
    if (exit_before(segments, image, i))
    {
        write_exit(writer, out++, prev);
        prev = after_exit(prev);
    }
    if (writer.in_range(out))
    {
        OriginEvent event{};
        event.byte_a = writer.difference(prev.addr, s.addr, event.cmp);
        word(event.lower, entry.lower);
        word(event.initial, entry.value);
        word(event.step, first.step);
        event.site = first.site;
        word(event.after, first.after);
        if (is_gap(entry))
        {
            writer.range(Cell(s.addr) >> 3, 13);
            writer.range(Cell(s.addr >> 16));
            writer.range(Cell(s.addr >> 32));
            if (i != 0 && segments[i - 1].image == s.image)
                event.gap_reuse = 1;
            else
            {
                event.gap_enter = 1;
                event.byte_b = writer.difference(entry.lower, s.addr, event.cmp_lower);
            }
        }
        else
            event.static_init = 1;
        const auto effect = effects[s.first];
        if (effect.kind() == Effect::IMPORT)
            event.hint = 1;
        else
        {
            event.write = effect.kind();
            word(event.before, effect.before(entry.value));
        }
        writer.origin(out, prev, first, event);
    }
    if (i + 1 == count && is_gap(entry))
        write_exit(writer, offsets[count] - 1, first);
}

__device__ void write_first(Writer writer, U out, Cut prior_segment, Cut first)
{
    AccessEvent event{};
    event.first = 1;
    // RamFirst carries the authenticated predecessor address, with no Byte lookup.
    word(event.before, prior_segment.addr);
    writer.access(out, prior_segment, first, event);
}

// Hints are already part of the sorted stream. Consecutive records determine
// the Access cut directly; a peer tail needs just one preceding record.
__global__ void expand_accesses(const Effect *effects, U base, Writer writer)
{
    const U local = index();
    if (local >= writer.count)
        return;
    const U row = writer.first + local;
    const U i = row - base;
    const auto effect = effects[i];
    const auto after = with_access(Cut{effect.address(), 0, 0, 0, 0, 0}, effect);
    Cut before{0, 0xffffffffu, 0, 0, 0xffffu, 0};
    if (row)
    {
        const auto prior = effects[i - 1];
        before = with_access(Cut{prior.address(), 0, 0, 0, 0, 0}, prior);
    }
    if (before.addr != after.addr)
        write_first(writer, row, before, after);
    else
    {
        AccessEvent event{};
        event.access = 1;
        event.write = effect.kind();
        word(event.before, effect.before(before.after));
        order_access(writer, event, before, after);
        writer.access(row, before, after, event);
    }
}

__global__ void expand_padding(Cut end, Writer writer, bool origin)
{
    if (origin)
    {
        writer.origin(writer.first + writer.count, end, end, {});
        writer.origin(writer.first + writer.count + 1, end, end, {});
    }
    else
    {
        const U live_rows = (writer.count + ACCESS_EVENTS - 1) / ACCESS_EVENTS;
        const auto cut = access_columns(end);
        for (U row = live_rows; row <= live_rows + 1; ++row)
        {
            for (U i = 0; i <= ACCESS_EVENTS; ++i)
                writer.write(row, i * Writer::STATE, cut);
            for (U i = 0; i < ACCESS_EVENTS; ++i)
                writer.write(row, Writer::EVENT_START + i * Writer::EVENT, AccessEvent{});
            const bool prev_active = row == live_rows && writer.count % ACCESS_EVENTS == 0;
            writer.write(row, Writer::PREV_ACTIVE, Cell(prev_active));
        }
    }
}
} // namespace

extern "C" cudaError_t native_ram_scan(void *temp, size_t *bytes, const U *input, U *output,
                                       int count, cudaStream_t stream)
{
    return cub::DeviceScan::ExclusiveSum(temp, *bytes, input, output, count, stream);
}

extern "C" cudaError_t native_ram_mark(const Word *addresses, const U *indices, const Effect *input,
                                       Effect *effects, U count, U *masks, U *sizes, U *invalid,
                                       cudaStream_t stream)
{
    mark_addresses<<<blocks(count), BLOCK, 0, stream>>>(addresses, indices, input, effects, count,
                                                         masks, sizes, invalid);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_segments(const Effect *effects, U count, const U *masks,
                                           const U *prefix, Segment *segments, U segment_count,
                                           const Image *image, U image_count, U *access, U *origin,
                                           U *image_used, U *invalid, cudaStream_t stream)
{
    gather_access_groups<<<blocks(count), BLOCK, 0, stream>>>(
        effects, masks, prefix, count, segments, segment_count, access, invalid);
    if (const auto error = cudaGetLastError(); error != cudaSuccess)
        return error;
    locate_images<<<blocks(segment_count), BLOCK, 0, stream>>>(
        segments, segment_count, image, image_count, effects, invalid);
    if (const auto error = cudaGetLastError(); error != cudaSuccess)
        return error;
    count_rows<<<blocks(segment_count + 1), BLOCK, 0, stream>>>(
        segments, segment_count, image, origin, image_used);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_cuts(const Segment *segments, U segments_count, const U *offsets,
                                       const Image *image, const Effect *effects, U capacity,
                                       U tail_split, U units, Unit *cuts, bool origin,
                                       cudaStream_t stream)
{
    if (units == 0)
        return cudaSuccess;
    extract_cuts<<<blocks(units), BLOCK, 0, stream>>>(
        segments, segments_count, offsets, image, effects, capacity, tail_split, units, cuts,
        origin);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_expand(const Segment *segments, U segments_count,
                                         const U *offsets, const Image *image,
                                         const Effect *effects, Unit first, Unit last, U base,
                                         U first_row, U rows, const U *columns, uint8_t *data,
                                         U *byte_counts, bool padding, bool origin,
                                         cudaStream_t stream)
{
    if (rows == 0)
        return cudaSuccess;
    const Writer writer{first_row, rows, columns, data, byte_counts};
    const U finish = last.segment + 1;
    if (origin && finish > first.segment)
    {
        expand_origins<<<blocks(finish - first.segment), BLOCK, 0, stream>>>(
            segments, segments_count, first.segment, finish, offsets, image, effects, writer);
        if (const auto error = cudaGetLastError(); error != cudaSuccess)
            return error;
    }
    if (!origin)
    {
        expand_accesses<<<blocks(rows), BLOCK, 0, stream>>>(effects, base, writer);
        if (const auto error = cudaGetLastError(); error != cudaSuccess)
            return error;
    }
    if (padding)
        expand_padding<<<1, 1, 0, stream>>>(last.end, writer, origin);
    return cudaGetLastError();
}
