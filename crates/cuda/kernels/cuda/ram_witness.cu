#include "native_byte_counts.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <stdint.h>

namespace
{
struct alignas(16) Effect
{
    uint64_t key, val;
};
static_assert(sizeof(Effect) == 16);

constexpr unsigned RAM_BUCKETS = 128;
constexpr unsigned ADDRESS_BITS = 29;
constexpr unsigned BUCKET_ADDRESS_BITS = 22;
constexpr unsigned BLOCK = 256;

__device__ unsigned address_bucket(const int *offsets, unsigned position)
{
    unsigned lo = 0, hi = RAM_BUCKETS;
    while (lo + 1 < hi)
    {
        const unsigned mid = (lo + hi) / 2;
        if (unsigned(offsets[mid]) <= position)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

__global__ void record_addresses(const Effect *records, const int *offsets, uint32_t *keys, unsigned count)
{
    __shared__ unsigned first_bucket;
    if (threadIdx.x == 0)
        first_bucket = address_bucket(offsets, blockIdx.x * blockDim.x);
    __syncthreads();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        const unsigned bucket =
            i < unsigned(offsets[first_bucket + 1]) ? first_bucket : address_bucket(offsets, i);
        keys[i] = (bucket << BUCKET_ADDRESS_BITS) | (records[i].key >> 42);
    }
}

struct ReplayTile
{
    const Effect *source;
    unsigned target, count, bucket;
};

__global__ void replay_assemble(const ReplayTile *tiles, Effect *records, uint32_t *keys)
{
    const auto tile = tiles[blockIdx.x];
    for (unsigned i = threadIdx.x; i < tile.count; i += blockDim.x)
    {
        const auto record = tile.source[i];
        const unsigned target = tile.target + i;
        records[target] = record;
        keys[target] = (tile.bucket << BUCKET_ADDRESS_BITS) | (record.key >> 42);
    }
}
} // namespace

extern "C" cudaError_t native_ram_assemble(const ReplayTile *tiles, unsigned count, Effect *records,
                                           uint32_t *keys, cudaStream_t stream)
{
    replay_assemble<<<count, BLOCK, 0, stream>>>(tiles, records, keys);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_sort(void *temp, size_t *temp_size, Effect *records, Effect *alternate,
                                       int count, const int *offsets, uint32_t *keys_in, uint32_t *keys_out,
                                       int *selector, cudaStream_t stream)
{
    if (temp && offsets)
    {
        record_addresses<<<(count + BLOCK - 1) / BLOCK, BLOCK, 0, stream>>>(records, offsets, keys_in, count);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess)
            return status;
    }
    cub::DoubleBuffer<uint32_t> keys(keys_in, keys_out);
    cub::DoubleBuffer<Effect> values(records, alternate);
    // Equal addresses retain the producer's (step, site) order.
    const auto status =
        cub::DeviceRadixSort::SortPairs(temp, *temp_size, keys, values, count, 0, ADDRESS_BITS, stream);
    if (status == cudaSuccess && temp)
        *selector = values.selector;
    return status;
}

namespace
{
using U = uint32_t;
enum : U
{
    HasPrev = 1,
    InGap = 2,
    HasImport = 4,
    Accessed = 8
};
constexpr U IMPORT_SITE = 256;
constexpr U ACCESS_EVENTS = 4;
struct Hint
{
    U addr_word, step, value;
};
struct Image
{
    U lower, upper, value;
};
struct Cut
{
    U addr, step, after, upper, site, flags;
};
struct Unit
{
    Cut end;
    U segment, effect;
};
struct AccessGroup
{
    U addr, first;
};
struct Segment
{
    U addr, first, end, hint, image;
};
struct TailOrigin
{
    U segment, effect, group;
};
static_assert(sizeof(Unit) == 32 && sizeof(Segment) == 20);

constexpr U NOT_FOUND = UINT32_MAX;
constexpr U blocks(U n) { return (n + BLOCK - 1) / BLOCK; }
__device__ U index() { return blockIdx.x * blockDim.x + threadIdx.x; }

__global__ void mark_addresses(const U *addresses, U count, U *masks, U *sizes)
{
    const U i = index();
    const U mask = __ballot_sync(0xffffffffu, i < count && (i == 0 || addresses[i] != addresses[i - 1]));
    if ((i & 31) == 0 && i < count)
    {
        masks[i >> 5] = mask;
        sizes[i >> 5] = __popc(mask);
    }
    if (i == 0)
        sizes[(count + 31) >> 5] = 0;
}

__device__ U access_group(U i, U mask, const U *prefix)
{
    return prefix[i >> 5] + __popc(mask & (0xffffffffu >> (31 - (i & 31)))) - 1;
}

__global__ void gather_access_groups(const U *addresses, const U *masks, const U *prefix, U count,
                                     AccessGroup *groups)
{
    const U i = index();
    if (i >= count)
        return;
    const U mask = masks[i >> 5];
    if ((mask >> (i & 31)) & 1u)
        groups[access_group(i, mask, prefix)] = {addresses[i] << 2, i};
}

constexpr U MERGE_ITEMS = 16;

__global__ void merge_hint_origins(const Hint *imports, U import_count, const AccessGroup *groups,
                                U group_count, U *positions, U *group_import, U *missing)
{
    const U tile = index();
    if (tile == 0)
        missing[import_count] = 0;
    const U diagonal = tile * MERGE_ITEMS;
    if (diagonal >= group_count + import_count)
        return;
    U lo = diagonal > import_count ? diagonal - import_count : 0;
    U hi = min(diagonal, group_count);
    while (lo < hi)
    {
        const U mid = (lo + hi) / 2;
        const U imported = diagonal - mid;
        // Equal addresses visit the access group before the import.
        if (imported && (imports[imported - 1].addr_word << 2) >= groups[mid].addr)
            lo = mid + 1;
        else
            hi = mid;
    }
    U g = lo, i = diagonal - lo;
    const U end = min(diagonal + MERGE_ITEMS, group_count + import_count);
    for (U at = diagonal; at < end; ++at)
    {
        if (g < group_count && (i == import_count || groups[g].addr <= (imports[i].addr_word << 2)))
        {
            group_import[g++] = i;
        }
        else
        {
            const bool matched = g && groups[g - 1].addr == (imports[i].addr_word << 2);
            positions[i] = g - unsigned(matched);
            missing[i] = !matched;
            ++i;
        }
    }
}

__global__ void merge_groups(const AccessGroup *groups, U group_count, U effect_count,
                             const Hint *imports, U import_count, const U *missing, const U *prefix,
                             const U *positions, const U *group_import, U *group_to_segment,
                             Segment *segments, U segment_count, U *access_offsets)
{
    const U i = index();
    if (i == 0)
        access_offsets[segment_count] = effect_count + import_count;
    if (i < group_count)
    {
        const auto group = groups[i];
        const U lo = group_import[i];
        const U dest = i + prefix[lo];
        access_offsets[dest] = group.first + lo;
        group_to_segment[i] = dest;
        const U import = lo < import_count && (imports[lo].addr_word << 2) == group.addr ? lo : NOT_FOUND;
        const U end = i + 1 == group_count ? effect_count : groups[i + 1].first;
        segments[dest] = {group.addr, group.first, end, import, 0};
    }
    if (i < import_count && missing[i])
    {
        const U before = positions[i];
        const U first = before == group_count ? effect_count : groups[before].first;
        access_offsets[before + prefix[i]] = first + i;
        segments[before + prefix[i]] = {imports[i].addr_word << 2, first, first, i, 0};
    }
}

__device__ bool is_gap(Image entry) { return entry.lower != entry.upper; }

__global__ void locate_images(Segment *segments, U count, const Image *image, U images,
                              const Hint *hints, const Effect *effects, U *invalid)
{
    const U i = index();
    if (i >= count)
        return;
    const U addr = segments[i].addr;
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
        atomicExch(invalid, 1);
        return;
    }
    const Segment s = segments[i];
    if (s.hint != NOT_FOUND &&
        (!is_gap(image[lo]) || (s.first != s.end && U(effects[s.first].key >> 10) <= hints[s.hint].step)))
    {
        segments[i].image = NOT_FOUND;
        atomicExch(invalid, 1);
        return;
    }
    segments[i].image = lo;
}

__device__ bool exit_before(const Segment *segments, const Image *image, U i)
{
    return i != 0 && segments[i - 1].image != NOT_FOUND && segments[i - 1].image != segments[i].image &&
           is_gap(image[segments[i - 1].image]);
}

__global__ void count_rows(const Segment *segments, U count, const Image *image, U *origin, U *image_used)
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

__device__ Cut with_hint(Cut state, Hint hint)
{
    state.after = hint.value;
    state.step = hint.step;
    state.site = IMPORT_SITE;
    state.flags |= HasImport;
    return state;
}

__device__ Cut with_access(Cut state, Effect effect)
{
    state.step = U(effect.key >> 10);
    state.site = U(effect.key >> 2) & 255;
    state.after = U(effect.val >> 32);
    state.flags |= Accessed;
    return state;
}

__device__ Cut after_exit(Cut state)
{
    state.upper = 0;
    state.flags &= ~InGap;
    return state;
}

__device__ Cut accessed(Segment s, Cut init, U i, const Effect *effects)
{
    Cut cut = with_access(init, effects[i]);
    if (s.hint != NOT_FOUND)
        cut.flags |= HasImport;
    return cut;
}

__device__ Cut end_of_segment(Segment s, const Image *image, const Hint *hints, const Effect *effects)
{
    const Cut init = initial(s, image[s.image]);
    if (s.first == s.end)
        return with_hint(init, hints[s.hint]);
    return accessed(s, init, s.end - 1, effects);
}

__device__ Cut first_of_segment(Segment s, const Image *image, const Hint *hints, const Effect *effects)
{
    const Cut init = initial(s, image[s.image]);
    if (s.hint != NOT_FOUND)
        return with_hint(init, hints[s.hint]);
    return with_access(init, effects[s.first]);
}

__global__ void extract_cuts(const Segment *segments, U segments_count, const U *offsets, const Image *image,
                             const Hint *imports, const Effect *effects, U capacity, U tail_split, U units, Unit *cuts,
                             bool origin)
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
            const auto previous = first_of_segment(segments[lo - 1], image, imports, effects);
            cuts[i] = {after_exit(previous), lo, 0};
            return;
        }
        const auto first = first_of_segment(s, image, imports, effects);
        cuts[i] = {local == has_exit ? first : after_exit(first), lo, 0};
        return;
    }
    const Cut init = initial(s, image[s.image]);
    const bool has_hint = s.hint != NOT_FOUND;
    if (has_hint && local == 0)
        cuts[i] = {with_hint(init, imports[s.hint]), lo, s.first};
    else
    {
        const U access = s.first + local - U(has_hint);
        cuts[i] = {accessed(s, init, access, effects), lo, access + 1};
    }
}

using Cell = uint16_t;
struct OriginState
{
    Cell addr[2], in_gap, upper[2];
};
struct OriginEvent
{
    Cell static_init, gap_enter, gap_reuse, gap_exit, hint, write, cmp, cmp_lower;
    Cell lower[2], initial[2], before[2], after[2], step[2], site, byte_a, byte_b, byte_c;
};
static_assert(sizeof(OriginState) == 5 * sizeof(Cell) && sizeof(OriginEvent) == 22 * sizeof(Cell));

struct AccessState
{
    Cell addr[2], step[2], site, after[2];
};
struct AccessEvent
{
    Cell first, access, write, cmp, delta, before[2];
};
static_assert(sizeof(AccessState) == 7 * sizeof(Cell) && sizeof(AccessEvent) == 7 * sizeof(Cell));

__device__ void word(Cell *dest, U value)
{
    dest[0] = value;
    dest[1] = value >> 16;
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
    static_assert(PREV_ACTIVE + 1 == 64);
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
            const U slot = bits == 16 ? native_byte::slot(value, native_byte::U16Range)
                                      : native_byte::slot((1u << bits) + value, native_byte::BitRange);
            const U same = __match_any_sync(__activemask(), slot);
            if ((threadIdx.x & 31) == U(__ffs(same) - 1))
            {
                atomicAdd(byte_counts + slot, __popc(same));
            }
        }
        return value;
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

__global__ void expand_origins(const Segment *segments, U count, U begin, U finish, const U *offsets,
                               const Image *image, const Hint *imports, const Effect *effects,
                               Writer writer)
{
    const U i = begin + index();
    if (i >= finish)
        return;
    const Segment s = segments[i];
    const Image entry = image[s.image];
    U out = offsets[i];
    const auto first = first_of_segment(s, image, imports, effects);
    Cut prev = i == 0 ? Cut{} : first_of_segment(segments[i - 1], image, imports, effects);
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
        const Cell quarter = Cell(s.addr) >> 2;
        if (i != 0 && segments[i - 1].image == s.image && is_gap(entry))
        {
            event.gap_reuse = 1;
            event.byte_b = writer.range(quarter, 14);
            event.byte_c = writer.range(s.addr >> 16, 15);
        }
        else if (is_gap(entry))
        {
            event.gap_enter = 1;
            event.byte_b = writer.difference(entry.lower, s.addr, event.cmp_lower);
            event.byte_c = writer.range(quarter, 14);
        }
        else
        {
            event.static_init = 1;
        }
        if (s.hint != NOT_FOUND)
            event.hint = 1;
        else
        {
            event.write = effects[s.first].key & 3;
            word(event.before, U(effects[s.first].val));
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
    event.delta = writer.difference(prior_segment.addr, first.addr, event.cmp);
    writer.access(out, prior_segment, first, event);
}

__device__ Segment access_segment(const Segment *segments, U index, TailOrigin tail)
{
    auto s = segments[index - tail.segment];
    s.first -= tail.effect;
    s.end -= tail.effect;
    return s;
}

__global__ void expand_hint_first(const Segment *segments, U begin, U finish, const U *offsets,
                                const Image *image, const Hint *hints, const Effect *effects,
                                TailOrigin tail, Writer writer)
{
    const U seg = begin + index();
    if (seg >= finish)
        return;
    const Segment s = access_segment(segments, seg, tail);
    if (s.hint == NOT_FOUND)
        return;
    const U out = offsets[seg - tail.segment];
    if (!writer.in_range(out))
        return;
    const Cut first = with_hint(initial(s, image[s.image]), hints[s.hint]);
    const Cut prior =
        seg == 0 ? Cut{0, 0xffffffffu, 0, 0, 0xffffu, 0} : end_of_segment(access_segment(segments, seg - 1, tail), image, hints, effects);
    write_first(writer, out, prior, first);
}

__global__ void expand_accesses(const Effect *effects, const U *masks, const U *prefix, const U *to_segment,
                                const Segment *segments, const U *offsets, const Image *image,
                                const Hint *imports, U first, U end, TailOrigin tail, Writer writer)
{
    const U i = first + index();
    if (i >= end)
        return;
    const U seg = to_segment[access_group(i, masks[i >> 5], prefix) - tail.group];
    const Segment s = access_segment(segments, seg, tail);
    const bool has_hint = s.hint != NOT_FOUND;
    const U out = offsets[seg - tail.segment] + U(has_hint) + i - s.first;
    const Cut init = initial(s, image[s.image]);
    const Cut before = i != s.first ? accessed(s, init, i - 1, effects) :
        has_hint ? with_hint(init, imports[s.hint]) : init;
    const Effect effect = effects[i];
    const Cut after = with_access(before, effect);
    if (i == s.first && !has_hint)
    {
        const Cut prior =
            seg == 0 ? Cut{0, 0xffffffffu, 0, 0, 0xffffu, 0}
                     : end_of_segment(access_segment(segments, seg - 1, tail), image, imports, effects);
        write_first(writer, out, prior, after);
    }
    else
    {
        AccessEvent event{};
        event.access = 1;
        event.write = effect.key & 3;
        word(event.before, U(effect.val));
        order_access(writer, event, before, after);
        writer.access(out, before, after, event);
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
            writer.write(row, Writer::PREV_ACTIVE, Cell(row == live_rows && writer.count % ACCESS_EVENTS == 0));
        }
    }
}
} // namespace

extern "C" cudaError_t native_ram_scan(void *temp, size_t *bytes, const U *input, U *output, int count,
                                       cudaStream_t stream)
{
    return cub::DeviceScan::ExclusiveSum(temp, *bytes, input, output, count, stream);
}

extern "C" cudaError_t native_ram_mark(const U *addresses, U count, U *masks, U *sizes, cudaStream_t stream)
{
    if (count == 0) return cudaSuccess;
    mark_addresses<<<blocks(count), BLOCK, 0, stream>>>(addresses, count, masks, sizes);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_groups(const U *addresses, const U *masks, const U *prefix, U count,
                                         AccessGroup *groups, cudaStream_t stream)
{
    if (count == 0) return cudaSuccess;
    gather_access_groups<<<blocks(count), BLOCK, 0, stream>>>(addresses, masks, prefix, count, groups);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_match(const Hint *imports, U imports_count, const AccessGroup *groups,
                                        U groups_count, U *positions, U *group_import, U *missing,
                                        cudaStream_t stream)
{
    const U tiles = (imports_count + groups_count + MERGE_ITEMS - 1) / MERGE_ITEMS;
    merge_hint_origins<<<blocks(tiles ? tiles : 1), BLOCK, 0, stream>>>(
        imports, imports_count, groups, groups_count, positions, group_import, missing);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_segments(const AccessGroup *groups, U group_count, const Effect *effects,
                                           U effect_count, const Hint *imports, U import_count,
                                           const U *missing, const U *prefix, const U *positions,
                                           const U *group_import, U *group_to_segment, Segment *segments,
                                           U segment_count, const Image *image, U image_count, U *access,
                                           U *origin, U *image_used, U *invalid, cudaStream_t stream)
{
    const U merge_count = group_count > import_count ? group_count : import_count;
    merge_groups<<<blocks(merge_count ? merge_count : 1), BLOCK, 0, stream>>>(
        groups, group_count, effect_count, imports, import_count, missing, prefix, positions,
        group_import, group_to_segment, segments, segment_count, access);
    if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
    if (segment_count != 0)
    {
        locate_images<<<blocks(segment_count), BLOCK, 0, stream>>>(
            segments, segment_count, image, image_count, imports, effects, invalid);
        if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
    }
    count_rows<<<blocks(segment_count + 1), BLOCK, 0, stream>>>(segments, segment_count, image, origin,
                                                                image_used);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_cuts(const Segment *segments, U segments_count, const U *offsets,
                                       const Image *image, const Hint *imports, const Effect *effects,
                                       U capacity, U tail_split, U units, Unit *cuts, bool origin, cudaStream_t stream)
{
    if (units == 0) return cudaSuccess;
    extract_cuts<<<blocks(units), BLOCK, 0, stream>>>(segments, segments_count, offsets, image, imports,
                                                      effects, capacity, tail_split, units, cuts, origin);
    return cudaGetLastError();
}

extern "C" cudaError_t native_ram_expand(const Segment *segments, U segments_count, const U *offsets,
                                         const Image *image, const Hint *imports, const Effect *effects,
                                         const U *masks, const U *prefix, const U *to_segment, Unit first,
                                         Unit last, TailOrigin tail, U first_row, U rows, const U *columns,
                                         uint8_t *data, U *byte_counts, bool padding, bool origin,
                                         cudaStream_t stream)
{
    if (rows == 0) return cudaSuccess;
    const Writer writer{first_row, rows, columns, data, byte_counts};
    const U finish = last.segment + 1;
    if (origin && finish > first.segment)
    {
        expand_origins<<<blocks(finish - first.segment), BLOCK, 0, stream>>>(
            segments, segments_count, first.segment, finish, offsets, image, imports, effects, writer);
        if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
    }
    if (!origin)
    {
        if (finish > first.segment)
        {
            expand_hint_first<<<blocks(finish - first.segment), BLOCK, 0, stream>>>(
            segments, first.segment, finish, offsets, image, imports, effects, tail, writer);
            if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
        }
        if (last.effect > first.effect)
        {
            expand_accesses<<<blocks(last.effect - first.effect), BLOCK, 0, stream>>>(
                effects, masks, prefix, to_segment, segments, offsets, image, imports,
                first.effect - tail.effect, last.effect - tail.effect, tail, writer);
            if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
        }
    }
    if (padding)
        expand_padding<<<1, 1, 0, stream>>>(last.end, writer, origin);
    return cudaGetLastError();
}
