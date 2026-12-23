#include <cassert>
#include <cstddef>
#include <cstdint>

#include "hix2_kir_persistent.h"

namespace {

struct alignas(32) Align32Tile {
    uint64_t words[4];
};

struct alignas(64) Align64Tile {
    uint64_t words[8];
};

struct alignas(256) Align256Tile {
    uint8_t bytes[256];
};

struct alignas(512) Align512Tile {
    uint8_t bytes[512];
};

struct alignas(64) MultiPageChunk {
    uint8_t bytes[1024]; // 4 pages at PageBytes=256
};

// Compile-time checks for Storage alignment and type acceptance/rejection.
using Pool256 = kir::KirPagePool<2048, 256>;
static_assert(Pool256::kStorageAlign == 256u);
static_assert(alignof(Pool256::Storage) == 256u);
static_assert(Pool256::supports_type<Align32Tile>());
static_assert(Pool256::supports_type<Align64Tile>());
static_assert(Pool256::supports_type<Align256Tile>());
static_assert(!Pool256::supports_type<Align512Tile>());

using Pool32 = kir::KirPagePool<1024, 32>;
static_assert(Pool32::kStorageAlign == 32u);
static_assert(alignof(Pool32::Storage) == 32u);
static_assert(Pool32::supports_type<Align32Tile>());
static_assert(!Pool32::supports_type<Align64Tile>());

using Pool512 = kir::KirPagePool<4096, 512>;
static_assert(Pool512::kStorageAlign == 256u);
static_assert(alignof(Pool512::Storage) == 256u);
static_assert(Pool512::supports_type<Align256Tile>());
static_assert(!Pool512::supports_type<Align512Tile>());

void test_storage_and_window_alignment() {
    Pool256::Storage pool{};
    auto h32 = Pool256::window<Align32Tile, 1>(pool);
    auto h64 = Pool256::window<Align64Tile, 3>(pool);
    auto h256 = Pool256::window<Align256Tile, 5>(pool);
    assert(reinterpret_cast<uintptr_t>(h32.ptr()) % 32u == 0u);
    assert(reinterpret_cast<uintptr_t>(h64.ptr()) % 64u == 0u);
    assert(reinterpret_cast<uintptr_t>(h256.ptr()) % 256u == 0u);

    Pool32::Storage pool32{};
    auto w32 = Pool32::window<Align32Tile, 3>(pool32);
    assert(reinterpret_cast<uintptr_t>(w32.ptr()) % 32u == 0u);
}

void test_scoped_cursor_bounds_and_no_wrap() {
    Pool256::Storage pool{};
    // Sentinel in page 0 so any wrap-to-zero bug would alias/clobber it.
    auto page0 = Pool256::window<uint32_t, 0>(pool);
    *page0.ptr() = 0xCAFEBABEu;

    Pool256::ScopedCursor cur(pool, 1u);
    assert(cur.can_acquire<MultiPageChunk>()); // needs 4 pages (1..4 <= 8)
    MultiPageChunk* c0 = cur.acquire<MultiPageChunk>();
    assert(c0 != nullptr);
    assert(reinterpret_cast<uintptr_t>(c0) % 64u == 0u);
    assert(cur.checkpoint() == 5u);
    assert(!cur.can_acquire<MultiPageChunk>()); // only 3 pages left (5..7)
    MultiPageChunk* c_oob = cur.acquire<MultiPageChunk>();
    assert(c_oob == nullptr);
    assert(cur.checkpoint() == Pool256::kNumPages);
    assert(cur.used_bytes() == Pool256::kTotalBytes);

    // Out-of-bounds constructor & restore must clamp and never wrap to page 0.
    Pool256::ScopedCursor oob_cur(pool, 99u);
    assert(oob_cur.checkpoint() == Pool256::kNumPages);
    assert(!oob_cur.can_acquire<Align32Tile>());
    assert(oob_cur.acquire<Align32Tile>() == nullptr);
    oob_cur.restore(77u);
    assert(oob_cur.checkpoint() == Pool256::kNumPages);
    assert(oob_cur.acquire<Align32Tile>() == nullptr);
    assert(*page0.cptr() == 0xCAFEBABEu);

    // Valid checkpoint/restore still works for remaining pages.
    Pool256::ScopedCursor rewind_cur(pool, 1u);
    const size_t mark = rewind_cur.checkpoint();
    assert(rewind_cur.acquire<Align256Tile>() != nullptr);
    rewind_cur.restore(mark);
    assert(rewind_cur.checkpoint() == 1u);
    assert(rewind_cur.acquire<MultiPageChunk>() != nullptr);
    assert(*page0.cptr() == 0xCAFEBABEu);
}

} // namespace

int main() {
    test_storage_and_window_alignment();
    test_scoped_cursor_bounds_and_no_wrap();
    return 0;
}
