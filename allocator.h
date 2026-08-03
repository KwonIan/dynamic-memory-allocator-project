#ifndef ALLOCATOR_H
#define ALLOCATOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Allocator state.
 *
 * The structure is intentionally opaque outside allocator.c so callers cannot
 * modify the arena metadata or segregated free-list heads directly. Each
 * allocator instance owns one independent memory arena, and a pointer returned
 * by one instance must be passed back to that same instance for free, realloc,
 * or usable-size queries.
 */
typedef struct allocator allocator_t;

/**
 * Create a new allocator and reserve its arena.
 *
 * The requested arena size is combined with the allocator's internal control
 * structure and rounded up to the system page size before the mapping is
 * created. The arena is initialized as one large free block surrounded by
 * allocated prologue and epilogue sentinels.
 *
 * @param arena_bytes Minimum number of bytes requested for the allocator's
 *                    block arena. The final usable arena may be larger because
 *                    the mapping is page-aligned.
 *
 * @return A pointer to the initialized allocator, or NULL if arena_bytes is
 *         zero, an arithmetic overflow is detected, the page size cannot be
 *         determined, or the operating-system mapping fails.
 */
allocator_t *allocator_create(size_t arena_bytes);

/**
 * Release an allocator's complete mapping.
 *
 * The allocator state and its block arena live in the same mapping, so this
 * operation releases both at once. Every outstanding pointer obtained from
 * this allocator becomes invalid immediately after the call.
 *
 * @param allocator Allocator to destroy. Passing NULL has no effect.
 */
void allocator_destroy(allocator_t *allocator);

/**
 * Allocate a block with at least the requested payload capacity.
 *
 * The request is expanded to include the block header and footer, rounded up
 * to 16-byte alignment, and raised to the minimum block size when necessary.
 * The allocator searches the relevant segregated free list and larger classes
 * using first fit. A larger free block is split when the remainder can hold a
 * complete free block.
 *
 * @param allocator Allocator that owns the arena.
 * @param size      Number of payload bytes requested.
 *
 * @return A 16-byte-aligned payload pointer, or NULL when allocator is NULL,
 *         size is zero, the adjusted size overflows, or no free block is large
 *         enough.
 */
void *allocator_malloc(allocator_t *allocator, size_t size);

/**
 * Allocate a zero-initialized array.
 *
 * The function first checks whether count * size would overflow size_t. The
 * resulting byte count is then allocated through allocator_malloc and cleared
 * with memset.
 *
 * @param allocator Allocator that owns the arena.
 * @param count     Number of array elements.
 * @param size      Size of each array element in bytes.
 *
 * @return A zero-filled payload pointer, or NULL on multiplication overflow or
 *         allocation failure.
 */
void *allocator_calloc(allocator_t *allocator, size_t count, size_t size);

/**
 * Change the payload capacity of an existing allocation.
 *
 * The allocator handles the request in the following order:
 *
 * 1. A NULL pointer is treated as a new allocation.
 * 2. A zero size frees the existing allocation and returns NULL.
 * 3. A smaller request is handled in place, splitting off a free remainder
 *    when that remainder is large enough.
 * 4. A larger request first attempts to consume the adjacent free block on the
 *    right.
 * 5. If in-place growth is impossible, a new block is allocated, the existing
 *    payload is copied, and the old block is freed.
 *
 * If the fallback allocation fails, the original allocation remains valid and
 * unchanged.
 *
 * @param allocator Allocator that owns ptr.
 * @param ptr       Existing payload pointer, or NULL.
 * @param size      New payload size in bytes.
 *
 * @return The resized payload pointer, which may equal ptr; NULL for a zero-size
 *         request; or NULL on failure while leaving the original allocation
 *         intact.
 */
void *allocator_realloc(allocator_t *allocator, void *ptr, size_t size);

/**
 * Return an allocation to its owning allocator.
 *
 * The block is marked free, merged immediately with free physical neighbors,
 * and inserted at the head of the appropriate segregated free list.
 *
 * @param allocator Allocator that owns ptr.
 * @param ptr       Payload pointer returned by this allocator. Passing NULL has
 *                  no effect. Any other invalid pointer triggers an assertion
 *                  in builds where assertions are enabled.
 */
void allocator_free(allocator_t *allocator, void *ptr);

/**
 * Report the payload capacity stored in an allocated block.
 *
 * The returned value is the block's total size minus its header and footer. It
 * may be larger than the original request because block sizes are aligned and
 * very small requests are raised to the minimum block size.
 *
 * @param allocator Allocator that owns ptr.
 * @param ptr       Allocated payload pointer.
 *
 * @return Usable payload bytes, or 0 when allocator or ptr is invalid.
 */
size_t allocator_usable_size(const allocator_t *allocator, const void *ptr);

/**
 * Verify the allocator's physical heap and segregated free lists.
 *
 * The checker validates sentinel blocks, alignment, block sizes, matching
 * headers and footers, complete coalescing, free-list membership, size-class
 * placement, bidirectional links, list termination, and agreement between the
 * number of physically free blocks and listed free blocks.
 *
 * @param allocator   Allocator to inspect.
 * @param diagnostics Stream that receives one line for each detected problem.
 *                    Pass NULL to perform the checks without printing details.
 *
 * @return true when every checked invariant holds; otherwise false.
 */
bool allocator_check(const allocator_t *allocator, FILE *diagnostics);

/**
 * Print the allocator's current block layout and free-list contents.
 *
 * Physical blocks are shown in address order with offsets relative to the
 * beginning of the arena. Each segregated list is then printed from head to
 * tail with the offset and size of every free block.
 *
 * @param allocator Allocator to inspect.
 * @param output    Destination stream. Passing NULL for either argument has no
 *                  effect.
 */
void allocator_dump(const allocator_t *allocator, FILE *output);

#ifdef __cplusplus
}
#endif

#endif /* ALLOCATOR_H */
