#define _DEFAULT_SOURCE

#include "allocator.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/*
 * Allocator layout
 * ----------------
 * allocator_create obtains one mmap region and divides it into two parts:
 *
 *   [allocator control structure][block arena]
 *
 * The control structure stores the mapping information and the heads of the
 * segregated free lists. The block arena contains the prologue sentinel,
 * ordinary allocated/free blocks, and the epilogue sentinel.
 *
 * Every ordinary block has the following boundary-tag layout:
 *
 *   allocated block
 *   [8-byte header][payload........................][8-byte footer]
 *
 *   free block
 *   [8-byte header][previous pointer][next pointer][unused space][8-byte footer]
 *
 * The header and footer contain the same packed value: the aligned total block
 * size plus the low allocation bit. Because every total block size is a
 * multiple of 16, the low four bits are available for flags.
 *
 * Free blocks are organized into size classes. A request begins its search in
 * the smallest class that can contain the adjusted block size and then scans
 * progressively larger classes. Blocks are inserted at the front of a class,
 * so insertion and removal remain constant-time operations.
 */

/* All returned payload addresses are multiples of 16 bytes. */
#define ALIGNMENT 16U

/* Headers and footers each store one size_t metadata word. */
#define WORD_SIZE sizeof(size_t)
#define BLOCK_OVERHEAD (2U * WORD_SIZE)

/* Number of segregated free-list heads stored in allocator_t. */
#define NUM_SIZE_CLASSES 16U

/* The least-significant metadata bit records whether a block is allocated. */
#define ALLOCATED_FLAG ((size_t)0x1)

/* Aligned block sizes leave the low four bits available for metadata flags. */
#define FLAG_MASK ((size_t)(ALIGNMENT - 1U))

/*
 * A block pointer refers to its header. The arena is positioned so that each
 * header is 8 bytes past a 16-byte boundary; therefore the payload immediately
 * following the header is 16-byte aligned.
 */
typedef struct block_header {
    size_t size_and_flags;
} block_header_t;

/*
 * When a block is free, the first two machine words of its payload hold the
 * links for a doubly linked segregated list. Allocated blocks may use these
 * bytes as ordinary payload.
 */
typedef struct free_links {
    block_header_t *prev;
    block_header_t *next;
} free_links_t;

/*
 * A free block must have room for its header, both free-list pointers, and its
 * footer. Round that total up to the allocator's alignment requirement.
 */
#define MIN_BLOCK_SIZE                                                        \
    (((BLOCK_OVERHEAD + sizeof(free_links_t) + ALIGNMENT - 1U) / ALIGNMENT) * \
     ALIGNMENT)

/*
 * The allocator state occupies the beginning of the mmap region. heap_begin
 * marks the first byte of the block arena; heap_size covers the complete arena,
 * including its padding and sentinels.
 */
struct allocator {
    void *mapping_base;
    size_t mapping_size;

    unsigned char *heap_begin;
    size_t heap_size;

    block_header_t *free_lists[NUM_SIZE_CLASSES];
};

/*
 * Round value upward to the next multiple of alignment.
 *
 * The result is written through result. The explicit overflow check prevents
 * the addition from wrapping when value is close to SIZE_MAX.
 */
static bool round_up(size_t value, size_t alignment, size_t *result) {
    const size_t remainder = value % alignment;

    /* value is already aligned, so no arithmetic is required. */
    if (remainder == 0U) {
        *result = value;
        return true;
    }

    const size_t increment = alignment - remainder;
    if (value > SIZE_MAX - increment) {
        return false;
    }

    *result = value + increment;
    return true;
}

/* Extract the aligned total block size while discarding all flag bits. */
static size_t block_size(const block_header_t *block) {
    return block->size_and_flags & ~FLAG_MASK;
}

/* Test the allocation flag stored in a block's metadata word. */
static bool block_is_allocated(const block_header_t *block) {
    return (block->size_and_flags & ALLOCATED_FLAG) != 0U;
}

/*
 * Locate a block's footer using the total size stored in its header.
 * The footer occupies the final metadata word of the block.
 */
static const size_t *block_footer_const(const block_header_t *block) {
    return (const size_t *)((const unsigned char *)block + block_size(block) -
                            WORD_SIZE);
}

/*
 * Write matching boundary tags for a block.
 *
 * size includes the header, payload area, and footer. The allocation flag is
 * packed into the low bit and the identical metadata value is written at both
 * boundaries so either physical neighbor can recover this block's size.
 */
static void write_block(block_header_t *block, size_t size, bool allocated) {
    const size_t metadata = size | (allocated ? ALLOCATED_FLAG : 0U);

    block->size_and_flags = metadata;
    *(size_t *)((unsigned char *)block + size - WORD_SIZE) = metadata;
}

/* Convert a header pointer into the payload address returned to the caller. */
static void *block_payload(block_header_t *block) {
    return (unsigned char *)block + WORD_SIZE;
}

/* Const-preserving version of block_payload. */
static const void *block_payload_const(const block_header_t *block) {
    return (const unsigned char *)block + WORD_SIZE;
}

/* Recover the block header immediately preceding a caller's payload pointer. */
static block_header_t *payload_block(void *payload) {
    return (block_header_t *)((unsigned char *)payload - WORD_SIZE);
}

/* Const-preserving version of payload_block. */
static const block_header_t *payload_block_const(const void *payload) {
    return (const block_header_t *)((const unsigned char *)payload - WORD_SIZE);
}

/*
 * Move forward through the physical heap by the current block's total size.
 * This operation is independent of the segregated free-list ordering.
 */
static block_header_t *next_physical_block(block_header_t *block) {
    return (block_header_t *)((unsigned char *)block + block_size(block));
}

/*
 * Move backward through the physical heap.
 *
 * The word immediately before block is the previous block's footer. Masking
 * out its flag bits yields the previous total size, which can be subtracted
 * from the current header address.
 */
static block_header_t *previous_physical_block(block_header_t *block) {
    const size_t previous_footer =
        *(const size_t *)((const unsigned char *)block - WORD_SIZE);
    const size_t previous_size = previous_footer & ~FLAG_MASK;

    return (block_header_t *)((unsigned char *)block - previous_size);
}

/* Interpret the beginning of a free block's payload as its list links. */
static free_links_t *free_links(block_header_t *block) {
    return (free_links_t *)block_payload(block);
}

/* Const-preserving version of free_links. */
static const free_links_t *free_links_const(const block_header_t *block) {
    return (const free_links_t *)block_payload_const(block);
}

/*
 * Return the first ordinary block in the arena.
 *
 * The first three words are alignment padding, the prologue header, and the
 * prologue footer. The first real block begins immediately afterward.
 */
static block_header_t *first_block(const allocator_t *allocator) {
    return (block_header_t *)(allocator->heap_begin + 3U * WORD_SIZE);
}

/* The epilogue header occupies the final word of the block arena. */
static block_header_t *epilogue_block(const allocator_t *allocator) {
    return (block_header_t *)(allocator->heap_begin + allocator->heap_size -
                              WORD_SIZE);
}

/*
 * Map a total block size to a segregated free-list index.
 *
 * Class 0 begins at MIN_BLOCK_SIZE. Each following class doubles the inclusive
 * upper bound. The final class absorbs every size above its lower classes.
 */
static size_t size_class_index(size_t size) {
    size_t index = 0U;
    size_t upper_bound = MIN_BLOCK_SIZE;

    while (index + 1U < NUM_SIZE_CLASSES && size > upper_bound) {
        /* Saturate at the last class instead of overflowing the bound. */
        if (upper_bound > SIZE_MAX / 2U) {
            return NUM_SIZE_CLASSES - 1U;
        }

        upper_bound *= 2U;
        ++index;
    }

    return index;
}

/*
 * Insert a free block at the front of its size class.
 *
 * The new block becomes the list head, its previous link is cleared, and the
 * former head is linked back to it. No physical heap metadata changes here;
 * the caller must already have marked the block free.
 */
static void insert_free_block(allocator_t *allocator, block_header_t *block) {
    const size_t index = size_class_index(block_size(block));
    block_header_t *old_head = allocator->free_lists[index];

    free_links(block)->prev = NULL;
    free_links(block)->next = old_head;

    if (old_head != NULL) {
        free_links(old_head)->prev = block;
    }

    allocator->free_lists[index] = block;
}

/*
 * Detach a known free block from its segregated list.
 *
 * The neighboring links are reconnected. If the block is the current head,
 * the allocator's head pointer is advanced instead. Clearing the removed
 * block's links helps expose stale-list usage while debugging.
 */
static void remove_free_block(allocator_t *allocator, block_header_t *block) {
    free_links_t *links = free_links(block);
    block_header_t *previous = links->prev;
    block_header_t *next = links->next;

    if (previous != NULL) {
        free_links(previous)->next = next;
    } else {
        const size_t index = size_class_index(block_size(block));
        allocator->free_lists[index] = next;
    }

    if (next != NULL) {
        free_links(next)->prev = previous;
    }

    links->prev = NULL;
    links->next = NULL;
}

/*
 * Merge a free block with any free physical neighbors.
 *
 * block itself must not yet be in a segregated list. Neighboring free blocks
 * are removed from their lists before their storage is absorbed. The function
 * writes one new pair of boundary tags covering the complete merged range and
 * returns the header of that range.
 */
static block_header_t *coalesce(allocator_t *allocator, block_header_t *block) {
    block_header_t *previous = previous_physical_block(block);
    block_header_t *next = next_physical_block(block);
    size_t merged_size = block_size(block);

    /* Absorb the previous physical block when it is free. */
    if (!block_is_allocated(previous)) {
        remove_free_block(allocator, previous);
        merged_size += block_size(previous);
        block = previous;
    }

    /* Absorb the next physical block when it is free. */
    if (!block_is_allocated(next)) {
        remove_free_block(allocator, next);
        merged_size += block_size(next);
    }

    write_block(block, merged_size, false);
    return block;
}

/*
 * Convert a requested payload size into the total block size required by the
 * allocator.
 *
 * The calculation adds both boundary tags, enforces MIN_BLOCK_SIZE so the
 * block could later become a valid free-list node, and rounds the result to a
 * multiple of ALIGNMENT. All additions are checked for overflow.
 */
static bool adjusted_block_size(size_t payload_size, size_t *adjusted_size) {
    if (payload_size == 0U) {
        *adjusted_size = 0U;
        return true;
    }

    if (payload_size > SIZE_MAX - BLOCK_OVERHEAD) {
        return false;
    }

    size_t required = payload_size + BLOCK_OVERHEAD;
    if (required < MIN_BLOCK_SIZE) {
        required = MIN_BLOCK_SIZE;
    }

    return round_up(required, ALIGNMENT, adjusted_size);
}

/*
 * Search the segregated lists for a block at least adjusted_size bytes long.
 *
 * Searching starts in the first size class that could hold the request. Within
 * each class, the function performs first fit and then continues into larger
 * classes only when necessary.
 */
static block_header_t *find_fit(allocator_t *allocator, size_t adjusted_size) {
    const size_t starting_class = size_class_index(adjusted_size);

    for (size_t i = starting_class; i < NUM_SIZE_CLASSES; ++i) {
        for (block_header_t *block = allocator->free_lists[i]; block != NULL;
             block = free_links(block)->next) {
            if (block_size(block) >= adjusted_size) {
                return block;
            }
        }
    }

    return NULL;
}

/*
 * Convert a selected free block into an allocated block.
 *
 * The block is first removed from its free list. If the unused tail can form a
 * complete free block, the selected range is split and the tail is inserted
 * into its own size class. Otherwise the complete original block is allocated
 * so no unusable fragment remains in the physical heap.
 */
static void *place_allocation(allocator_t *allocator,
                              block_header_t *block,
                              size_t adjusted_size) {
    const size_t original_size = block_size(block);
    const size_t remainder = original_size - adjusted_size;

    remove_free_block(allocator, block);

    if (remainder >= MIN_BLOCK_SIZE) {
        /* Mark the requested prefix allocated. */
        write_block(block, adjusted_size, true);

        /* Build a free block in the remaining suffix. */
        block_header_t *split =
            (block_header_t *)((unsigned char *)block + adjusted_size);
        write_block(split, remainder, false);
        insert_free_block(allocator, split);
    } else {
        /* Keep a sub-minimum remainder inside the allocated block. */
        write_block(block, original_size, true);
    }

    return block_payload(block);
}

/*
 * Check whether a header address can refer to an ordinary arena block.
 *
 * Valid ordinary blocks lie between first_block and the epilogue. The payload
 * address, one word after the header, must also satisfy the 16-byte alignment
 * contract.
 */
static bool block_address_in_heap(const allocator_t *allocator,
                                  const block_header_t *block) {
    const uintptr_t address = (uintptr_t)block;
    const uintptr_t first = (uintptr_t)first_block(allocator);
    const uintptr_t epilogue = (uintptr_t)epilogue_block(allocator);

    return address >= first && address < epilogue &&
           ((address + WORD_SIZE) % ALIGNMENT) == 0U;
}

/*
 * Validate a payload pointer before an operation reads or changes its block.
 *
 * The function checks alignment, arena range, block size, arena bounds,
 * allocation state, and agreement between the block's header and footer.
 */
static bool allocated_pointer_is_valid(const allocator_t *allocator,
                                       const void *ptr) {
    if (allocator == NULL || ptr == NULL ||
        ((uintptr_t)ptr % ALIGNMENT) != 0U) {
        return false;
    }

    const block_header_t *block = payload_block_const(ptr);
    if (!block_address_in_heap(allocator, block)) {
        return false;
    }

    const size_t size = block_size(block);
    const uintptr_t block_address = (uintptr_t)block;
    const uintptr_t epilogue_address = (uintptr_t)epilogue_block(allocator);

    if (size < MIN_BLOCK_SIZE || size % ALIGNMENT != 0U ||
        size > epilogue_address - block_address ||
        !block_is_allocated(block)) {
        return false;
    }

    return block->size_and_flags == *block_footer_const(block);
}

allocator_t *allocator_create(size_t arena_bytes) {
    if (arena_bytes == 0U) {
        return NULL;
    }

    /* Query the page size used to align the mmap length. */
    const long page_size_value = sysconf(_SC_PAGESIZE);
    if (page_size_value <= 0) {
        return NULL;
    }

    const size_t page_size = (size_t)page_size_value;
    if (page_size % ALIGNMENT != 0U) {
        return NULL;
    }

    /*
     * Place the allocator structure at the beginning of the mapping. Rounding
     * its size preserves 16-byte alignment for the following block arena.
     */
    size_t control_size = 0U;
    if (!round_up(sizeof(allocator_t), ALIGNMENT, &control_size) ||
        arena_bytes > SIZE_MAX - control_size) {
        return NULL;
    }

    /* Round the combined control structure and requested arena to full pages. */
    size_t mapping_size = 0U;
    if (!round_up(control_size + arena_bytes, page_size, &mapping_size)) {
        return NULL;
    }

    /*
     * Guarantee enough arena space for alignment padding, a prologue block,
     * one minimum-sized ordinary block, and the epilogue header.
     */
    const size_t minimum_heap_size = 4U * WORD_SIZE + MIN_BLOCK_SIZE;
    if (mapping_size - control_size < minimum_heap_size) {
        if (minimum_heap_size > SIZE_MAX - control_size ||
            !round_up(control_size + minimum_heap_size, page_size,
                      &mapping_size)) {
            return NULL;
        }
    }

    /* Reserve writable anonymous memory for the allocator and its arena. */
    void *mapping = mmap(NULL, mapping_size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
        return NULL;
    }

    /* Initialize the control structure stored at the front of the mapping. */
    allocator_t *allocator = (allocator_t *)mapping;
    allocator->mapping_base = mapping;
    allocator->mapping_size = mapping_size;
    allocator->heap_begin = (unsigned char *)mapping + control_size;
    allocator->heap_size = mapping_size - control_size;
    memset(allocator->free_lists, 0, sizeof(allocator->free_lists));

    /*
     * Initialize the physical arena as:
     *
     *   [padding][prologue header][prologue footer]
     *   [one initial free block........................]
     *   [epilogue header]
     *
     * The allocated sentinels let coalesce inspect both neighbors of every
     * ordinary block without separate beginning/end checks.
     */
    *(size_t *)(allocator->heap_begin) = 0U;

    block_header_t *prologue =
        (block_header_t *)(allocator->heap_begin + WORD_SIZE);
    write_block(prologue, 2U * WORD_SIZE, true);

    block_header_t *initial_free = first_block(allocator);
    block_header_t *epilogue = epilogue_block(allocator);
    const size_t initial_free_size =
        (size_t)((unsigned char *)epilogue - (unsigned char *)initial_free);

    write_block(initial_free, initial_free_size, false);
    epilogue->size_and_flags = ALLOCATED_FLAG;

    /* The initial free block becomes the sole entry in its size class. */
    insert_free_block(allocator, initial_free);

    return allocator;
}

void allocator_destroy(allocator_t *allocator) {
    if (allocator == NULL) {
        return;
    }

    /*
     * Save both values before unmapping because allocator itself resides inside
     * the region being released.
     */
    void *mapping_base = allocator->mapping_base;
    const size_t mapping_size = allocator->mapping_size;

    (void)munmap(mapping_base, mapping_size);
}

void *allocator_malloc(allocator_t *allocator, size_t size) {
    if (allocator == NULL || size == 0U) {
        return NULL;
    }

    /* Expand the payload request into an aligned total block size. */
    size_t adjusted_size = 0U;
    if (!adjusted_block_size(size, &adjusted_size)) {
        return NULL;
    }

    /* Search the matching size class and then progressively larger classes. */
    block_header_t *fit = find_fit(allocator, adjusted_size);
    if (fit == NULL) {
        return NULL;
    }

    /* Remove the selected free block, split it if useful, and return payload. */
    return place_allocation(allocator, fit, adjusted_size);
}

void *allocator_calloc(allocator_t *allocator, size_t count, size_t size) {
    /* Reject count * size before unsigned multiplication can wrap. */
    if (count != 0U && size > SIZE_MAX / count) {
        return NULL;
    }

    const size_t total = count * size;
    void *ptr = allocator_malloc(allocator, total);

    /* Only clear memory after allocation succeeds. */
    if (ptr != NULL) {
        memset(ptr, 0, total);
    }

    return ptr;
}

void allocator_free(allocator_t *allocator, void *ptr) {
    if (ptr == NULL) {
        return;
    }

    /* Reject misaligned, out-of-arena, already-free, or corrupted blocks. */
    if (!allocated_pointer_is_valid(allocator, ptr)) {
        assert(!"allocator_free received an invalid pointer");
        return;
    }

    block_header_t *block = payload_block(ptr);

    /* Mark the block free before inspecting neighboring allocation states. */
    write_block(block, block_size(block), false);

    /* Merge with adjacent free storage and list the resulting complete block. */
    block = coalesce(allocator, block);
    insert_free_block(allocator, block);
}

void *allocator_realloc(allocator_t *allocator, void *ptr, size_t size) {
    /* realloc(NULL, size) follows the ordinary allocation path. */
    if (ptr == NULL) {
        return allocator_malloc(allocator, size);
    }

    /* realloc(ptr, 0) releases the block and produces no replacement. */
    if (size == 0U) {
        allocator_free(allocator, ptr);
        return NULL;
    }

    /* Validate ptr before reading its metadata or payload capacity. */
    if (!allocated_pointer_is_valid(allocator, ptr)) {
        assert(!"allocator_realloc received an invalid pointer");
        return NULL;
    }

    size_t adjusted_size = 0U;
    if (!adjusted_block_size(size, &adjusted_size)) {
        return NULL;
    }

    block_header_t *block = payload_block(ptr);
    const size_t old_block_size = block_size(block);
    const size_t old_payload_size = old_block_size - BLOCK_OVERHEAD;

    /*
     * Shrink in place. When the tail is large enough to become a valid free
     * block, split it from the allocation, coalesce it with the following
     * block if possible, and insert the result into a free list.
     */
    if (adjusted_size <= old_block_size) {
        const size_t remainder = old_block_size - adjusted_size;

        if (remainder >= MIN_BLOCK_SIZE) {
            write_block(block, adjusted_size, true);

            block_header_t *split =
                (block_header_t *)((unsigned char *)block + adjusted_size);
            write_block(split, remainder, false);
            split = coalesce(allocator, split);
            insert_free_block(allocator, split);
        }

        return ptr;
    }

    /*
     * Attempt in-place growth by consuming the next physical block. Only the
     * right neighbor can be absorbed without moving the caller's payload.
     */
    block_header_t *next = next_physical_block(block);
    if (!block_is_allocated(next) &&
        old_block_size + block_size(next) >= adjusted_size) {
        const size_t combined_size = old_block_size + block_size(next);

        /* The neighboring free block stops existing as a separate list node. */
        remove_free_block(allocator, next);

        const size_t remainder = combined_size - adjusted_size;
        if (remainder >= MIN_BLOCK_SIZE) {
            /* Allocate the requested prefix and return the unused suffix. */
            write_block(block, adjusted_size, true);

            block_header_t *split =
                (block_header_t *)((unsigned char *)block + adjusted_size);
            write_block(split, remainder, false);
            insert_free_block(allocator, split);
        } else {
            /* Consume the full combined range when the tail would be too small. */
            write_block(block, combined_size, true);
        }

        return ptr;
    }

    /*
     * In-place growth failed. Allocate a separate block using the original
     * payload request, copy the portion valid in both blocks, and free the old
     * block only after the replacement succeeds.
     */
    void *replacement = allocator_malloc(allocator, size);
    if (replacement == NULL) {
        return NULL;
    }

    const size_t bytes_to_copy =
        old_payload_size < size ? old_payload_size : size;
    memcpy(replacement, ptr, bytes_to_copy);
    allocator_free(allocator, ptr);

    return replacement;
}

size_t allocator_usable_size(const allocator_t *allocator, const void *ptr) {
    if (!allocated_pointer_is_valid(allocator, ptr)) {
        return 0U;
    }

    /* Payload capacity is the total block size minus its two boundary tags. */
    return block_size(payload_block_const(ptr)) - BLOCK_OVERHEAD;
}

/* Write a checker diagnostic only when the caller supplied an output stream. */
static void report_error(FILE *stream, const char *message) {
    if (stream != NULL) {
        fprintf(stream, "allocator_check: %s\n", message);
    }
}

/*
 * Count how many times a physical free block appears across all free lists.
 *
 * traversal_limit bounds each list walk so a cycle cannot cause an infinite
 * loop. traversal_ok is cleared if a node points outside the arena or the
 * traversal exceeds that limit.
 */
static size_t count_occurrences_in_lists(const allocator_t *allocator,
                                         const block_header_t *target,
                                         size_t traversal_limit,
                                         bool *traversal_ok) {
    size_t occurrences = 0U;

    for (size_t i = 0U; i < NUM_SIZE_CLASSES; ++i) {
        size_t traversed = 0U;

        for (const block_header_t *node = allocator->free_lists[i]; node != NULL;
             node = free_links_const(node)->next) {
            if (++traversed > traversal_limit ||
                !block_address_in_heap(allocator, node)) {
                *traversal_ok = false;
                return occurrences;
            }

            if (node == target) {
                ++occurrences;
            }
        }
    }

    return occurrences;
}

bool allocator_check(const allocator_t *allocator, FILE *diagnostics) {
    if (allocator == NULL) {
        report_error(diagnostics, "allocator is NULL");
        return false;
    }

    bool valid = true;

    /*
     * At most heap_size / MIN_BLOCK_SIZE ordinary blocks can exist. A small
     * margin covers sentinels and gives all list walks a finite cycle bound.
     */
    const size_t max_blocks = allocator->heap_size / MIN_BLOCK_SIZE + 2U;

    /* Verify the fixed prologue header/footer pair. */
    const block_header_t *prologue =
        (const block_header_t *)(allocator->heap_begin + WORD_SIZE);
    if (block_size(prologue) != 2U * WORD_SIZE ||
        !block_is_allocated(prologue) ||
        prologue->size_and_flags != *block_footer_const(prologue)) {
        report_error(diagnostics, "bad prologue sentinel");
        valid = false;
    }

    /* Verify the zero-size allocated epilogue header. */
    const block_header_t *epilogue = epilogue_block(allocator);
    if (block_size(epilogue) != 0U || !block_is_allocated(epilogue)) {
        report_error(diagnostics, "bad epilogue sentinel");
        valid = false;
    }

    size_t physical_free_count = 0U;
    size_t physical_blocks = 0U;
    bool previous_was_free = false;

    /*
     * Walk every ordinary block in physical address order. This pass validates
     * each block's geometry and confirms that every free block appears exactly
     * once in the segregated lists.
     */
    for (const block_header_t *block = first_block(allocator); block != epilogue;) {
        if (++physical_blocks > max_blocks) {
            report_error(diagnostics, "physical heap walk did not terminate");
            valid = false;
            break;
        }

        if (!block_address_in_heap(allocator, block)) {
            report_error(diagnostics, "block address is outside the arena");
            valid = false;
            break;
        }

        const size_t size = block_size(block);
        const uintptr_t block_address = (uintptr_t)block;
        const uintptr_t epilogue_address = (uintptr_t)epilogue;

        if (size < MIN_BLOCK_SIZE || size % ALIGNMENT != 0U ||
            size > epilogue_address - block_address) {
            report_error(diagnostics, "invalid physical block size");
            valid = false;
            break;
        }

        if (block->size_and_flags != *block_footer_const(block)) {
            report_error(diagnostics, "block header and footer disagree");
            valid = false;
        }

        const bool is_free = !block_is_allocated(block);
        if (is_free) {
            ++physical_free_count;

            /* Immediate coalescing should prevent adjacent free blocks. */
            if (previous_was_free) {
                report_error(diagnostics,
                             "adjacent free blocks were not coalesced");
                valid = false;
            }

            bool traversal_ok = true;
            const size_t occurrences = count_occurrences_in_lists(
                allocator, block, max_blocks, &traversal_ok);

            if (!traversal_ok) {
                report_error(diagnostics,
                             "invalid pointer or cycle in a free list");
                valid = false;
            } else if (occurrences != 1U) {
                report_error(diagnostics,
                             "a free block is missing or duplicated in lists");
                valid = false;
            }
        }

        previous_was_free = is_free;
        block = (const block_header_t *)((const unsigned char *)block + size);
    }

    size_t listed_free_count = 0U;

    /*
     * Walk each segregated free list independently. This pass verifies node
     * addresses, sizes, allocation states, size-class placement, and both
     * directions of every list link.
     */
    for (size_t i = 0U; i < NUM_SIZE_CLASSES; ++i) {
        const block_header_t *expected_previous = NULL;
        size_t traversed = 0U;

        for (const block_header_t *node = allocator->free_lists[i]; node != NULL;) {
            if (++traversed > max_blocks) {
                report_error(diagnostics, "cycle detected in a free list");
                valid = false;
                break;
            }

            if (!block_address_in_heap(allocator, node)) {
                report_error(diagnostics, "free-list pointer is outside the arena");
                valid = false;
                break;
            }

            const size_t size = block_size(node);
            if (size < MIN_BLOCK_SIZE || size % ALIGNMENT != 0U ||
                (uintptr_t)node + size > (uintptr_t)epilogue) {
                report_error(diagnostics, "free-list node has invalid size");
                valid = false;
                break;
            }

            if (block_is_allocated(node)) {
                report_error(diagnostics, "allocated block appears in a free list");
                valid = false;
            }

            if (size_class_index(size) != i) {
                report_error(diagnostics, "free block is in the wrong size class");
                valid = false;
            }

            const free_links_t *links = free_links_const(node);
            if (links->prev != expected_previous) {
                report_error(diagnostics, "broken previous link in free list");
                valid = false;
            }

            if (links->next != NULL) {
                if (!block_address_in_heap(allocator, links->next)) {
                    report_error(diagnostics,
                                 "next free-list link is outside the arena");
                    valid = false;
                    break;
                }

                if (free_links_const(links->next)->prev != node) {
                    report_error(diagnostics,
                                 "free-list next/previous links disagree");
                    valid = false;
                }
            }

            ++listed_free_count;
            expected_previous = node;
            node = links->next;
        }
    }

    /* Both independent traversals must identify the same number of free blocks. */
    if (listed_free_count != physical_free_count) {
        report_error(diagnostics,
                     "physical free-block count differs from free-list count");
        valid = false;
    }

    return valid;
}

void allocator_dump(const allocator_t *allocator, FILE *output) {
    if (allocator == NULL || output == NULL) {
        return;
    }

    /* Print ordinary blocks in physical address order. */
    fprintf(output, "Physical heap (%zu bytes):\n", allocator->heap_size);

    const block_header_t *epilogue = epilogue_block(allocator);
    size_t index = 0U;

    for (const block_header_t *block = first_block(allocator); block != epilogue;
         block = (const block_header_t *)((const unsigned char *)block +
                                          block_size(block))) {
        fprintf(output, "  block %-3zu offset=%-8zu size=%-8zu %s\n", index,
                (size_t)((const unsigned char *)block - allocator->heap_begin),
                block_size(block),
                block_is_allocated(block) ? "allocated" : "free");
        ++index;
    }

    /* Print every segregated list from its head to its tail. */
    fprintf(output, "Segregated free lists:\n");
    for (size_t i = 0U; i < NUM_SIZE_CLASSES; ++i) {
        fprintf(output, "  class %-2zu:", i);

        for (const block_header_t *block = allocator->free_lists[i]; block != NULL;
             block = free_links_const(block)->next) {
            fprintf(output, " [offset=%zu size=%zu]",
                    (size_t)((const unsigned char *)block - allocator->heap_begin),
                    block_size(block));
        }

        fputc('\n', output);
    }
}
