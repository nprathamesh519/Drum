#pragma once

#include <array>
#include <atomic>
#include <cstddef>

namespace gesturedrum
{

/**
 * Wait-free Single-Producer / Single-Consumer (SPSC) lock-free ring buffer.
 *
 * Capacity must be a power of 2 >= 2. One slot is kept empty to distinguish
 * full vs empty states without locks.
 */
template <typename T, size_t Capacity>
class LockFreeQueue
{
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "LockFreeQueue Capacity must be a power of 2 >= 2");

public:
    LockFreeQueue() = default;
    LockFreeQueue(const LockFreeQueue&) = delete;
    LockFreeQueue& operator=(const LockFreeQueue&) = delete;

    /** Producer-only: pushes an item without locking or allocating. */
    bool push(const T& item) noexcept
    {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t nextHead = (head + 1) & kMask;
        if (nextHead == tail_.load(std::memory_order_acquire))
        {
            overflowCount_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        buffer_[head] = item;
        head_.store(nextHead, std::memory_order_release);
        return true;
    }

    /** Consumer-only (audio thread): pops one item if available. */
    bool pop(T& outItem) noexcept
    {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire))
            return false;

        outItem = buffer_[tail];
        tail_.store((tail + 1) & kMask, std::memory_order_release);
        return true;
    }

    size_t approximateSize() const noexcept
    {
        const size_t head = head_.load(std::memory_order_acquire);
        const size_t tail = tail_.load(std::memory_order_acquire);
        return (head - tail) & kMask;
    }

    uint64_t getOverflowCount() const noexcept
    {
        return overflowCount_.load(std::memory_order_relaxed);
    }

    void reset() noexcept
    {
        head_.store(0, std::memory_order_relaxed);
        tail_.store(0, std::memory_order_relaxed);
        overflowCount_.store(0, std::memory_order_relaxed);
    }

    static constexpr size_t maxUsableCapacity() noexcept { return Capacity - 1; }

private:
    static constexpr size_t kMask = Capacity - 1;

    alignas(64) std::atomic<size_t> head_ { 0 };
    alignas(64) std::atomic<size_t> tail_ { 0 };
    std::atomic<uint64_t> overflowCount_ { 0 };
    std::array<T, Capacity> buffer_ {};
};

} // namespace gesturedrum
