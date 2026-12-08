#pragma once

#include <atomic>
#include <mutex>
#include <new>
#include <vector>
#include <deque>

#include "torch_npu/csrc/core/npu/npu_log.h"

namespace torch_npu {
namespace toolkit {
namespace profiler {
template <typename T> class RingBuffer {
public:
    RingBuffer()
        : is_inited_(false),
          is_quit_(false),
          read_index_(0),
          write_index_(0),
          idle_write_index_(0),
          capacity_(0),
          mask_(0),
          full_cnt_(0)
    {}

    ~RingBuffer()
    {
        UnInit();
    }

    void Init(size_t capacity)
    {
        std::lock_guard<std::mutex> lk(push_mtx_);
        capacity_ = capacity;
        mask_ = capacity_ - 1;
        data_queue_.resize(capacity);
        // Fully reset the logical cursors so Init is idempotent and does not
        // depend on a prior UnInit: ResetForForkChild leaves them (and any
        // copied slots) untouched, so a forked child that re-inits must start
        // from an empty ring.
        read_index_ = 0;
        write_index_ = 0;
        idle_write_index_ = 0;
        full_cnt_ = 0;
        is_inited_ = true;
        is_quit_ = false;
    }

    void UnInit()
    {
        std::lock_guard<std::mutex> lk(push_mtx_);
        UnInitLocked();
    }

    // Called from a pthread_atfork child handler. Only the forking thread
    // survives in the child, but push_mtx_ may have been copied while held by a
    // thread that no longer exists; placement-new it to a pristine state so the
    // child never blocks on an orphaned lock. The child also has no dumper
    // consumer, so mark the ring unusable: Push/Pop drop instead of filling a
    // queue nobody drains. No locking here: the child is single-threaded now.
    void ResetForForkChild()
    {
        new (&push_mtx_) std::mutex();
        is_inited_ = false;
        is_quit_ = true;
        // Zero the cursors too: Size() does not check is_inited_ (and Pop
        // short-circuits on it without advancing read_index_), so a fork that
        // left an inherited non-empty ring would make every `while (Size() !=
        // 0)` drain loop in the child spin forever.
        read_index_ = 0;
        write_index_ = 0;
        idle_write_index_ = 0;
        capacity_ = 0;
        mask_ = 0;
    }

    // Stops producers and atomically drains + clears the queue. Push and this both
    // hold push_mtx_, so no Push can land between the drain and the clear: every
    // already-pushed item is handed back to the caller instead of being silently
    // destroyed by the clear (which would leak a pooled object's in-flight count).
    std::vector<T> UnInitAndDrain()
    {
        std::lock_guard<std::mutex> lk(push_mtx_);
        std::vector<T> leftover;
        if (is_inited_) {
            size_t curr_read = read_index_.load(std::memory_order_relaxed);
            size_t curr_write = write_index_.load(std::memory_order_relaxed);
            while (curr_read != curr_write) {
                leftover.push_back(std::move(data_queue_[curr_read & mask_]));
                ++curr_read;
            }
        }
        UnInitLocked(); // also resets read/write/idle indices to 0
        return leftover;
    }

    bool Push(T data)
    {
        // Producers are serialized by push_mtx_: the slot reservation
        // (idle_write_index_) and the commit (write_index_) are published inside
        // one critical section, so a concurrent producer can never expose a
        // not-yet-written slot to the single consumer. Because idle_write_index_
        // now has a single writer, it is advanced with a plain load/store instead
        // of a CAS retry loop (no spurious failure to spin on).
        std::lock_guard<std::mutex> lk(push_mtx_);
        if (!is_inited_ || is_quit_) {
            return false;
        }
        size_t curr_read_index = read_index_.load(std::memory_order_acquire);
        size_t curr_write_index = idle_write_index_.load(std::memory_order_relaxed);
        size_t next_write_index = curr_write_index + 1;
        if ((next_write_index & mask_) == (curr_read_index & mask_)) {
            full_cnt_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        idle_write_index_.store(next_write_index, std::memory_order_relaxed);
        size_t index = curr_write_index & mask_;
        data_queue_[index] = std::move(data);
        write_index_++;
        return true;
    }

    bool Pop(T &data)
    {
        if (!is_inited_) {
            return false;
        }
        size_t curr_read_index = read_index_.load(std::memory_order_relaxed);
        size_t curr_write_index = write_index_.load(std::memory_order_acquire);
        if ((curr_read_index & mask_) == (curr_write_index & mask_) && !is_quit_) {
            return false;
        }
        size_t index = curr_read_index & mask_;
        data = std::move(data_queue_[index]);
        read_index_++;
        return true;
    }

    size_t Size()
    {
        size_t curr_read_index = read_index_.load(std::memory_order_relaxed);
        size_t curr_write_index = write_index_.load(std::memory_order_relaxed);
        if (curr_read_index > curr_write_index) {
            return capacity_ - (curr_read_index & mask_) + (curr_write_index & mask_);
        }
        return curr_write_index - curr_read_index;
    }

private:
    // Caller must hold push_mtx_.
    void UnInitLocked()
    {
        if (is_inited_) {
            data_queue_.clear();
            read_index_ = 0;
            write_index_ = 0;
            idle_write_index_ = 0;
            capacity_ = 0;
            mask_ = 0;
            is_quit_ = true;
            is_inited_ = false;
            auto final_full_cnt = full_cnt_.load(std::memory_order_relaxed);
            if (final_full_cnt > 0) {
                ASCEND_LOGE("RingBuffer full %zu times", final_full_cnt);
                full_cnt_ = 0;
            }
        }
    }

    std::mutex push_mtx_; // serializes producers (and Init/UnInit)
    bool is_inited_;
    volatile bool is_quit_;
    std::atomic<size_t> read_index_;
    std::atomic<size_t> write_index_;
    std::atomic<size_t> idle_write_index_;
    size_t capacity_;
    size_t mask_;
    std::vector<T> data_queue_;

    // Push failed info; rarely trips (the pool in-flight cap drops events
    // before this ring fills) -- kept as defense-in-depth.
    std::atomic<size_t> full_cnt_;
};
} // profiler
} // toolkit
} // torch_npu
