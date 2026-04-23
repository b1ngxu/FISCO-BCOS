#pragma once
#include "bcos-framework/storage2/Storage.h"
#include <bcos-task/Trait.h>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace bcos::scheduler_v1
{

template <class StorageType>
class ReadWriteSetStorage
{
private:
    std::reference_wrapper<std::remove_reference_t<StorageType>> m_storage;

public:
    using Key = std::decay_t<StorageType>::Key;
    using Value = std::decay_t<StorageType>::Value;
    // FIB-109: Savepoint is the size of the mutation log; rollback pops the
    // log entries added after it and restores m_readWriteSet to the state it
    // had when the savepoint was taken.
    using Savepoint = std::size_t;

    ReadWriteSetStorage(StorageType& storage) : m_storage(std::ref(storage)) {}

private:
    struct ReadWriteFlag
    {
        bool read = false;
        bool write = false;
    };
    struct LogEntry
    {
        size_t hash;
        // nullopt => entry did not exist before putSet, so rollback erases it;
        // otherwise rollback restores these flags.
        std::optional<ReadWriteFlag> previous;
    };

    std::unordered_map<size_t, ReadWriteFlag> m_readWriteSet;
    std::vector<LogEntry> m_log;

    using Storage = StorageType;

    void putSet(bool write, size_t hash)
    {
        auto [it, inserted] =
            m_readWriteSet.try_emplace(hash, ReadWriteFlag{.read = !write, .write = write});
        if (inserted)
        {
            m_log.push_back(LogEntry{.hash = hash, .previous = std::nullopt});
            return;
        }
        ReadWriteFlag const previous = it->second;
        it->second.write |= write;
        it->second.read |= (!write);
        if (it->second.read != previous.read || it->second.write != previous.write)
        {
            m_log.push_back(LogEntry{.hash = hash, .previous = previous});
        }
    }
    void putSet(bool write, auto const& key)
    {
        auto hash = std::hash<Key>{}(key);
        putSet(write, hash);
    }

    friend auto tag_invoke(storage2::tag_t<storage2::readSome> /*unused*/,
        ReadWriteSetStorage& storage, ::ranges::forward_range auto keys)
        -> task::Task<task::AwaitableReturnType<
            std::invoke_result_t<storage2::ReadSome, Storage&, decltype(keys)>>>
    {
        for (auto&& key : keys)
        {
            storage.putSet(false, key);
        }
        co_return co_await storage2::readSome(storage.m_storage.get(), std::move(keys));
    }

    // FIB-100: DIRECT reads are used by Rollbackable to snapshot pre-images
    // for rollback bookkeeping — they are NOT transaction-visible reads.
    // Tracking them would create phantom read dependencies (a chunk that only
    // wrote a key would look like it also read it, triggering false RAW).
    // Rollback correctness is protected instead by WAW detection in
    // hasRAWIntersection: two chunks writing the same key are forced to
    // serialize, so the "read stale pre-image" window cannot open.
    friend auto tag_invoke(storage2::tag_t<storage2::readSome> /*unused*/,
        ReadWriteSetStorage& storage, ::ranges::forward_range auto keys,
        storage2::DIRECT_TYPE direct)
        -> task::Task<task::AwaitableReturnType<std::invoke_result_t<storage2::ReadSome,
            std::add_lvalue_reference_t<Storage>, decltype(std::move(keys))>>>
    {
        co_return co_await storage2::readSome(storage.m_storage.get(), std::move(keys), direct);
    }

    friend auto tag_invoke(
        storage2::tag_t<storage2::readOne> /*unused*/, ReadWriteSetStorage& storage, auto key)
        -> task::Task<task::AwaitableReturnType<std::invoke_result_t<storage2::ReadOne,
            std::add_lvalue_reference_t<Storage>, decltype(key)>>>
    {
        storage.putSet(false, key);
        co_return co_await storage2::readOne(storage.m_storage.get(), std::move(key));
    }

    // See the DIRECT readSome comment above: DIRECT reads are Rollbackable's
    // internal pre-image snapshots, not transaction-visible reads.
    friend auto tag_invoke(storage2::tag_t<storage2::readOne> /*unused*/,
        ReadWriteSetStorage& storage, const auto& key, storage2::DIRECT_TYPE direct)
        -> task::Task<task::AwaitableReturnType<
            std::invoke_result_t<storage2::ReadOne, Storage&, decltype(key)>>>
    {
        co_return co_await storage2::readOne(storage.m_storage.get(), key, direct);
    }

    friend auto tag_invoke(storage2::tag_t<storage2::writeOne> /*unused*/,
        ReadWriteSetStorage& storage, auto key, auto value)
        -> task::Task<task::AwaitableReturnType<
            std::invoke_result_t<storage2::WriteOne, Storage&, decltype(key), decltype(value)>>>
    {
        auto keyCopy = key;
        co_await storage2::writeOne(storage.m_storage.get(), std::move(key), std::move(value));
        storage.putSet(true, keyCopy);
    }

    friend auto tag_invoke(storage2::tag_t<storage2::writeSome> /*unused*/,
        ReadWriteSetStorage& storage, ::ranges::forward_range auto keyValues)
        -> task::Task<task::AwaitableReturnType<
            std::invoke_result_t<storage2::WriteSome, Storage&, decltype(keyValues)>>>
    {
        co_await storage2::writeSome(storage.m_storage.get(), keyValues);
        for (auto&& [key, _] : keyValues)
        {
            storage.putSet(true, key);
        }
    }

    friend task::Task<void> tag_invoke(storage2::tag_t<storage2::removeOne> /*unused*/,
        ReadWriteSetStorage& storage, auto key, auto&&... args)
    {
        auto keyCopy = key;
        co_await storage2::removeOne(
            storage.m_storage.get(), std::move(key), std::forward<decltype(args)>(args)...);
        storage.putSet(true, keyCopy);
    }

    friend auto tag_invoke(storage2::tag_t<storage2::removeSome> /*unused*/,
        ReadWriteSetStorage& storage, ::ranges::forward_range auto keys, auto&&... args)
        -> task::Task<task::AwaitableReturnType<std::invoke_result_t<storage2::RemoveSome, Storage&,
            decltype(keys), decltype(args)...>>>
    {
        co_await storage2::removeSome(
            storage.m_storage.get(), keys, std::forward<decltype(args)>(args)...);
        for (auto&& key : keys)
        {
            storage.putSet(true, key);
        }
    }

    // range() on ReadWriteSetStorage is not invoked during parallel chunk
    // execution — the only production caller is BaselineScheduler's
    // calculateStateRoot, which runs after all chunks have merged and hashes
    // the committed storage directly (bypassing this wrapper). EVM /
    // precompiled / ledger / account paths do not use range either. No read
    // tracking required.
    friend auto tag_invoke(bcos::storage2::tag_t<storage2::range> /*unused*/,
        ReadWriteSetStorage& storage, auto&&... args)
        -> task::Task<storage2::ReturnType<
            std::invoke_result_t<storage2::Range, Storage&, decltype(args)...>>>
    {
        co_return co_await storage2::range(
            storage.m_storage.get(), std::forward<decltype(args)>(args)...);
    }

public:
    // FIB-109: Savepoint / rollback API that pairs with Rollbackable. See
    // RollbackableStorage.h — Rollbackable forwards rollback() to its inner
    // storage, so a Savepoint taken on Rollbackable<ReadWriteSetStorage<...>>
    // captures both levels and restores this set when the transaction reverts.
    Savepoint current() const noexcept { return m_log.size(); }

    task::Task<void> rollback(Savepoint savepoint)
    {
        while (m_log.size() > savepoint)
        {
            auto& entry = m_log.back();
            if (entry.previous)
            {
                m_readWriteSet[entry.hash] = *entry.previous;
            }
            else
            {
                m_readWriteSet.erase(entry.hash);
            }
            m_log.pop_back();
        }
        co_return;
    }

    friend auto& readWriteSet(ReadWriteSetStorage& storage) { return storage.m_readWriteSet; }
    friend auto const& readWriteSet(ReadWriteSetStorage const& storage)
    {
        return storage.m_readWriteSet;
    }

    friend void mergeWriteSet(ReadWriteSetStorage& storage, auto& inputWriteSet)
    {
        auto& writeMap = readWriteSet(inputWriteSet);
        for (auto& [key, flag] : writeMap)
        {
            if (flag.write)
            {
                storage.putSet(true, key);
            }
        }
    }

    // Conflict detection between a prior-chunks aggregated write set (lhs) and
    // the current chunk's tracked set (rhs). Returns true when the current
    // chunk either:
    //   * read a key that a prior chunk wrote (RAW), or
    //   * wrote a key that a prior chunk wrote (WAW) — FIB-100: rollback
    //     semantics make writes implicitly read-dependent on the pre-image,
    //     so WAW must serialize to keep Rollbackable from snapshotting a
    //     stale value.
    friend bool hasRAWIntersection(ReadWriteSetStorage const& lhs, const auto& rhs)
    {
        auto const& lhsSet = readWriteSet(lhs);
        auto const& rhsSet = readWriteSet(rhs);

        if (::ranges::empty(lhsSet) || ::ranges::empty(rhsSet))
        {
            return false;
        }

        for (auto const& [key, flag] : rhsSet)
        {
            if ((flag.read || flag.write) && lhsSet.contains(key))
            {
                return true;
            }
        }

        return false;
    }
};

}  // namespace bcos::scheduler_v1
