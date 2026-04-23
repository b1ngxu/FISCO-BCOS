#pragma once

#include "bcos-framework/storage2/Storage.h"
#include "bcos-task/Trait.h"
#include <range/v3/view/map.hpp>
#include <type_traits>
#include <variant>

namespace bcos::executor_v1
{

template <class Storage>
concept HasReadOneDirect = requires(Storage& storage) {
    {
        storage2::readOne(storage, std::declval<typename Storage::Key>(), storage2::DIRECT)
    } -> task::IsAwaitable;
};
template <class Storage>
concept HasReadSomeDirect = requires(Storage& storage) {
    {
        storage2::readSome(
            storage, std::declval<std::vector<typename Storage::Key>>(), storage2::DIRECT)
    } -> task::IsAwaitable;
};

// FIB-109: Any inner storage that exposes a savepoint API (e.g.
// ReadWriteSetStorage) is rolled back alongside Rollbackable so that
// tracked reads/writes from a reverted transaction do not pollute
// downstream conflict detection. Storages without this API are ignored.
template <class S>
concept HasSavepointAPI = requires(S& storage) {
    { storage.current() };
    { storage.rollback(storage.current()) } -> task::IsAwaitable;
};

namespace detail
{
// Lazy resolver: only instantiates `decltype(storage.current())` when the
// inner storage actually supplies the API, so conditional_t doesn't force
// the false branch to type-check against every storage type.
template <class S, bool HasAPI>
struct InnerSavepointOf
{
    using type = std::monostate;
};

template <class S>
struct InnerSavepointOf<S, true>
{
    using type = decltype(std::declval<S&>().current());
};
}  // namespace detail

template <class Storage>
class Rollbackable
{
public:
    using Key = typename Storage::Key;
    using Value = typename Storage::Value;

private:
    using InnerSavepoint =
        typename detail::InnerSavepointOf<Storage, HasSavepointAPI<Storage>>::type;

public:
    struct Savepoint
    {
        int64_t records = 0;
        InnerSavepoint inner{};
        bool exactInner = true;

        friend bool operator==(Savepoint const&, Savepoint const&) = default;

        // Arithmetic on the outer record count only; preserves the inner
        // savepoint unchanged so callers can express "a few steps past sp".
        // The result is not an exact snapshot of the inner storage.
        Savepoint operator+(int64_t offset) const { return {records + offset, inner, false}; }
    };

    Rollbackable(Storage& storage) : m_storage(storage) {}

    Savepoint current()
    {
        Savepoint sp;
        sp.records = static_cast<int64_t>(m_records.size());
        if constexpr (HasSavepointAPI<Storage>)
        {
            sp.inner = m_storage.get().current();
        }
        return sp;
    }

    task::Task<void> rollback(Savepoint savepoint)
    {
        auto const currentRecords = static_cast<int64_t>(m_records.size());

        // Restore old values first; each restore goes back through m_storage
        // and may itself append entries to an inner log (e.g.
        // ReadWriteSetStorage.m_log). Rolling back the inner storage
        // afterwards reclaims both the original and the restore entries,
        // bringing the inner tracking back to the savepoint state.
        for (auto index = currentRecords; index > savepoint.records; --index)
        {
            assert(index > 0);
            auto& record = m_records[index - 1];
            if (record.oldValue)
            {
                co_await storage2::writeOne(
                    m_storage.get(), std::move(record.key), std::move(*record.oldValue));
            }
            else
            {
                co_await storage2::removeOne(
                    m_storage.get(), std::move(record.key), storage2::DIRECT);
            }
            m_records.pop_back();
        }
        if constexpr (HasSavepointAPI<Storage>)
        {
            // Savepoint arithmetic only advances the outer record counter. An
            // offset-derived savepoint is not an exact inner snapshot, so when
            // it lands at or beyond the current outer record count, rollback
            // must stay a no-op for the inner tracking state as well.
            if (savepoint.exactInner || savepoint.records < currentRecords)
            {
                co_await m_storage.get().rollback(savepoint.inner);
            }
        }
    }

private:
    struct Record
    {
        Key key;
        task::AwaitableReturnType<
            std::invoke_result_t<storage2::ReadOne, Storage&, Key, storage2::DIRECT_TYPE>>
            oldValue;
    };
    std::vector<Record> m_records;
    std::reference_wrapper<Storage> m_storage;

    template <class Keys>
        requires ::ranges::sized_range<Keys> && ::ranges::input_range<Keys>
    task::Task<void> storeOldValues(Keys keys, bool withEmpty)
    {
        auto oldValues = co_await storage2::readSome(m_storage.get(), keys, storage2::DIRECT);
        m_records.reserve(m_records.size() + ::ranges::size(keys));
        for (auto&& [key, oldValue] : ranges::views::zip(keys, oldValues))
        {
            if (oldValue || withEmpty)
            {
                m_records.emplace_back(typename Rollbackable::Record{
                    .key = Key(key), .oldValue = std::forward<decltype(oldValue)>(oldValue)});
            }
        }
    }

    friend auto tag_invoke(storage2::tag_t<storage2::writeSome> /*unused*/, Rollbackable& storage,
        ::ranges::input_range auto keyValues)
        -> task::Task<task::AwaitableReturnType<std::invoke_result_t<storage2::WriteSome,
            std::add_lvalue_reference_t<Storage>, decltype(keyValues)>>>
        requires HasReadSomeDirect<Storage>
    {
        if constexpr (::ranges::borrowed_range<decltype(keyValues)>)
        {
            co_await storage.storeOldValues(::ranges::views::keys(keyValues), true);
            co_return co_await storage2::writeSome(
                storage.m_storage.get(), std::forward<decltype(keyValues)>(keyValues));
        }
        else
        {
            auto newKeyValues = ::ranges::to<std::vector>(keyValues);
            co_await storage.storeOldValues(::ranges::views::keys(newKeyValues), true);
            co_return co_await storage2::writeSome(
                storage.m_storage.get(), std::move(newKeyValues));
        }
    }

    friend auto tag_invoke(storage2::tag_t<storage2::readSome> /*unused*/, Rollbackable& storage,
        ::ranges::input_range auto keys)
        -> task::Task<task::AwaitableReturnType<
            std::invoke_result_t<storage2::ReadSome, Storage&, decltype(keys)>>>
    {
        co_return co_await storage2::readSome(storage.m_storage.get(), std::move(keys));
    }

    friend auto tag_invoke(
        storage2::tag_t<storage2::readOne> /*unused*/, Rollbackable& storage, auto key)
        -> task::Task<task::AwaitableReturnType<
            std::invoke_result_t<storage2::ReadOne, Storage&, decltype(key)>>>
    {
        co_return co_await storage2::readOne(storage.m_storage.get(), std::move(key));
    }

    friend auto tag_invoke(
        storage2::tag_t<storage2::writeOne> /*unused*/, Rollbackable& storage, auto key, auto value)
        -> task::Task<task::AwaitableReturnType<
            std::invoke_result_t<storage2::WriteOne, Storage&, decltype(key), decltype(value)>>>
        requires HasReadOneDirect<Storage>
    {
        auto& record = storage.m_records.emplace_back();
        record.key = key;
        record.oldValue =
            co_await storage2::readOne(storage.m_storage.get(), key, storage2::DIRECT);
        co_await storage2::writeOne(storage.m_storage.get(), std::move(key), std::move(value));
    }

    friend auto tag_invoke(storage2::tag_t<storage2::removeOne> /*unused*/, Rollbackable& storage,
        auto key, auto&&... args)
        -> task::Task<task::AwaitableReturnType<std::invoke_result_t<storage2::RemoveOne,
            std::add_lvalue_reference_t<Storage>, decltype(key), decltype(args)...>>>
    {
        co_await storage.storeOldValues(::ranges::views::single(key), false);
        co_return co_await storage2::removeOne(
            storage.m_storage.get(), std::move(key), std::forward<decltype(args)>(args)...);
    }

    friend auto tag_invoke(storage2::tag_t<storage2::removeSome> /*unused*/, Rollbackable& storage,
        ::ranges::input_range auto keys)
        -> task::Task<task::AwaitableReturnType<std::invoke_result_t<storage2::RemoveSome,
            std::add_lvalue_reference_t<Storage>, decltype(keys)>>>
    {
        co_await storage.storeOldValues(keys, false);
        co_return co_await storage2::removeSome(storage.m_storage.get(), std::move(keys));
    }

    friend auto tag_invoke(bcos::storage2::tag_t<storage2::range> /*unused*/, Rollbackable& storage,
        auto&&... args) -> task::Task<storage2::ReturnType<std::invoke_result_t<storage2::Range,
        std::add_lvalue_reference_t<Storage>, decltype(args)...>>>
    {
        co_return co_await storage2::range(
            storage.m_storage.get(), std::forward<decltype(args)>(args)...);
    }
};


}  // namespace bcos::executor_v1
