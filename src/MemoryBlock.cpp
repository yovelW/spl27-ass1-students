#include <cstdint>
#include <iostream>
#include "MemoryBlock.h"

MemoryBlock::MemoryBlock(size_t size)
    : size(size),
      refCount(0),
      data(size > 0 ? new int[size]() : nullptr) {}

MemoryBlock::~MemoryBlock()
{
    delete[] data;
}

MemoryBlock::MemoryBlock(const MemoryBlock &other) : size(other.size), refCount(other.refCount), data(new int[other.size])
{
    std::copy(other.data, other.data + other.size, data);
}

MemoryBlock &MemoryBlock::operator=(const MemoryBlock &other)
{
    if (this != &other)
    {
        delete[] data;
        data = new int[other.size];
        size = other.size;
        std::copy(other.data, other.data + other.size, data);
    }
    return *this;
}

MemoryBlock::MemoryBlock(MemoryBlock &&other) noexcept : size(other.size), refCount(other.refCount), data(other.data)
{
    other.data = nullptr;
    other.size = 0;
}

MemoryBlock &MemoryBlock::operator=(MemoryBlock &&other) noexcept
{
    if (this != &other)
    {
        delete[] data;
        data = other.data;
        size = other.size;
        other.data = nullptr;
        other.size = 0;
    }
    return *this;
}

int MemoryBlock::readFromBlock(std::size_t offset) const
{
    return *(data + offset);
}

void MemoryBlock::writeToBlock(std::size_t offset, int value)
{
    *(data + offset) = value;
}

void MemoryBlock::acquire()
{
    refCount++;
}

IdleAction MemoryBlock::release()
{
    refCount--;
    if (refCount == 0)
        return onLastRelease();
    return IdleAction::KeepCached;
}

bool MemoryBlock::isIdle() const
{
    return refCount == 0;
}

int MemoryBlock::getRefCount() const
{
    return refCount;
}

KVBlock::KVBlock(size_t size) : MemoryBlock(size) {}

IdleAction KVBlock::onLastRelease() const
{
    return IdleAction::KeepCached;
}

MemoryBlock *KVBlock::clone() const
{
    MemoryBlock *mb = new KVBlock(size);
    for (size_t i = 0; i < size; i++)
        mb->writeToBlock(i, readFromBlock(i));
    return mb;
}

EmbeddingWorkspace::EmbeddingWorkspace(size_t size) : MemoryBlock(size) {}

IdleAction EmbeddingWorkspace::onLastRelease() const
{
    return IdleAction::Destroy;
}

MemoryBlock *EmbeddingWorkspace::clone() const
{
    MemoryBlock *mb = new EmbeddingWorkspace(size);
    for (size_t i = 0; i < size; i++)
        mb->writeToBlock(i, readFromBlock(i));
    return mb;
}
