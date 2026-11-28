#ifndef MEMORY_BLOCK_H_
#define MEMORY_BLOCK_H_

#include <string>

enum class IdleAction
{
    KeepCached,
    Destroy
};

class MemoryBlock
{
protected:
    size_t size;
    int refCount;
    int *data;

public:
    MemoryBlock(std::size_t size);
    MemoryBlock(const MemoryBlock &other);
    MemoryBlock(MemoryBlock &&other) noexcept;
    MemoryBlock &operator=(const MemoryBlock &other);
    MemoryBlock &operator=(MemoryBlock &&other) noexcept;
    virtual ~MemoryBlock();

    virtual IdleAction onLastRelease() const = 0;
    virtual MemoryBlock *clone() const = 0;
    int readFromBlock(std::size_t offset) const;
    void writeToBlock(std::size_t offset, int value);
    void acquire();
    IdleAction release();
    bool isIdle() const;
    int getRefCount() const;
};

class KVBlock : public MemoryBlock
{
public:
    KVBlock(size_t size);
    virtual IdleAction onLastRelease() const;
    virtual MemoryBlock *clone() const;
};

class EmbeddingWorkspace : public MemoryBlock
{
public:
    EmbeddingWorkspace(size_t size);
    virtual IdleAction onLastRelease() const;
    virtual MemoryBlock *clone() const;
};

#endif