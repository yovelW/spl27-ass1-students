#include <cstdint>
#include "Request.h"
#include "GPU.h"
#include "Model.h"

Request::Request(int id, const Model &model, int admissionCycle, std::string prompt)
    : id(id),
      model(model),
      admissionCycle(admissionCycle),
      tokens(model.tokenizer(prompt)),
      memoryBlocks(),
      reservedBlocks(0),
      prompt(prompt) {}

Request::Request(const Request &other, const Model &newModel)
    : id(other.id),
      model(newModel),
      admissionCycle(other.admissionCycle),
      tokens(other.tokens),
      memoryBlocks(other.memoryBlocks),
      reservedBlocks(other.reservedBlocks),
      prompt(other.prompt) {}

int Request::getId() const
{
    return id;
}

std::string Request::getPrompt() const
{
    return prompt;
}

const Model &Request::getModel() const
{
    return model;
}

int Request::getAdmissionCycle() const
{
    return admissionCycle;
}

void Request::deallocateMemory(GPU &gpu)
{
    std::size_t unused = getNeedToUnreserve();
    if (unused > 0)
    {
        gpu.unreserve(unused, *this);
        reservedBlocks = 0;
    }
    for (std::size_t slot : memoryBlocks)
    {
        gpu.release(slot);
    }
    memoryBlocks.clear();
}

GenerativeRequest::GenerativeRequest(int id, const Model &model, int admissionCycle, std::string prompt, std::string scriptedOutput, std::size_t maxOutputTokens)
    : Request(id, model, admissionCycle, prompt),
      scriptedOutput(scriptedOutput),
      maxOutputTokens(maxOutputTokens),
      generatedCount(0),
      sequence(model.tokenizer(scriptedOutput)),
      output(model.tokenizer(scriptedOutput))
{
    if (output.size() > maxOutputTokens)
    {
        output.resize(maxOutputTokens);
    }
}

GenerativeRequest::GenerativeRequest(const GenerativeRequest &other, const Model &newModel)
    : Request(other, newModel),
      scriptedOutput(other.scriptedOutput),
      maxOutputTokens(other.maxOutputTokens),
      generatedCount(other.generatedCount),
      sequence(other.sequence),
      output(other.output) {}

std::size_t GenerativeRequest::getNeededMemory(const GPU &gpu) const
{

    PrefixMatch prefix = gpu.findLongestCachedPrefix(model.getId(), model.getEmbedSize(), tokens);
    return model.getEmbedSize() * (tokens.size() - prefix.matchedTokens + maxOutputTokens);
}

std::size_t GenerativeRequest::getMaxNeededMemory() const
{
    return model.getEmbedSize() * (maxOutputTokens + tokens.size());
}

void GenerativeRequest::act(GPU &gpu)
{
    if (finished())
        return;

    std::size_t embSize = model.getEmbedSize();
    std::size_t tpb = gpu.getBlockSize() / embSize;

    if (sequence.size() < tokens.size())
        sequence.push_back(tokens[sequence.size()]);

    else
    {
        sequence.push_back(output[generatedCount]);
        generatedCount++;
    }

    std::size_t i = sequence.size() - 1;
    std::size_t pos = i % tpb;
    if (pos == 0)
    {
        std::size_t slot = gpu.allocateBlock(*this);
        memoryBlocks.push_back(slot);
        reservedBlocks--;
    }

    model.generateTokenEmbedding(sequence, gpu, memoryBlocks.back(), pos * embSize);

    if (sequence.size() % tpb == 0)
        gpu.assignPrefixToBlock(memoryBlocks.back(), sequence, model.getId());
}

void GenerativeRequest::allocateOneBlock(GPU &gpu, std::size_t slot) const
{
    gpu.addMemoryBlock(*this, slot);
}

std::vector<std::string> GenerativeRequest::getCacheableTokens() const
{
    return tokens;
}

std::string GenerativeRequest::getOutput() const
{
    std::string out;
    for (std::size_t i = 0; i < generatedCount && i < output.size(); ++i)
    {
        if (i > 0)
            out += " ";
        out += output[i];
    }
    return out;
}

Request *GenerativeRequest::clone(const Model &model) const
{
    return new GenerativeRequest(*this, model);
}

bool GenerativeRequest::finished() const
{
    return sequence.size() >= tokens.size() + output.size();
}

void GenerativeRequest::reserveMemory(GPU &gpu)
{
    PrefixMatch match = gpu.findLongestCachedPrefix(model.getId(), model.getEmbedSize(), tokens);

    for (std::size_t slot : match.blockIds)
    {
        gpu.acquire(slot);
        memoryBlocks.push_back(slot);
    }

    gpu.addCacheHits(match.blockIds.size());

    sequence.assign(tokens.begin(), tokens.begin() + match.matchedTokens);

    std::size_t blocksToReserve = gpu.getBlocksForMemory(getNeededMemory(gpu));
    reservedBlocks = blocksToReserve;
    if (blocksToReserve > 0)
        gpu.reserve(blocksToReserve, *this);
}

//TODO fix
std::size_t GenerativeRequest::getNeedToUnreserve() const
{
    return reservedBlocks;
}

EmbeddingRequest::EmbeddingRequest(int id, const Model &model, int admissionCycle, std::string prompt)
    : Request(id, model, admissionCycle, prompt),
      currentTokenIndex(0),
      output() {}

EmbeddingRequest::EmbeddingRequest(const EmbeddingRequest &other, const Model &newModel)
    : Request(other, newModel),
      currentTokenIndex(other.currentTokenIndex),
      output(other.output) {}

std::size_t EmbeddingRequest::getNeededMemory(const GPU &gpu) const
{
    return 2 * model.getEmbedSize();
}

std::size_t EmbeddingRequest::getMaxNeededMemory() const
{
    return 2 * model.getEmbedSize();
}

void EmbeddingRequest::act(GPU &gpu)
{
    if (finished())
        return;

    std::size_t embed = model.getEmbedSize();
    std::size_t blockSize = gpu.getBlockSize();

    std::size_t slot = memoryBlocks[embed / blockSize];
    std::size_t offset = embed % blockSize;

    std::vector<std::string> currentToken(1, tokens[currentTokenIndex]);
    model.generateTokenEmbedding(currentToken, gpu, slot, offset);

    for (std::size_t i = 0; i < embed; ++i)
    {
        std::size_t sumSlot = memoryBlocks[i / blockSize];
        std::size_t sumOffset = i % blockSize;
        std::size_t curSlot = memoryBlocks[(embed + i) / blockSize];
        std::size_t curOffset = (embed + i) % blockSize;

        output = gpu.readFromBlock(sumSlot, sumOffset) + gpu.readFromBlock(curSlot, curOffset);
        gpu.writeToBlock(sumSlot, sumOffset, output);
    }

    currentTokenIndex++;
}

void EmbeddingRequest::allocateOneBlock(GPU &gpu, std::size_t slot) const
{
    gpu.addMemoryBlock(*this, slot);
}

std::vector<std::string> EmbeddingRequest::getCacheableTokens() const
{
    return {};
}

std::string EmbeddingRequest::getOutput() const
{
    return std::to_string(output);
}

Request *EmbeddingRequest::clone(const Model &model) const
{
    return new EmbeddingRequest(*this, model);
}

bool EmbeddingRequest::finished() const
{
    return currentTokenIndex >= tokens.size();
}

void EmbeddingRequest::reserveMemory(GPU &gpu)
{
    std::size_t blocksNeeded = gpu.getBlocksForMemory(getMaxNeededMemory());
    reservedBlocks = blocksNeeded;
    gpu.reserve(blocksNeeded, *this);

    for (std::size_t i = 0; i < blocksNeeded; ++i)
    {
        std::size_t slot = gpu.allocateBlock(*this);
        memoryBlocks.push_back(slot);
        reservedBlocks--;
    }
}

std::size_t EmbeddingRequest::getNeedToUnreserve() const
{
    return reservedBlocks;
}