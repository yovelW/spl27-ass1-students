#include <cstdint>
#include <vector>
#include "SchedulingPolicy.h"
#include "GPU.h"
#include "Request.h"
#include "Model.h"

#include <algorithm>


ArrivalOrderPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy(*this);
}
ShortestJobPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy(*this);
}
LongestPrefixPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy(*this);
}






std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<int> result(eligible.size());
    for (int i = 0; i < (int)result.size(); ++i) {
        result[i] = i;
    }
    
    std::sort(result.begin(), result.end(), [&eligible](int a, int b) 
    { return eligible[a]->getAdmissionCycle() < eligible[b]->getAdmissionCycle() || 
        (eligible[a]->getAdmissionCycle() == eligible[b]->getAdmissionCycle() && eligible[a]->getId() < eligible[b]->getId()); });
    
    return result;
}

#define neededBlocks(request, blockSize) ((request->getMaxNeededMemory() - 1)/blockSize + 1)
std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<int> result(eligible.size());
    std::size_t blockSize = gpus[0].getBlockSize();
    
    for (int i = 0; i < (int)result.size(); ++i) {
        result[i] = i;
    }
    
    std::sort(result.begin(), result.end(), [&eligible, blockSize](int a, int b) 
    { return neededBlocks(eligible[a], blockSize) < neededBlocks(eligible[b], blockSize) || 
        (neededBlocks(eligible[a], blockSize) == neededBlocks(eligible[b], blockSize) && eligible[a]->getId() < eligible[b]->getId()); });

    return result;
}
#undef neededBlocks

std::size_t LongestPrefixPolicy::getLongestCachedPrefixOfAnyGPU(const Request* request, const std::vector<GPU>& gpus) const {
    std::size_t longestPrefix = 0;

    std::string modelId = request->getModel().getId();
    std::size_t embedSize = request->getModel().getEmbedSize();
    std::vector<std::string> tokens = request->getCacheableTokens();
    for (const auto& gpu : gpus) {
        longestPrefix = std::max(longestPrefix, 
            gpu.findLongestCachedPrefix(modelId, embedSize, tokens).matchedTokens);
    }
    return longestPrefix;
}
std::vector<int> LongestPrefixPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<int> result(eligible.size());
    
    struct temp{
        int index;
        std::size_t longestPrefix;
    };
    std::vector<temp> table(eligible.size());
    for (int i = 0; i < (int)eligible.size(); ++i) {
        table[i].index = i;
        table[i].longestPrefix = getLongestCachedPrefixOfAnyGPU(eligible[i], gpus);
    }
    std::sort(table.begin(), table.end(), [&eligible](const temp& a, const temp& b) 
    { return a.longestPrefix > b.longestPrefix || 
        (a.longestPrefix == b.longestPrefix && eligible[a.index]->getId() < eligible[b.index]->getId()); });

    for (int i = 0; i < (int)table.size(); ++i) {
        result[i] = table[i].index;
    }
    return result;
}