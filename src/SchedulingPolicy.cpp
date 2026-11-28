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
    std::vector<const Request*> sorted = eligible;
    
    std::sort(sorted.begin(), sorted.end(), [](const Request* a, const Request* b) 
    { return a->getAdmissionCycle() < b->getAdmissionCycle() || 
        (a->getAdmissionCycle() == b->getAdmissionCycle() && a->getId() < b->getId()); });
    
    for (size_t i = 0; i < sorted.size(); ++i) {
        result[i] = sorted[i]->getId();
    }
    
    return result;
}

#define neededBlocks(request, blockSize) ((request->getMaxNeededMemory() - 1)/blockSize + 1)
std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const {
    std::vector<int> result(eligible.size());
    std::vector<const Request*> sorted = eligible;
    std::size_t blockSize = gpus[0].getBlockSize();
    
    std::sort(sorted.begin(), sorted.end(), [blockSize](const Request* a, const Request* b) 
    { return neededBlocks(a, blockSize) < neededBlocks(b, blockSize) || 
        (neededBlocks(a, blockSize) == neededBlocks(b, blockSize) && a->getId() < b->getId()); });
    
    for (size_t i = 0; i < sorted.size(); ++i) {
        result[i] = sorted[i]->getId();
    }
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
        const Request* request;
        std::size_t longestPrefix;
    };
    std::vector<temp> t(eligible.size());
    for (size_t i = 0; i < eligible.size(); ++i) {
        t[i].request = eligible[i];
        t[i].longestPrefix = getLongestCachedPrefixOfAnyGPU(eligible[i], gpus);
    }
    std::sort(t.begin(), t.end(), [](const temp& a, const temp& b) 
    { return a.longestPrefix > b.longestPrefix || 
        (a.longestPrefix == b.longestPrefix && a.request->getId() < b.request->getId()); });

    for (size_t i = 0; i < eligible.size(); ++i) {
        result[i] = t[i].request->getId();
    }
    return result;
}