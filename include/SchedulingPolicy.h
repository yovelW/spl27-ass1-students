#ifndef SCHEDULING_POLICY_H_
#define SCHEDULING_POLICY_H_

#include <vector>
#include "Request.h"
#include "GPU.h"

class SchedulingPolicy {
public:
    virtual ~SchedulingPolicy() = default;
    virtual std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const = 0;
    virtual SchedulingPolicy* clone() const = 0;
};

class ArrivalOrderPolicy : public SchedulingPolicy { 
    ArrivalOrderPolicy* clone() const override;
    std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const override;
};
class ShortestJobPolicy : public SchedulingPolicy { 
    ShortestJobPolicy* clone() const override;
    std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const override;
};
class LongestPrefixPolicy : public SchedulingPolicy {
    LongestPrefixPolicy* clone() const override;
    std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const override;
    //helpers:
    std::size_t getLongestCachedPrefixOfAnyGPU(const Request* request, const std::vector<GPU>& gpus) const;
};


#endif