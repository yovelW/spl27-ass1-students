#include <fstream>
#include <stdexcept>
#include <iostream>
#include "json.hpp"

#include "Server.h"
#include "Model.h"
#include "SchedulingPolicy.h"

using namespace std;
using json = nlohmann::json;

Config Server::readConfig(string configPath) const
{
    std::ifstream input(configPath);
    json config;
    input >> config;
    // All the GPUs have the same block size.
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;
    for (auto &gpu : config["gpus"])
    {
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }
    vector<ModelConfig> modelConfigs;
    for (auto &model : config["models"])
    {
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }
    vector<RequestConfig> requestConfigs;
    for (auto &request : config["requests"])
    {
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if (typeStr != "generative" && typeStr != "text_embedder")
        {
            throw invalid_argument("invalid request type");
        }
        RequestType type = typeStr == "generative" ? RequestType::Generative : RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0)
        {
            scriptedOutput = request["scripted_output"].get<string>();
        }
        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0)
        {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }
        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0)
    {
        throw invalid_argument("missing scheduling policy");
    }
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

Server::Server(std::string configPath)
    : gpus(),
      models(),
      pendingRequests(),
      waitingRequests(),
      activeRequests(),
      policy(nullptr),
      activeRequestGpus(),
      cycle(0)
{
    Config cfg = readConfig(configPath);

    for (std::size_t i = 0; i < cfg.gpus.size(); ++i)
    {
        std::size_t blocksNum = cfg.gpus[i].memoryBytes / cfg.blockSize;
        gpus.emplace_back(blocksNum, cfg.blockSize);
    }

    models.reserve(cfg.models.size());
    for (std::size_t i = 0; i < cfg.models.size(); ++i)
    {
        models.push_back(new Model(cfg.models[i].id, cfg.models[i].embeddingSize));
    }

    if (cfg.policy == "arrivalOrder")
    {
        policy = new ArrivalOrderPolicy();
    }
    else if (cfg.policy == "shortestJob")
    {
        policy = new ShortestJobPolicy();
    }
    else if (cfg.policy == "longestPrefix")
    {
        policy = new LongestPrefixPolicy();
    }
    else
    {
        throw std::invalid_argument("Unknown scheduling policy: '" + cfg.policy + "'");
    }

    for (std::size_t i = 0; i < cfg.requests.size(); ++i)
    {
        const auto &r = cfg.requests[i];
        const Model &m = findModelById(r.modelId);
        if (r.type == RequestType::Generative)
        {
            pendingRequests.push_back(
                new GenerativeRequest(r.id, m, r.admissionCycle, r.prompt, r.scriptedOutput, r.maxOutputTokens));
        }
        else
        {
            pendingRequests.push_back(
                new EmbeddingRequest(r.id, m, r.admissionCycle, r.prompt));
        }
    }
}

const Model &Server::findModelById(const std::string &id) const
{
    for (std::size_t i = 0; i < models.size(); ++i)
    {
        if (models[i]->getId() == id)
        {
            return *models[i];
        }
    }
    throw std::invalid_argument("Unknown model id: " + id);
}

// Helper: free all dynamically allocated memory owned by Server
void Server::clear()
{
    for (std::size_t i = 0; i < pendingRequests.size(); ++i)
    {
        delete pendingRequests[i];
    }
    pendingRequests.clear();

    for (std::size_t i = 0; i < waitingRequests.size(); ++i)
    {
        delete waitingRequests[i];
    }
    waitingRequests.clear();

    for (std::size_t i = 0; i < activeRequests.size(); ++i)
    {
        delete activeRequests[i];
    }
    activeRequests.clear();
    activeRequestGpus.clear();

    for (std::size_t i = 0; i < models.size(); ++i)
    {
        delete models[i];
    }
    models.clear();

    delete policy;
    policy = nullptr;
}

// 1. Destructor
Server::~Server()
{
    clear();
}

// 2. Copy Constructor (deep-copies models, GPUs, policy, and rebinds cloned requests to the new models)
Server::Server(const Server &other)
    : gpus(other.gpus),
      models(),
      pendingRequests(),
      waitingRequests(),
      activeRequests(),
      policy(other.policy != nullptr ? other.policy->clone() : nullptr),
      activeRequestGpus(other.activeRequestGpus),
      cycle(other.cycle)
{
    // Deep-copy models first so findModelById locates the newly allocated Model* pointers
    models.reserve(other.models.size());
    for (std::size_t i = 0; i < other.models.size(); ++i)
    {
        models.push_back(new Model(*other.models[i]));
    }

    // Clone all requests and bind each to THIS server's copied Model instance
    pendingRequests.reserve(other.pendingRequests.size());
    for (std::size_t i = 0; i < other.pendingRequests.size(); ++i)
    {
        const Model &copiedModel = findModelById(other.pendingRequests[i]->getModel().getId());
        pendingRequests.push_back(other.pendingRequests[i]->clone(copiedModel));
    }

    waitingRequests.reserve(other.waitingRequests.size());
    for (std::size_t i = 0; i < other.waitingRequests.size(); ++i)
    {
        const Model &copiedModel = findModelById(other.waitingRequests[i]->getModel().getId());
        waitingRequests.push_back(other.waitingRequests[i]->clone(copiedModel));
    }

    activeRequests.reserve(other.activeRequests.size());
    for (std::size_t i = 0; i < other.activeRequests.size(); ++i)
    {
        const Model &copiedModel = findModelById(other.activeRequests[i]->getModel().getId());
        activeRequests.push_back(other.activeRequests[i]->clone(copiedModel));
    }
}

// 3. Move Constructor (steals resources and leaves `other` empty and safe to destroy)
Server::Server(Server &&other) noexcept
    : gpus(std::move(other.gpus)),
      models(std::move(other.models)),
      pendingRequests(std::move(other.pendingRequests)),
      waitingRequests(std::move(other.waitingRequests)),
      activeRequests(std::move(other.activeRequests)),
      policy(other.policy),
      activeRequestGpus(std::move(other.activeRequestGpus)),
      cycle(other.cycle)
{
    other.gpus.clear();
    other.models.clear();
    other.pendingRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.policy = nullptr;
    other.activeRequestGpus.clear();
    other.cycle = 0;
}

// 4. Copy Assignment Operator (copy-and-swap idiom)
Server &Server::operator=(const Server &other)
{
    if (this != &other)
    {
        Server temp(other);
        std::swap(gpus, temp.gpus);
        std::swap(models, temp.models);
        std::swap(pendingRequests, temp.pendingRequests);
        std::swap(waitingRequests, temp.waitingRequests);
        std::swap(activeRequests, temp.activeRequests);
        std::swap(policy, temp.policy);
        std::swap(activeRequestGpus, temp.activeRequestGpus);
        std::swap(cycle, temp.cycle);
    }
    return *this;
}

// 5. Move Assignment Operator
Server &Server::operator=(Server &&other) noexcept
{
    if (this != &other)
    {
        clear();

        gpus = std::move(other.gpus);
        models = std::move(other.models);
        pendingRequests = std::move(other.pendingRequests);
        waitingRequests = std::move(other.waitingRequests);
        activeRequests = std::move(other.activeRequests);
        policy = other.policy;
        activeRequestGpus = std::move(other.activeRequestGpus);
        cycle = other.cycle;

        other.gpus.clear();
        other.models.clear();
        other.pendingRequests.clear();
        other.waitingRequests.clear();
        other.activeRequests.clear();
        other.policy = nullptr;
        other.activeRequestGpus.clear();
        other.cycle = 0;
    }
    return *this;
}

bool Server::step()
{
    // 0. If nothing is pending, waiting, or currently running, simulation is complete
    if (pendingRequests.empty() && waitingRequests.empty() && activeRequests.empty())
    {
        return false;
    }

    // =========================================================================
    // PHASE 1: Arrivals (move requests arriving at `cycle` into waitingRequests,
    //          or immediately reject if they exceed every GPU's total capacity)
    // =========================================================================
    for (std::size_t i = 0; i < pendingRequests.size();)
    {
        Request *req = pendingRequests[i];
        if (req->getAdmissionCycle() <= cycle)
        {
            pendingRequests.erase(pendingRequests.begin() + i);

            // Check if ANY GPU has enough total blocks to ever fit this request
            bool fitsAnyGpu = false;
            for (std::size_t g = 0; g < gpus.size(); ++g)
            {
                if (req->getNeededMemory(gpus[g]) <= gpus[g].getBlockNum())
                {
                    fitsAnyGpu = true;
                    break;
                }
            }

            if (!fitsAnyGpu)
            {
                std::cout << "rejected " << req->getId()
                          << " cycle=" << cycle << std::endl;
                delete req;
            }
            else
            {
                waitingRequests.push_back(req);
            }
        }
        else
        {
            ++i;
        }
    }

    // =========================================================================
    // PHASE 2: Scheduling & Admission from `waitingRequests`
    //          Examine candidates in the order dictated by `policy`.
    //          If a candidate cannot currently fit on any GPU, skip it and
    //          continue examining remaining candidates in policy order.
    // =========================================================================
    std::vector<const Request *> CostWait(waitingRequests.begin(), waitingRequests.end());
    std::vector<int> orderedCandidates = policy->choose(CostWait, gpus);

    for (std::size_t c = 0; c < orderedCandidates.size(); ++c)
    {
        Request *req = waitingRequests[orderedCandidates[c]];

        // Find the best GPU that currently has enough available (free + evictable) blocks:
        // Tie-breakers:
        //   1. Most cached prefix blocks for this request's model + prompt
        //   2. Fewest total blocks needed (or most available free blocks)
        //   3. Lowest GPU index
        int bestGpu = -1;
        std::size_t bestCachedBlocks = 0;
        std::size_t bestBlocksNeeded = static_cast<std::size_t>(-1);

        for (std::size_t g = 0; g < gpus.size(); ++g)
        {
            std::size_t totalNeeded = req->getNeededMemory(gpus[g]);
            if (totalNeeded > gpus[g].getBlockNum())
            {
                continue;
            }

            // Determine how many prefix blocks already reside on GPU `g`
            Model m = req->getModel();
            PrefixMatch prefix = gpus[g].findLongestCachedPrefix(m.getId(), m.getEmbedSize(), m.tokenizer(req->getPrompt()));
            size_t prefixKeys = prefix.matchedTokens;

            // Check if GPU `g` currently has enough free/evictable slots for this request
            if (gpus[g].availableSlots() < totalNeeded)
            {
                continue;
            }

            if (bestGpu == -1 ||
                prefixKeys > bestCachedBlocks ||
                (prefixKeys == bestCachedBlocks && totalNeeded < bestBlocksNeeded))
            {
                bestGpu = static_cast<int>(g);
                bestCachedBlocks = prefixKeys;
                bestBlocksNeeded = totalNeeded;
            }
        }

        // If a feasible GPU was found, admit the request onto `gpus[bestGpu]`
        if (bestGpu != -1)
        {
            std::size_t gIdx = static_cast<std::size_t>(bestGpu);
            Model m = req->getModel();
            PrefixMatch prefix = gpus[gIdx].findLongestCachedPrefix(m.getId(), m.getEmbedSize(), m.tokenizer(req->getPrompt()));

            // Check if another GPU holds an even longer cached prefix we should copy over
            std::size_t bestSourceGpu = gIdx;
            std::size_t longestAnywhere = bestCachedBlocks;
            for (std::size_t otherG = 0; otherG < gpus.size(); ++otherG)
            {
                if (otherG == gIdx)
                    continue;
                std::size_t len = prefix.matchedTokens;
                if (len > longestAnywhere)
                {
                    longestAnywhere = len;
                    bestSourceGpu = otherG;
                }
            }

            // Copy missing prefix blocks from `bestSourceGpu` to `gIdx` if beneficial
            if (bestSourceGpu != gIdx && longestAnywhere > bestCachedBlocks)
                gpus[gIdx].copyMemoryFromOtherGPU(gpus[bestSourceGpu], prefix.blockIds);

            // Reserve memory on the chosen GPU and move request to activeRequests
            req->reserveMemory(gpus[gIdx]);

            // Remove `req` from waitingRequests
            for (std::size_t w = 0; w < waitingRequests.size(); ++w)
            {
                if (waitingRequests[w] == req)
                {
                    waitingRequests.erase(waitingRequests.begin() + w);
                    break;
                }
            }

            activeRequests.push_back(req);
            activeRequestGpus.push_back(gIdx);
        }
    }

    // =========================================================================
    // PHASE 3: Execution (`act`) & Completion Check
    // =========================================================================
    for (std::size_t i = 0; i < activeRequests.size();)
    {
        Request *req = activeRequests[i];
        std::size_t gIdx = activeRequestGpus[i];

        req->act(gpus[gIdx]);

        if (req->finished())
        {
            std::cout << "finished " << req->getId()
                      << " cycle=" << cycle
                      << " gpu=" << gIdx
                      << ": " << req->getOutput() << std::endl;

            req->deallocateMemory(gpus[gIdx]);
            delete req;

            activeRequests.erase(activeRequests.begin() + i);
            activeRequestGpus.erase(activeRequestGpus.begin() + i);
        }
        else
        {
            ++i;
        }
    }

    // =========================================================================
    // PHASE 4: Advance Simulation Cycle
    // =========================================================================
    ++cycle;

    // Return true if any requests still remain to be processed
    return !(pendingRequests.empty() && waitingRequests.empty() && activeRequests.empty());
}

void Server::serve()
{
    while (step())
    {
    }
}