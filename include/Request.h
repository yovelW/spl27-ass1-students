#ifndef REQUEST_H_
#define REQUEST_H_

#include <string>
#include <vector>

class Model;
class GPU;

class Request
{
protected:
    int id;
    const Model &model;
    int admissionCycle;
    std::vector<std::string> tokens;
    std::vector<std::size_t> memoryBlocks;
    std::size_t reservedBlocks;
    std::string prompt;
    /*id(id),
      model(model),
      admissionCycle(admissionCycle),
      tokens(model.tokenizer(prompt)),
      prompt(prompt),
      memoryBlocks(),
      reservedBlocks(0) {}*/

    Request(const Request &other, const Model &newModel);

public:
    Request(int id, const Model &model, int admissionCycle, std::string prompt);
    virtual std::size_t getNeededMemory(const GPU &gpu) const = 0;
    virtual std::size_t getMaxNeededMemory() const = 0;
    virtual std::vector<std::string> getCacheableTokens() const = 0;
    virtual void allocateOneBlock(GPU &gpu, std::size_t slot) const = 0;
    virtual Request *clone(const Model &model) const = 0;
    void deallocateMemory(GPU &gpu);
    virtual void act(GPU &gpu) = 0;
    virtual bool finished() const = 0;
    virtual void reserveMemory(GPU &gpu) = 0;
    virtual std::string getOutput() const = 0;
    virtual std::size_t getNeedToUnreserve() const = 0;
    int getId() const;
    std::string getPrompt() const;
    const Model &getModel() const;
    int getAdmissionCycle() const;

    Request(const Request &) = default;
    Request &operator=(const Request &) = delete;
    virtual ~Request() = default;
};

class GenerativeRequest : public Request
{
private:
    std::string scriptedOutput;
    std::size_t maxOutputTokens;
    std::size_t generatedCount;
    std::vector<std::string> sequence;
    std::vector<std::string> output;

    GenerativeRequest(const GenerativeRequest &other, const Model &newModel);

public:
    GenerativeRequest(int id, const Model &model, int admissionCycle, std::string prompt, std::string scriptedOutput,
                      std::size_t maxOutputTokens);
    std::size_t getNeededMemory(const GPU &gpu) const;
    std::size_t getMaxNeededMemory() const;
    void act(GPU &gpu);
    void allocateOneBlock(GPU &gpu, std::size_t slot) const;
    std::vector<std::string> getCacheableTokens() const;
    std::string getOutput() const override;
    Request *clone(const Model &model) const override;
    bool finished() const override;
    void reserveMemory(GPU &gpu) override;
    std::size_t getNeedToUnreserve() const override;
};

class EmbeddingRequest : public Request
{
private:
    std::size_t currentTokenIndex;
    int output;

    EmbeddingRequest(const EmbeddingRequest &other, const Model &newModel);

public:
    EmbeddingRequest(int id, const Model &model, int admissionCycle, std::string prompt);
    std::size_t getNeededMemory(const GPU &gpu) const;
    std::size_t getMaxNeededMemory() const;
    void act(GPU &gpu);
    void allocateOneBlock(GPU &gpu, std::size_t slot) const;
    std::vector<std::string> getCacheableTokens() const;
    std::string getOutput() const;
    Request *clone(const Model &model) const override;
    bool finished() const override;
    void reserveMemory(GPU &gpu) override;
    std::size_t getNeedToUnreserve() const override;
};

#endif