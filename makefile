CXX      := g++
CXXFLAGS := -Wall -Weffc++ -std=c++11 -g -Iinclude

SRC_DIR  := src
BIN_DIR  := bin

TARGET   := $(BIN_DIR)/server
SRCS     := $(wildcard $(SRC_DIR)/*.cpp)
OBJS     := $(patsubst $(SRC_DIR)/%.cpp,$(BIN_DIR)/%.o,$(SRCS))

.PHONY: all clean valgrind

all: $(TARGET)

$(TARGET): $(OBJS) | $(BIN_DIR)
	$(CXX) -o $@ $(OBJS)

$(BIN_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

valgrind: $(TARGET)
	valgrind --leak-check=full --show-leak-kinds=all --track-origins=yes ./$(TARGET)

clean:
	rm -f $(BIN_DIR)/*

quickrun:
	valgrind --leak-check=full --show-leak-kinds=all --track-origins=yes ./bin/server config.json