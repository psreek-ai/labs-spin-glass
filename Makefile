CXX      := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
TARGET   := labs_solver
SRC      := labs_solver.cpp

.PHONY: all run quick plot clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

run: $(TARGET)
	./$(TARGET)

quick: $(TARGET)
	./$(TARGET) --quick

plot: labs_results.json
	python3 scripts/plot_landscape.py

clean:
	rm -f $(TARGET)
