CXX      := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
TARGET   := labs_solver
HUNTER   := labs_open_hunter

.PHONY: all run quick hunt verify plot clean

all: $(TARGET) $(HUNTER)

$(TARGET): labs_solver.cpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) labs_solver.cpp

$(HUNTER): labs_open_hunter.cpp
	$(CXX) $(CXXFLAGS) -o $(HUNTER) labs_open_hunter.cpp

run: $(TARGET)
	./$(TARGET)

quick: $(TARGET)
	./$(TARGET) --quick

hunt: $(HUNTER)
	./$(HUNTER)

verify:
	python3 scripts/embed_html_data.py

plot: labs_results.json
	python3 scripts/plot_landscape.py

clean:
	rm -f $(TARGET) $(HUNTER)
