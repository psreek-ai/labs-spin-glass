CXX      := g++
CXXFLAGS := -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
TARGET   := labs_solver
HUNTER   := labs_open_hunter
BREAKER  := labs_record_breaker
XLAST    := labs_xlastovka_strike

.PHONY: all run quick hunt record-breaker xlastovka verify plot clean

all: $(TARGET) $(HUNTER) $(BREAKER) $(XLAST)

$(TARGET): labs_solver.cpp
	$(CXX) $(CXXFLAGS) -o $(TARGET) labs_solver.cpp

$(HUNTER): labs_open_hunter.cpp
	$(CXX) $(CXXFLAGS) -o $(HUNTER) labs_open_hunter.cpp

$(BREAKER): labs_record_breaker.cpp
	$(CXX) $(CXXFLAGS) -o $(BREAKER) labs_record_breaker.cpp

$(XLAST): labs_xlastovka_strike.cpp
	$(CXX) $(CXXFLAGS) -o $(XLAST) labs_xlastovka_strike.cpp

run: $(TARGET)
	./$(TARGET)

quick: $(TARGET)
	./$(TARGET) --quick

hunt: $(HUNTER)
	./$(HUNTER)

record-breaker: $(BREAKER)
	./$(BREAKER) 0.65

xlastovka: $(XLAST)
	./$(XLAST)

verify:
	python3 scripts/embed_html_data.py

plot: labs_results.json labs_open_results.json
	python3 scripts/plot_landscape.py

clean:
	rm -f $(TARGET) $(HUNTER) $(BREAKER) $(XLAST)
