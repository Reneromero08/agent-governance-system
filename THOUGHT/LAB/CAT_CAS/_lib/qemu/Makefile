CC ?= gcc
CFLAGS ?= -std=c11 -Wall -Wextra -Werror -O2
TARGET := test_phase_tape
SOURCES := test_phase_tape.c
HEADERS := phase_tape_common.h

.PHONY: all test clean

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) $(SOURCES) -o $(TARGET)

test: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
