CC = gcc
CFLAGS = -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2 -pthread
LDLIBS = -lm -pthread

.PHONY: all test clean

all: test_timing

test_timing: test_timing.c workers.c rdtsc.h run_config.h custody.h lockin.h workers.h
	$(CC) $(CFLAGS) test_timing.c workers.c -o $@ $(LDLIBS)

test: test_timing
	./test_timing

clean:
	rm -f test_timing
