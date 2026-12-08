CC ?= gcc
CFLAGS ?= -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2 -pthread
LDLIBS ?= -lm

all: dual_lane

dual_lane: dual_lane.c
	$(CC) $(CFLAGS) dual_lane.c -o dual_lane $(LDLIBS)

test: dual_lane
	./dual_lane --self-test

clean:
	rm -f dual_lane

.PHONY: all test clean
