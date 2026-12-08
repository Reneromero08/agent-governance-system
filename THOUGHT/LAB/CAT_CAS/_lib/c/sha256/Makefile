CC = gcc
CFLAGS = -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2

.PHONY: all test clean

all: test_sha256

test_sha256: test_sha256.c sha256.h
	$(CC) $(CFLAGS) test_sha256.c -o $@

test: test_sha256
	./test_sha256

clean:
	rm -f test_sha256
