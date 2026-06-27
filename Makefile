# ansi-ollama - a from-scratch port of Ollama to portable C99.
# Zero external dependencies: only the C standard library and POSIX sockets.

CC      ?= cc
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes
CFLAGS  += -D_POSIX_C_SOURCE=200112L
LDFLAGS ?= -lm

SRC_DIR := src
OBJ_DIR := build
BIN     := ollama

# Library sources (everything except the CLI entry point main.c).
LIB_SRCS := $(filter-out $(SRC_DIR)/main.c,$(wildcard $(SRC_DIR)/*.c))
LIB_OBJS := $(LIB_SRCS:$(SRC_DIR)/%.c=$(OBJ_DIR)/%.o)
MAIN_OBJ := $(OBJ_DIR)/main.o

# Test programs: test/test_*.c, each linked against the library objects.
TEST_SRCS := $(wildcard test/test_*.c)
TEST_BINS := $(TEST_SRCS:test/%.c=$(OBJ_DIR)/%)

.PHONY: all clean test

all: $(BIN)

$(BIN): $(LIB_OBJS) $(MAIN_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/%: test/%.c $(LIB_OBJS) | $(OBJ_DIR)
	$(CC) $(CFLAGS) $< $(LIB_OBJS) -o $@ $(LDFLAGS)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

test: $(TEST_BINS)
	@fail=0; for t in $(TEST_BINS); do \
		echo "== $$t =="; ./$$t || fail=1; \
	done; exit $$fail

clean:
	rm -rf $(OBJ_DIR) $(BIN)
