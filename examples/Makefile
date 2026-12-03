# Examples Makefile for libsepal

CC ?= cc
CORM_DIR ?= ../../libcorm
CFLAGS := -g -Wall -Wextra -I../include -I$(CORM_DIR)/include
LDFLAGS := -L../lib -L$(CORM_DIR)/lib
LDLIBS := -lsepal -lcorm -lstele -lxxhash -lm

RUN_LD_PATH != printf '%s:%s' "$$(cd ../lib 2>/dev/null && pwd || echo ../lib)" "$$(cd "$(CORM_DIR)/lib" 2>/dev/null && pwd || echo "$(CORM_DIR)/lib")"

EXAMPLES := basic twostage persistence kernel_form

.SUFFIXES: .c
all: $(EXAMPLES)

.c:
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) $(LDLIBS)

run: all
	@set -e; export LD_LIBRARY_PATH="$(RUN_LD_PATH):$$LD_LIBRARY_PATH"; \
	for e in $(EXAMPLES); do echo "--- $$e"; ./$$e $(ARGS) || exit 1; done

clean:
	rm -f $(EXAMPLES) *.o

.PHONY: all run clean
