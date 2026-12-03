all := libsepal

LDLIBS-libsepal := -lstele -lcorm -lxxhash -lm

CFLAGS := -g
CFLAGS += -O3

CFLAGS-x86_64 := -mpopcnt -mavx2 -mfma
CFLAGS-amd64 := -mpopcnt -mavx2 -mfma

WASM_SRCS := npm/wasm/sepal_wasm.c
WASM_GLOBAL_BASE := 327680

include ttypt/include.mk

test: all
	$(MAKE) -C tests test

bench: all
	$(MAKE) -C tests bench

# tests/ has its own Makefile whose binaries are NOT covered by mk's clean,
# and its build rules carry no header deps — so a header retype (u64->u32)
# leaves stale-ABI test binaries behind that fail spuriously. Recurse.
clean: clean-subdir-tests
clean-subdir-tests:
	$(MAKE) -C tests clean
