# Test suite Makefile for libsepal

include ttypt/portable.mk

CFLAGS := -g -Wall -Wextra -Wno-unused-function -I../include -I../../libcorm/include -I../../libstele/include $(CFLAGS-SANITIZE-$(SANITIZE))
LDFLAGS := -L../lib -L../../libcorm/lib -L../../libstele/lib $(LDFLAGS-SANITIZE-$(SANITIZE))
LDLIBS := -lsepal -lcorm -lstele -lxxhash -lm

RUN_LD_PATH := ../lib:../../libcorm/lib:../../libstele/lib
RUN_ENV = LD_LIBRARY_PATH="$(RUN_LD_PATH):$$LD_LIBRARY_PATH" DYLD_LIBRARY_PATH="$(RUN_LD_PATH):$$DYLD_LIBRARY_PATH"

UNIT_DIR := unit
INTEGRATION_DIR := integration
STRESS_DIR := stress
BENCH_DIR := benchmark
FUZZ_DIR := fuzz
PROPERTY_DIR := property

UNIT_BINS != for f in $(UNIT_DIR)/test_*.c; do [ -f "$$f" ] && echo "$${f%.c}$(EXE)"; done || true
INTEGRATION_BINS != for f in $(INTEGRATION_DIR)/test_*.c; do [ -f "$$f" ] && echo "$${f%.c}$(EXE)"; done || true
STRESS_BINS != for f in $(STRESS_DIR)/test_*.c; do [ -f "$$f" ] && echo "$${f%.c}$(EXE)"; done || true
BENCH_BINS != for f in $(BENCH_DIR)/bench_*.c; do [ -f "$$f" ] && echo "$${f%.c}$(EXE)"; done || true
FUZZ_BINS != for f in $(FUZZ_DIR)/fuzz_*.c; do [ -f "$$f" ] && echo "$${f%.c}$(EXE)"; done || true
PROPERTY_BINS != for f in $(PROPERTY_DIR)/test_*.c; do [ -f "$$f" ] && echo "$${f%.c}$(EXE)"; done || true

ALL_BINS := $(UNIT_BINS) $(INTEGRATION_BINS) $(STRESS_BINS) $(BENCH_BINS) $(PROPERTY_BINS)

TEST_BINS-test-unit        = $(UNIT_BINS)
TEST_BINS-test-integration = $(INTEGRATION_BINS)
TEST_BINS-test-stress      = $(STRESS_BINS)
TEST_BINS-test-property    = $(PROPERTY_BINS)
TEST_LABEL-test-unit        = Unit
TEST_LABEL-test-integration = Integration
TEST_LABEL-test-stress      = Stress
TEST_LABEL-test-property    = Property-Based

GREEN = \033[0;32m
YELLOW = \033[0;33m
RED = \033[0;31m
NC = \033[0m

.PHONY: all test test-unit test-integration test-stress test-property test-all bench clean help
.PHONY: valgrind asan ubsan tsan coverage fuzz fuzz-standalone
.SUFFIXES: .c $(EXE)

all: $(ALL_BINS)

$(ALL_BINS): test_common.h

.c$(EXE):
	@echo "$(GREEN)[BUILD]$(NC) $@"
	@$(cc) $(CFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

$(BENCH_BINS):
	@echo "$(GREEN)[BUILD]$(NC) $@"
	@$(cc) $(CFLAGS) -O3 ${@:.exe=}.c -o $@ $(LDFLAGS) $(LDLIBS)

$(FUZZ_BINS):
	@echo "$(GREEN)[BUILD] $@ (standalone)$(NC)"
	@$(cc) $(CFLAGS) -DSTANDALONE ${@:.exe=}.c -o $@ $(LDFLAGS) $(LDLIBS)

test-unit: $(UNIT_BINS)
test-integration: $(INTEGRATION_BINS)
test-stress: $(STRESS_BINS)
test-property: $(PROPERTY_BINS)
test-unit test-integration test-stress test-property:
	@echo "$(YELLOW)=== Running $(TEST_LABEL-$@) Tests ===$(NC)"
	@failed=0; export $(RUN_ENV); \
	for t in $(TEST_BINS-$@); do [ -f "$$t" ] && { ./$$t || failed=$$((failed + 1)); }; done; \
	if [ $$failed -eq 0 ]; then echo "$(GREEN)All $(TEST_LABEL-$@) tests passed!$(NC)"; \
	else echo "$(RED)$$failed $(TEST_LABEL-$@) test(s) failed$(NC)"; exit 1; fi

test-all: test-unit test-integration test-property test-stress
	@echo "$(GREEN)=== All Tests Passed ===$(NC)"

# Fuzz testing targets
fuzz-standalone: $(FUZZ_BINS)
	@echo "$(YELLOW)=== Running Fuzz Tests (Standalone) ===$(NC)"
	@export $(RUN_ENV); for fuzz in $(FUZZ_BINS); do \
		if [ -f $$fuzz ]; then \
			echo "$(GREEN)[RUN]$$fuzz$(NC)"; \
			./$$fuzz || exit 1; \
		fi; \
	done

fuzz: $(FUZZ_BINS)
	@echo "$(YELLOW)=== Fuzz targets built ===$(NC)"
	@echo "To run fuzzers in standalone mode: make fuzz-standalone"
	@echo "To build with libFuzzer: add -DLIBFUZZER to CFLAGS and link with libFuzzer"

test: test-unit test-integration test-property test-stress
	@echo "$(GREEN)=== Core Tests Passed ===$(NC)"

bench: $(BENCH_BINS)
	@echo "$(YELLOW)=== Running Benchmarks ===$(NC)"
	@export $(RUN_ENV); for bench in $(BENCH_BINS); do \
		if [ -f $$bench ]; then \
			./$$bench; \
		fi; \
	done

# Sanitizer builds
asan:
	$(MAKE) clean all SANITIZE=1
	@echo "$(GREEN)Built with AddressSanitizer$(NC)"

ubsan:
	$(MAKE) clean all CFLAGS="$(CFLAGS) -fsanitize=undefined" LDFLAGS="$(LDFLAGS) -fsanitize=undefined"
	@echo "$(GREEN)Built with UndefinedBehaviorSanitizer$(NC)"

tsan:
	$(MAKE) clean all CFLAGS="$(CFLAGS) -fsanitize=thread" LDFLAGS="$(LDFLAGS) -fsanitize=thread"
	@echo "$(GREEN)Built with ThreadSanitizer$(NC)"

# Memory checking
valgrind: all
	@echo "$(YELLOW)=== Running tests with Valgrind ===$(NC)"
	@export $(RUN_ENV); for test in $(UNIT_BINS) $(INTEGRATION_BINS); do \
		if [ -f $$test ]; then \
			echo "$(YELLOW)[VALGRIND]$(NC) $$test"; \
			valgrind --leak-check=full --error-exitcode=1 --quiet --suppressions=valgrind.supp ./$$test || exit 1; \
		fi; \
	done
	@echo "$(GREEN)Valgrind checks passed!$(NC)"

# Code coverage
coverage:
	$(MAKE) clean all test CFLAGS="$(CFLAGS) --coverage" LDFLAGS="$(LDFLAGS) --coverage"
	@echo "$(YELLOW)=== Generating Coverage Report ===$(NC)"
	@lcov --capture --directory . --output-file coverage.info
	@lcov --remove coverage.info '/usr/*' --output-file coverage.info
	@genhtml coverage.info --output-directory coverage_html
	@echo "$(GREEN)Coverage report generated in coverage_html/$(NC)"

# Cleanup
clean:
	@echo "$(YELLOW)[CLEAN]$(NC) Removing test binaries and artifacts"
	@rm -f $(ALL_BINS) $(FUZZ_BINS)
	@rm -f *.gcda *.gcno *.gcov coverage.info
	@rm -rf coverage_html
	@rm -f /tmp/test_sepal_*.db

# Help
help:
	@echo "$(GREEN)libsepal Test Suite$(NC)"
	@echo ""
	@echo "Targets:"
	@echo "  $(YELLOW)test$(NC)              - Run unit + integration + property tests"
	@echo "  $(YELLOW)test-unit$(NC)         - Run only unit tests"
	@echo "  $(YELLOW)test-integration$(NC)  - Run only integration tests"
	@echo "  $(YELLOW)test-stress$(NC)       - Run stress tests"
	@echo "  $(YELLOW)test-property$(NC)     - Run property-based tests"
	@echo "  $(YELLOW)test-all$(NC)          - Run all tests (including stress)"
	@echo "  $(YELLOW)bench$(NC)             - Run performance benchmarks"
	@echo "  $(YELLOW)fuzz$(NC)              - Build fuzz test targets"
	@echo "  $(YELLOW)fuzz-standalone$(NC)   - Build and run fuzz tests in standalone mode"
	@echo "  $(YELLOW)valgrind$(NC)          - Run tests with Valgrind"
	@echo "  $(YELLOW)asan$(NC)              - Build with AddressSanitizer"
	@echo "  $(YELLOW)ubsan$(NC)             - Build with UndefinedBehaviorSanitizer"
	@echo "  $(YELLOW)tsan$(NC)              - Build with ThreadSanitizer"
	@echo "  $(YELLOW)coverage$(NC)          - Generate code coverage report"
	@echo "  $(YELLOW)clean$(NC)             - Remove all test binaries"
	@echo "  $(YELLOW)help$(NC)              - Show this help message"
