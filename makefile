# ===================================================================
# File 		: Makefile
# Target 	: bin/llama(Dynamic) | bin/llama_static(Static)
# ===================================================================

COMMON_FLAGS 		:= @compile_flags.txt
CFLAGS 				:= $(COMMON_FLAGS) -Isrc -O3
LIBS				:= -lm

MAIN 				:= main.c
SRCS 				:= $(wildcard src/*.c)
INCS				:= $(wildcard include/*.c)

BUILD_DIR			:= build
TEST_DIR			:= tests
BIN_DIR 			:= bin

TARGET				:= $(BIN_DIR)/llama
TARGET_STATIC		:= $(BIN_DIR)/llama_static

# --------------------------------------------------------------------
#  Phony Targets
# --------------------------------------------------------------------
.PHONY: all llama static run clean

all: $(TARGET) $(TARGET_STATIC)
	@echo "[+] READY      :: $(TARGET)"
	@echo "[+] READY      :: $(TARGET_STATIC)"

llama: $(TARGET)
	@echo "[+] READY      :: $(TARGET)"

static: $(TARGET_STATIC)
	@echo "[+] READY      :: $(TARGET_STATIC)"

run: $(TARGET)
	@echo "[*] LAUNCHING  :: $(TARGET)"
	@./$(TARGET)

# -------------------------------------------------------------------- 
#  Build Rules
# --------------------------------------------------------------------
$(TARGET): $(MAIN) $(SRCS) $(INCS)
	@mkdir -p $(BIN_DIR)
	@cc $(CFLAGS) -march=native $(filter %.c,$^) -o $@ $(LIBS)
	@echo "[x] BUILT      :: $@"

$(TARGET_STATIC): $(MAIN) $(SRCS) $(INCS)
	@mkdir -p $(BIN_DIR)
	@cc $(CFLAGS) -mavx2 -mfma -static $(filter %.c,$^) -o $@ $(LIBS)
	@echo "[x] BUILT      :: $@"

run-%: tests/test_%.c $(SRCS) $(INCS)
	@mkdir -p $(TEST_DIR)
	@cc $(COMMON_FLAGS) tests/test_$*.c $(SRCS) -o $(TEST_DIR)/test_$* $(LIBS)
	@echo "[x] COMPILED   :: $(TEST_DIR)/test_$*"
	@echo "[*] TESTING    :: test_$*"
	@./$(TEST_DIR)/test_$*

# --------------------------------------------------------------------------------- 
# Cleanup 
# --------------------------------------------------------------------------------- 
clean:
	@if [ -d $(BUILD_DIR) ]; then rm -rf $(BUILD_DIR) && echo "[-] PURGED     :: $(BUILD_DIR)/"; fi
	@if [ -d $(BIN_DIR) ]; then rm -rf $(BIN_DIR) && echo "[-] PURGED     :: $(BIN_DIR)/"; fi
	@echo "[*] WORKSPACE  :: clean"
