# TinyLLaMA

A lightweight LLaMA inference engine written in Pure C.

## Introduction

TinyLLaMA is a lightweight inference engine designed to explore the fundamental principles of LLM(Large Language Model) inference through a minimal and transparent C implementation.

The project focuses on understanding how modern Transformer-based language models work at a low level, from model loading and tensor operations to autoregressive text generation.

## Quick Start 

```bash 
mkdir models 
cd models 

# Download a supported model in GGUF format and place it 
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf

# Build and run this inference engine with:
make run
```

## Features

The project focuses on the following components:

- GGUF model loading
- Tensor operations
- Tokenization
- Quantization
- KV Cache management
- Transformer inference
- Autoregressive text generation 

## Requirements

- C compiler(GCC or Clang)
- Make
- GGUF model file 

## Roadmap

- [x] GGUF model laoding
- [x] Tensor operations
- [x] Tokenizer
- [x] Quantization support 
- [x] KV Cache 
- [x] Transformer forward pass 
- [x] Text generation
- [x] SIMD optimization
- [x] Multi-threading support
