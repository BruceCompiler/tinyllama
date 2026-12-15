# TinyLLaMA

A lightweight LLaMA inference engine written in Pure C.

## Introduction

TinyLLaMA is a lightweight inference engine designed to explore the fundamental principles of LLM(Large Language Model) inference through a minimal and transparent C implementation.

The project focuses on understanding how modern Transformer-based language models work at a low level, from model loading and tensor operations to autoregressive text generation.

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
