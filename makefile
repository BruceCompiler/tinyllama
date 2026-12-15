.PHONY: run 

run-%:
	mkdir -p build/tests
	cc @compile_flags.txt tests/test_$*.c src/*.c -o build/tests/test_$* -lm
	./build/tests/test_$*

bin/llama: main.c src/*.c
	mkdir -p bin 
	cc @compile_flags.txt -Isrc -O3 -march=native main.c src/*.c -o bin/llama -lm 

run: bin/llama 
	./bin/llama 

