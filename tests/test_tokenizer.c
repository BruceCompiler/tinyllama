#include "tokenizer.h"
#include <stdio.h>

void test_tokenizer()
{
    printf("\n[Test Tokenizer]\n");

    const char* prompt = "hello world how are you";
    u32 tokens[64];
    // Convert plain text string into token ID array
    u32 token_cnt = text_to_token(prompt, tokens, 64);
    // Print original input text and total number of generated tokens 
    printf("Input text: %s\nToken count: %u\nToken IDs: ", prompt, token_cnt);
    for(u32 i = 0; i < token_cnt; i++)
    {
        printf("%u ", tokens[i]);
    }
    printf("\n");

    char buf[32];

    token_to_text(tokens[1], buf, 32);
    printf("Token: %u decode text: %s\n", tokens[1], buf);
}

int main()
{
    test_tokenizer();
    return 0;
}
