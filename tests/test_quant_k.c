#include "quant_k.h"
#include <stdio.h>
#include <string.h>


static void test_quantk_q4_k(void)
{
    block_q4_K mock_block;
    memset(&mock_block, 0, sizeof(mock_block));

    // d = 1.0 
    u16 fp16_one = 0x3C00;
    memcpy(&mock_block.d, &fp16_one, 2);

    // dmin = 0.5
    u16 fp16_half = 0x3800;
    memcpy(&mock_block.dmin, &fp16_half, 2);

    mock_block.scales[0] = 2;
    mock_block.scales[4] = 1;

    // low-bit is 5, high-bit is 10
    mock_block.qs[0] = 0xA5;

    f32 output_dst[QK_K];
    memset(output_dst, 0, sizeof(output_dst));

    dequant_q4_k(output_dst, &mock_block, QK_K);

    // sub-block 0 scale = 2, min = 1
    // global d = 1.0, dmin = 0.5 
    // sub_d = 1.0 * 2 = 2.0 sub_min = 1 * 0.5 = 0.5
    // first element q0 = 5 -> expected = 2.0 * 5 - 0.5 = 9.5
    // second element q1 = 10 -> expected = 2.0 * 10 - 0.5 = 19.5 
    
    printf("Calculating...\n");
    printf("out[0] = %.2f (expected value: 9.50)\n", output_dst[0]);
    printf("out[0] = %.2f (expected value: 19.50)\n", output_dst[1]);

}

int main()
{
    test_quantk_q4_k();
    return 0;
}
