#include <assert.h>
#include <stdio.h>
#include "tensor.h"

static void run_test(const char* name, void(*fn)(void))
{
    printf("[RUN] %s\n", name);
    fflush(stdout);
    fn();
    printf("[OK] %s\n", name);
}

void test_matmul(void)
{
    printf("\n[Matmul Uint Test]\n");

    // Define matrix shape: A(2x2) B(2x2) output: C(2x2)
    u32 shape_a[] = {2, 2};
    u32 shape_b[] = {2, 2};
    u32 shape_c[] = {2, 2};

    Tensor* A = tensor_create(2, shape_a);
    Tensor* B = tensor_create(2, shape_b);
    Tensor* C = tensor_create(2, shape_c);

    A->data[0] = 1.0f;
    A->data[1] = 2.0f;
    A->data[2] = 3.0f;
    A->data[3] = 4.0f;

    
    B->data[0] = 5.0f;
    B->data[1] = 6.0f;
    B->data[2] = 7.0f;
    B->data[3] = 8.0f;

    tensor_matmul(A, B, C);

    printf("%.2f %.2f\n", C->data[0], C->data[1]);
    printf("%.2f %.2f\n", C->data[2], C->data[3]);


    tensor_free(A);
    tensor_free(B);
    tensor_free(C);
}

static void test_linear(void)
{
    // W = [[1, 2, 3]
    //      [4, 5, 6]]  n_in = 3, n_out = 3
    f32 w[] = {1, 2, 3, 4, 5, 6};
    f32 x[] = {1, 2, 3};
    f32 y[2] = {0};

    linear(y, x, w, 3, 3);

    assert(y[0] == 14.0f);
    assert(y[1] == 32.0f);
}

int main()
{
    test_matmul();
    run_test("test_linear", test_linear);
    return 0;
}
