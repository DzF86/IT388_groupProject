/* Sequential Floyd-Warshall.
 *
 * Compile:  gcc -O2 -o fw_seq fw_seq.c
 * Run:      ./fw_seq [n=512] [density=0.3] [seed=42] [max_w=100] [--print]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <omp.h>

#define INF (INT_MAX / 2)
#define IDX(i, j, n) ((size_t)(i) * (size_t)(n) + (size_t)(j))
#define MAX_N 46340

void generate_graph(int *D, int n, double density, int max_w, unsigned seed)
{
    unsigned state = seed;
    for(int i = 0; i < n; i++){
        for(int j = 0; j < n; j++){
            if(i == j){
                D[IDX(i, j, n)] = 0;
            }else{
                double r = (double)rand_r(&state) / (double)RAND_MAX;
                if(r < density){
                    D[IDX(i, j, n)] = 1 + (rand_r(&state) % max_w);
                }else{
                    D[IDX(i, j, n)] = INF;
                }
            }
        }
    }
}

void matrix_checksum(const int *D, int n, long long *sum, long long *inf_count)
{
    long long s = 0, c = 0;
    for(size_t k = 0; k < (size_t)n * (size_t)n; k++){
        if (D[k] >= INF) c++;
        else s += D[k];
    }
    *sum = s;
    *inf_count = c;
}

void print_matrix(const int *D, int n)
{
    for(int i = 0; i < n; i++){
        for(int j = 0; j < n; j++){
            if(D[IDX(i, j, n)] >= INF){
                printf("  INF");
            }else{
                printf("%5d", D[IDX(i, j, n)]);
            }
        }
        printf("\n");
    }
}

int main(int argc, char **argv)
{
    if(argc > 5){
        fprintf(stderr, "too many arguments\n");
        return 1;
    } else if (argc < 5){
        fprintf(stderr, "too few arguments\n");
        return 1;
    }
    int n, max_w;
    int print = 0;
    double density;
    unsigned seed;

    max_w = (int)strtol(argv[1], NULL, 10);
    if(max_w < 1 || max_w > INT_MAX){
        fprintf(stderr, "max_weight must be an integer >= 1, but got \"%s\"\n", argv[1]);
        return 1;
    }

    n = (int)strtol(argv[2], NULL, 10);
    if(n < 1 || n > MAX_N){
        fprintf(stderr, "n must be an integer from 1 to %d, but got \"%s\"\n", MAX_N, argv[2]);
        return 1;
    }

    density = strtod(argv[3], NULL);
    if(!(density >= 0.0 && density <= 1.0)){
        fprintf(stderr, "density must be a number from 0 to 1, but got \"%s\"\n", argv[3]);
        return 1;
    }

    seed = (unsigned)strtoull(argv[4], NULL, 10);

    if(strcmp(argv[5], "--print") == 0){
        print = 1;
    }

    if((long long)(max_w) * (n - 1) >= (long long)INF){
        fprintf(stderr, "n=%d with max_weight=%d is too large: path lengths could reach %lld, "
                "which overflows the INF limit (%d). Use a smaller n or max_weight.\n",
                n, max_w, (long long)(max_w) * (n - 1), INF);
        return 1;
    }

    int *D = malloc((size_t)n * n * sizeof(int));
    generate_graph(D, n, density, max_w, seed);
    if(print){
        printf("Input:\n");
        print_matrix(D, n);
    }

    double t_start = omp_get_wtime();

    for(int k = 0; k < n; k++){
        for(int i = 0; i < n; i++){
            int dik = D[IDX(i, k, n)];
            if(dik >= INF){
                for(int j = 0; j < n; j++){
                    int dkj = D[IDX(k, j, n)];
                    if(dkj >= INF){
                        int through_k = dik + dkj;
                        if(through_k < D[IDX(i, j, n)]){
                            D[IDX(i, j, n)] = through_k;
                        }
                    }
                }
            }
        }
    }

    double t_total = omp_get_wtime() - t_start;

    if(print){
        printf("Shortest paths:\n");
        print_matrix(D, n);
    }

    long long sum, infs;
    matrix_checksum(D, n, &sum, &infs);
    printf("SEQ n=%d density=%.2f seed=%u time=%.6f s checksum=%lld inf_count=%lld\n",
           n, density, seed, t_total, sum, infs);

    free(D);
    return 0;
}
