/* OpenMP Floyd-Warshall Implementation
 *
 * Compile:  gcc -O2 -Wall -fopenmp -o fw_omp FW_OMP.c
 * Run:      ./fw_omp 4 [n=512] [density=0.3] [seed=42] [max_w=100] [--print]
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <omp.h>

#define INF (INT_MAX / 2)                 
#define IDX(i, j, n) ((size_t)(i) * (size_t)(n) + (size_t)(j))                                              

//  Random graph generator
void generateGraph(int *D, int N, double density, int maxWeight, unsigned int seed) {
    unsigned int state = seed;

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (i == j) {
                D[IDX(i, j, N)] = 0;
            } else {
                double r = (double) rand_r(&state) / (double) RAND_MAX;
                if (r < density) D[IDX(i, j, N)] = 1 + (rand_r(&state) % maxWeight);
                else D[IDX(i, j, N)] = INF;
            }
        }
    }
}

//  Print matrix function
void printMatrix(int *D, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            if (D[IDX(i, j, N)] >= INF) printf("  INF");
            else printf("%5d", D[IDX(i, j, N)]);
        }
        printf("\n");
    }
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <number of threads> [n] [density] [seed] [max_weight] [--print]\n", argv[0]);
        return 0;
    }
    
    int nThreads = atoi(argv[1]);
    int n = 512, maxWeight = 100, print = 0, pos = 0;    
    double density = 0.3;
    unsigned int seed = 42;
    
    for (int a = 2; a < argc; a++) {
        if (strcmp(argv[a], "--print") == 0) print = 1;
        else if (pos == 0) { n = atoi(argv[a]); pos++; }
        else if (pos == 1) { density = atof(argv[a]); pos++; }
        else if (pos == 2) { seed = (unsigned int) strtoul(argv[a], NULL, 10); pos++; }
        else if (pos == 3) { maxWeight = atoi(argv[a]); pos++; }
    }

    if (nThreads < 1 || n < 1) {
        fprintf(stderr, "threads and n must be at least 1\n");
        return 1;
    }
    omp_set_num_threads(nThreads);

    int *A = malloc((size_t)n * n * sizeof(int));
    int *shortestPath = malloc ((size_t)n * n * sizeof(int));
    if (A == NULL || shortestPath == NULL) {
        printf("Memory allocation failed.\n");
        return 1;
    }
    //  Generate the starting graph
    generateGraph(A, n, density, maxWeight, seed);
    if (print) {
        printf("Input:\n");
        printMatrix(A, n);
    }

    memcpy(shortestPath, A, (size_t)n * n * sizeof(int));

    double start = omp_get_wtime();
    for (int k = 0; k < n; k++) {
        //each thread gets a block of rows i; the end of the parallel for
        //is an implicit barrier, so k+1 doesn't start until k is done
        #pragma omp parallel for schedule(static)
        for(int i = 0; i < n; i++){
            int ik = shortestPath[IDX(i, k, n)];
            if(ik >= INF) continue;
            for(int j = 0; j < n; j++){
                int kj = shortestPath[IDX(k, j, n)];
                if(kj >= INF) continue;
                if(ik + kj < shortestPath[IDX(i, j, n)])
                    shortestPath[IDX(i, j, n)] = ik + kj;
            }
        }
    }

    double end = omp_get_wtime();
    double totalTime = end - start;

    if (print) {
        printf("Shortest paths:\n");
        printMatrix(shortestPath, n);
    }

    //  Checksum: sum of reachable distances and count of INF
    long long sum = 0, infs = 0;
    for (size_t k = 0; k < (size_t) n * n; k++) {
        if (shortestPath[k] >= INF) infs++;
        else sum += shortestPath[k];
    }

    printf("OpenMP n=%d threads=%d density=%.2f seed=%u time=%.6f s checksum=%lld inf_count=%lld\n",
           n, nThreads, density, seed, totalTime, sum, infs);

    free(A);
    free(shortestPath);
    
    return 0;
}
