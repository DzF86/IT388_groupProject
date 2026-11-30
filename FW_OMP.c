// the omp implementation of Floyd-Warshall's algorithm
#include <stdio.h>
#include <omp.h>



//prints out the 
void display(const int *graph, int n)
{
    for(int i = 0; i < n; i++){
        for(int j = 0; j < n; j++){
            //temp need to account for convertion from defined set to 2d array set
            if(graph[i*j+i] != -1){
                printf("  INF");
            }else{
                printf("%5d", graph[i*j+i]);
            }
        }
        printf("\n");
    }
}

main(int argc, char **argv){
    //will use the same generation like in the mpi version for graph gerneration
    int * shortestPath = malloc(n*n*sizeof(int));
    //need creation graph A same way as in mpi
    int* A;
    display(A,n);
    //start time
    double start = omp_get_wtime();
    for(int k = 0;k<n;k++){
        #pragma omp parallel for 
        for(int i = 0;i<;i++){
            for(int j = 0;j<;j++){
                if(A[i*k+i] != INF)
                    if (shortestPath[i*j+i]< (A[i*k+i] + A[k*j+k]))
                        shortestPath[i*j+i] = (A[i*k+i] + A[k*j+k]);
            }
        }
    }
    double elapsed = omp_get_wtime();
    double totalTime = elapsed-start; 
    //end time

    display(shortestPath,n);
    printf("Omp total time: %f\n",totalTime);
}