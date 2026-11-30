# IT388_groupProject
project for IT388
Level of GenAI use: Level 4 
SEQ Methods
-GenerateGraph makes a graph with random values, connections and weight based on a random seed
-MatrixCheckSum sums up the total weight of the graph and the number of INF withing the graph
-printMatrix prints the current matrix out to the console 
how it works: 3 nested for loops go though the graph comparing nodes and setting the new shorted distance between two nodes as that distance if its shorter then the current saved distance
|------------------------|
MPI Methods
-GenerateGraph makes a graph with random values, connections and weight based on a random seed
-MatrixCheckSum sums up the total weight of the graph and the number of INF withing the graph
-printMatrix prints the current matrix out to the console 
-parse_args checks the arguments provided to make sure that they will work before setting them
how it works: same as seq but takes each row and sends them to a core which takes the information and makes comparsions for the given row. then after each core is done the information in gathered into one matric which the rank zero core prints out
|------------------------|
OMP Methods
-GenerateGraph makes a graph with random values, connections and weight based on a random seed
-printMatrix prints the current matrix out to the console 
how it works: same base as the seq version however the interior for loop of the alg is changed to be a OMP parallel for whch means each thread reads from the row directly.

