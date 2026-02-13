Experiments with the Frank-Wolfe method.
=======================================
The Frank-Wolfe method is especially suited to solving the following
problem:

minimize $f(x)$ where $x \in P_1 \cap \cdots \cap P_m$, where $P_i$
are polytopes given by linear minimization oracles. To do this we use
the method described in the paper "Frank-Wolfe Splitting via Augmented
Lagrangian Method"  by Gidel, Pedregosa and Lacoste-Julien, in PMLR
2018.

A particular important example is when $f(x)$ is the binary entropy
function, and many of $P_i$ are the set $\{x \in \{0,1\}^n : \sum_i
a_i x_i \equiv b \mod q\}$, where $q$ is a small integer. We can form
a linear minimization oracle with a state space of size $q$, with
complexity $n q$.


