"""
The function sigd is implemented from:
G. Braun, S. Pokutta, D. Tu, and S. Wright.
Blended conditional gradients: the unconditioning of conditional gradients.
In Proceedings of the 36th International Conference on Machine Learning, pages 735 −− 743, 2019.
"""

# Line Search
def segment_search(f, grad_f, x, y, tol=1e-6, stepsize=True):
    
    '''
    Minimizes f over [x, y] i.e. f(x+gamma*(y-x)) as a function of scalar gamma in [0,1]
    '''
    
    # restrict segment of search to [x, y]
    d = (y-x).copy()
    left, right = x.copy(), y.copy()
    
    # if the minimum is at an endpoint
    if np.dot(d, grad_f(x))*np.dot(d, grad_f(y)) >= 0:
        if f(y) <= f(x):
            return y, 1
        else:
            return x, 0
    
    # apply golden-section method to segment
    gold = (1+np.sqrt(5))/2
    improv = np.inf
    while improv > tol:
        old_left, old_right = left, right
        new = left+(right-left)/(1+gold)
        probe = new+(right-new)/2
        if f(probe) <= f(new):
            left, right = new, right
        else:
            left, right = left, probe
        improv = np.linalg.norm(f(right)-f(old_right))+np.linalg.norm(f(left)-f(old_left))
    x_min = (left+right)/2
    
    # compute step-size gamma
    gamma = np.nan
    if stepsize == True:
        for i in range(len(d)):
            if d[i] != 0:
                gamma = (x_min[i]-x[i])/d[i]
                break
                
    return x_min, gamma

def sigd(f, grad_f, x, S, alpha):
    """
    f: function
    grad_f: gradient
    x: starting vector
    S: list of atoms
    alpha: convex coefficients of x
    """
    
    '''
    Simplex Gradient Descent
    '''
    
    g = np.dot(S, grad_f(x))
    e, k = np.ones(len(S)), len(S)
    d = g-np.dot(g, e)*e/k
    
    if np.linalg.norm(d) == 0:
        return S[0], [S[0]], [1]
    
    eta = np.inf
    for i in range(len(alpha)):
        if d[i] > 0:
            eta = min(eta, alpha[i]/d[i])
    beta = np.array(alpha)-eta*d
    y = np.dot(beta, S)

    if f(x) >= f(y):
        idx = list(beta > 0)
        return y, list(compress(S, idx)), list(compress(beta, idx))
    
    else:
        x, gamma = segment_search(f, grad_f, x, y)
        return x, S, list((1-gamma)*np.array(alpha)+gamma*beta)

def find_index(v, S):
    
    for i in range(len(S)):
        if np.all(S[i] == v):
            return i

def fcfw(f, grad_f, V, x, p, x_star, max_iter=np.inf, f_tol=1e-6, sub_f_tol=1e-6, sub_sigd=True):
    
    S, alpha = [x.copy()], [1]
    values, sparsity = [np.linalg.norm(x-x_star, p)], [1]
    f_improv = np.inf
    
    while len(values) < max_iter and f_improv > f_tol:

        f_old = f(x)
        
        v = V[np.argmin(np.dot(V, grad_f(x)))]
        
        idx = find_index(v, S)
        if idx == -1:
            S.append(v)
            alpha.append(0)
        
        if sub_sigd == True:
            sub_improv = np.inf
            while sub_improv > sub_f_tol:
                sub_f_old = f(x)
                x, S, alpha = sigd(f, grad_f, x, S, alpha)
                sub_improv = sub_f_old-f(x)
        
        else:
            sub_improv = np.inf
            while sub_improv > sub_f_tol:
                sub_f_old = f(x)
                idx = np.argmin(np.dot(S, grad_f(x)))
                v = S[idx]
                x, gamma = segment_search(f, grad_f, x, v)
                alpha = list(map(lambda ai: (1-gamma)*ai, alpha))
                alpha[idx] += gamma
                sub_improv = sub_f_old-f(x)
                
        values.append(np.linalg.norm(x-x_star, p))
        sparsity.append(np.sum(np.array(alpha) > 1e-15))
        f_improv = f_old-f(x)
    
    return values, sparsity
