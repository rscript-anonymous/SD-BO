function [y_min_EI, TIME_EI, x_best_EI] = EI_method(design_ini, y_ini, m, dim, lb, ub, test_function)
% Pure EI sequential optimization using Particle Swarm Optimization (PSO).
%
% Inputs:
%   design_ini   : n_ini×dim initial design matrix
%   y_ini        : n_ini×1 initial response vector
%   m            : number of sequential iterations
%   dim          : dimension of search space
%   lb, ub       : 1×dim vectors of lower/upper bounds
%   test_function: handle to the objective function f(x) -> scalar
%
% Outputs:
%   y_min_EI     : m×1 best observed value after each iteration
%   TIME_EI      : m×1 cumulative time after each iteration
%   x_best_EI    : 1×(dim+1) final best point [x, f(x)]

design = design_ini;
y = y_ini;

y_min_EI = NaN(m,1);
TIME_EI = NaN(m,1);
total_time = 0;

% Particle swarm options (can be tuned according to problem dimension)
ps_options = optimoptions('particleswarm', ...
    'SwarmSize', 50, ...
    'MaxIterations', 200, ...
    'Display', 'off');

for k = 0:m-1
    tic;
    try
        GP = fitrgp(design, y, ...
            'Basis','constant','KernelFunction', 'matern52', ...
            'Sigma', 1e-6, 'SigmaLowerBound', 1e-7, ...
            'Standardize', false);
    catch
        fprintf('EI: GP fitting failed at iteration %d.\n', k);
        break;
    end
    
    y_best = min(y);
    % NEI_value returns negative EI (minimization), so we minimize it directly
    obj_fun = @(x) NEI_value(x, GP, y_best);
    x_next = particleswarm(obj_fun, dim, lb, ub, ps_options);
    y_next = test_function(x_next);
    
    design = [design; x_next];
    y = [y; y_next];
    total_time = total_time + toc;
    
    y_min_EI(k+1) = min(y);
    TIME_EI(k+1) = total_time;
end

[~, idx] = min(y);
x_best_EI = [design(idx,:), y(idx)];
end