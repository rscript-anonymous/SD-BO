function [y_min_EI, TIME_EI, x_best_EI] = EI_method(design_ini, y_ini, m, dim, lb, ub, yagidesign, fc, BW, ang, Z0, constraints)
% Pure EI sequential optimization using Particle Swarm Optimization (PSO) for 6D problems.
%
% Inputs:
%   design_ini : n_ini×dim initial design
%   y_ini      : n_ini×1 initial response
%   m          : number of sequential iterations
%   dim        : dimension
%   lb, ub     : 1×dim parameter bounds
%   yagidesign, fc, BW, ang, Z0, constraints : parameters for the objective function
%
% Outputs:
%   y_min_EI   : m×1 historical best value after each iteration
%   TIME_EI    : m×1 cumulative time per iteration
%   x_best_EI  : 1×(dim+1) final optimal parameters and objective value

design = design_ini;
y = y_ini;

y_min_EI = NaN(m,1);
TIME_EI = NaN(m,1);
total_time = 0;

% Particle swarm options suitable for 6-dimensional problems
ps_options = optimoptions('particleswarm', ...
    'SwarmSize', 100, ...         % larger swarm for better global search
    'MaxIterations', 500, ...     % more iterations for thorough exploration
    'FunctionTolerance', 1e-8, ...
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
    obj_fun = @(x) NEI_value(x, GP, y_best);
    x_next = particleswarm(obj_fun, dim, lb, ub, ps_options);   % use PSO
    y_next = yagi_objective_function_surrogate(yagidesign, x_next, fc, BW, ang, Z0, constraints);
    
    design = [design; x_next];
    y = [y; y_next];
    total_time = total_time + toc;
    
    y_min_EI(k+1) = min(y);
    TIME_EI(k+1) = total_time;
end

[~, idx] = min(y);
x_best_EI = [design(idx,:), y(idx)];

end