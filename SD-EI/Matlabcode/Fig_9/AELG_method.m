function [y_min_AELG, TIME_AELG, EI_history, explore_flag, x_best_AELG] = ...
    AELG_method(design_ini, y_ini, m, dim, lb, ub, yagidesign, fc, BW, ang, Z0, constraints)
% AELG adaptive sequential optimization (Particle Swarm for 6D problems).
%   Phase 1: LCB-based switch between EI and EN, collecting the first 20 actual EI values.
%             When the 20th point's EI falls below median(first20) * 0.01, switch to Phase 2.
%   Phase 2: Sliding-window EI statistics (last 10 points) decide between EI and EN.
%             If candidate EI < mean(last10) - 2*std(last10) -> EN, else EI.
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
%   y_min_AELG   : m×1 historical best value after each iteration
%   TIME_AELG    : m×1 cumulative time per iteration
%   EI_history   : m×1 actual EI value recorded at each iteration (of the chosen point)
%   explore_flag : m×1 logical, true if EN was used, false if EI was used
%   x_best_AELG  : 1×(dim+1) final optimal parameters and objective value

design = design_ini;
y = y_ini;

y_min_AELG = NaN(m,1);
TIME_AELG = NaN(m,1);
EI_history = NaN(m,1);
explore_flag = false(m,1);
total_time = 0;

% Algorithm parameters (matching R code)
beta = 0.01;
kappa = norminv(0.99);   % ~1.645, as in R (qnorm(0.95))

% Phase control
first20_ei = zeros(20,1);   % store first 20 actual EI values
n_first20 = 0;              % counter for collected points
stagnation_threshold = NaN;
use_2sigma = false;         % flag to switch to Phase 2

% Particle swarm options suitable for 6-dimensional problems
ps_options = optimoptions('particleswarm', ...
    'SwarmSize', 100, ...         % larger swarm for better global search
    'MaxIterations', 500, ...     % more iterations for thorough exploration
    'FunctionTolerance', 1e-8, ...
    'Display', 'off');

for k = 0:m-1
    tic;
    % Fit GP model
    try
        GP = fitrgp(design, y, ...
            'Basis','constant','KernelFunction', 'matern52', ...
            'Sigma', 1e-6, 'SigmaLowerBound', 1e-7, ...
            'Standardize', false);
    catch
        fprintf('AELG: GP fitting failed at iteration %d.\n', k);
        break;
    end
    y_best = min(y);
    
    % Always compute the EI candidate and its value
    obj_fun_EI = @(x) NEI_value(x, GP, y_best);
    x_cand = particleswarm(obj_fun_EI, dim, lb, ub, ps_options);
    ei_candidate = -obj_fun_EI(x_cand);
    
    if ~use_2sigma
        % ===== Phase 1: LCB-based switch =====
        lcb_val = LCB_value(x_cand, GP, kappa);
        if lcb_val < y_best - beta * abs(y_best)
            x_new = x_cand;
            ei_new = ei_candidate;
            explore_now = false;
        else
            % Switch to EN exploration
            theta = GP.KernelInformation.KernelParameters;
            theta = theta(1:end-1)';
            K = K_matrix_matern52(design, theta);
            if rcond(K) < 1e-12, K = K + 1e-6*eye(size(K)); end
            obj_fun_EN = @(x) EN_value_matern52(x, design, K, theta);
            x_new = particleswarm(obj_fun_EN, dim, lb, ub, ps_options);
            ei_new = EI_value(x_new, GP, y_best);
            explore_now = true;
        end
    else
        % ===== Phase 2: Sliding window 2σ rule =====
        % Take the last 10 actual EI values (already recorded)
        win_start = k - 9;   
        recent_EI = EI_history(win_start : k);
        mu_EI = mean(recent_EI);
        sigma_EI = std(recent_EI);
        
        if ei_candidate < mu_EI - 2*sigma_EI
            % EI significantly low -> EN
            theta = GP.KernelInformation.KernelParameters;
            theta = theta(1:end-1)';
            K = K_matrix_matern52(design, theta);
            if rcond(K) < 1e-12, K = K + 1e-6*eye(size(K)); end
            obj_fun_EN = @(x) EN_value_matern52(x, design, K, theta);
            x_new = particleswarm(obj_fun_EN, dim, lb, ub, ps_options);
            ei_new = EI_value(x_new, GP, y_best);
            explore_now = true;
        else
            x_new = x_cand;
            ei_new = ei_candidate;
            explore_now = false;
        end
    end
    
    % Evaluate the new point
    y_new = yagi_objective_function_surrogate(yagidesign, x_new, fc, BW, ang, Z0, constraints);
    design = [design; x_new];
    y = [y; y_new];
    
    % Record iteration results
    EI_history(k+1) = ei_new;
    explore_flag(k+1) = explore_now;
    total_time = total_time + toc;
    y_min_AELG(k+1) = min(y);
    TIME_AELG(k+1) = total_time;
    
    % ---- Phase 1: collect first 20 actual EI and check stagnation ----
    if ~use_2sigma
        n_first20 = n_first20 + 1;
        first20_ei(n_first20) = ei_new;
        
        if n_first20 == 20
            stagnation_threshold = median(first20_ei) * 0.01;
            fprintf('Collected 20 actual EI values, stagnation threshold = %.6f\n', stagnation_threshold);
        end
        
        % Switch to Phase 2 if threshold is set and current point EI falls below it
        if ~isnan(stagnation_threshold) && ei_new < stagnation_threshold
            use_2sigma = true;
            fprintf('Current EI (%.6f) < stagnation threshold, switching to 2-sigma method.\n', ei_new);
        end
    end
end

% Final best point
[~, idx] = min(y);
x_best_AELG = [design(idx,:), y(idx)];

end