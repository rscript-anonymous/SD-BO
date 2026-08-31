function [y_min_AELG, TIME_AELG, EI_history, explore_flag, x_best_AELG] = AELG_method(design_ini, y_ini, m, dim, lb, ub, test_function)
% AELG adaptive sequential optimization (R‑style stagnation‑driven switching)
%   - Uses particle swarm optimization (PSO) for all acquisition function optimizations.
%   - Initially uses LCB rule to switch between EI and EN.
%   - Collects EI of the first 20 actual trials; computes stagnation threshold
%     as 1% of median(first 20 EI). Once a trial's EI falls below this threshold,
%     the method switches to a sliding‑window 2‑sigma rule for the remaining trials.
%   - In the second phase: if current candidate EI < mean(last 10 EI) - 2*std(last 10 EI)
%     then EN exploration is used, otherwise EI exploitation is used.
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
%   y_min_AELG   : m×1 best observed value after each iteration
%   TIME_AELG    : m×1 cumulative time after each iteration
%   EI_history   : m×1 EI value recorded at each iteration
%   explore_flag : m×1 logical, true if EN was used, false if EI was used
%   x_best_AELG  : 1×(dim+1) final best point [x, f(x)]

design = design_ini;
y = y_ini;

y_min_AELG = NaN(m,1);
TIME_AELG = NaN(m,1);
EI_history = NaN(m,1);
explore_flag = false(m,1);
total_time = 0;

% Particle swarm options (can be tuned)
ps_options = optimoptions('particleswarm', ...
    'SwarmSize', 50, ...                % number of particles
    'MaxIterations', 200, ...           % maximum iterations
    'Display', 'off');

% AELG specific parameters
beta = 0.01;                 % LCB relaxation factor
kappa_lcb = norminv(0.95);    % 0.95 quantile of standard normal (~1.645)

first20_ei = [];              % stores EI of first 20 actual trials
stagnation_threshold = [];
use_2sigma = false;           % flag for switching to second phase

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

    % Compute EI candidate using PSO
    obj_fun_EI = @(x) NEI_value(x, GP, y_best);   % NEI_value returns -EI, so we minimize
    [x_cand, fval] = particleswarm(obj_fun_EI, dim, lb, ub, ps_options);
    ei_candidate = -fval;   % convert back to positive EI value

    % ========== Decision rule based on current phase ==========
    if ~use_2sigma
        % ----- First phase: LCB rule -----
        lcb_val = LCB_value(x_cand, GP, kappa_lcb);
        if lcb_val < y_best - beta * abs(y_best)
            x_new = x_cand;
            ei_new = ei_candidate;
            explore_now = false;
        else
            % Switch to EN exploration
            theta = GP.KernelInformation.KernelParameters;
            theta = theta(1:end-1)';      % length scales
            K = K_matrix_matern52(design, theta);
            if rcond(K) < 1e-12
                K = K + 1e-6 * eye(size(K));
            end
            obj_fun_EN = @(x) EN_value_matern52(x, design, K, theta);
            x_new = particleswarm(obj_fun_EN, dim, lb, ub, ps_options);
            ei_new = EI_value(x_new, GP, y_best);
            explore_now = true;
        end
    else
        % ----- Phase 2: Sliding window 2σ rule -----
        win_start = k - 9;   % k >= 20 ensures win_start >= 11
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

    % Evaluate new point and update dataset
    y_new = test_function(x_new);
    design = [design; x_new];
    y = [y; y_new];

    % Record outputs
    EI_history(k+1) = ei_new;
    explore_flag(k+1) = explore_now;

    % ========== Stagnation threshold detection ==========
    if length(first20_ei) < 20
        first20_ei = [first20_ei, ei_new];
        if length(first20_ei) == 20
            stagnation_threshold = median(first20_ei) * 0.01;
            fprintf('AELG: collected 20 trial EIs, stagnation threshold = %.6f\n', stagnation_threshold);
        end
    else
        % Check if stagnation is detected and switch to 2‑sigma phase
        if ~use_2sigma && ~isempty(stagnation_threshold) && ei_new < stagnation_threshold
            use_2sigma = true;
            fprintf('AELG: EI = %.6f < stagnation threshold, switching to 2‑sigma method.\n', ei_new);
        end
    end

    total_time = total_time + toc;
    y_min_AELG(k+1) = min(y);
    TIME_AELG(k+1) = total_time;
end

[~, idx] = min(y);
x_best_AELG = [design(idx,:), y(idx)];
end