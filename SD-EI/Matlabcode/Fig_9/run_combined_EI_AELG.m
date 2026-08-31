function [y_min_EI, y_min_AELG, TIME_EI, TIME_AELG, x_best_EI, x_best_AELG, EI_history_AELG, explore_flag_AELG] = ...
    run_combined_EI_AELG(design_ini, y_ini, m, dim, lb, ub, yagTidesign, fc, BW, ang, Z0, constraints)
% Combined execution of EI and AELG (now AELG) optimization.
%   - EI branch: always uses EI criterion.
%   - AELG branch (AELG): first floor(m/2) iterations use LCB-based switching,
%     remaining iterations use sliding‑window EI statistics to decide between EI and EN.
%     * In the second half, the first 10 iterations always use EI.
%     * Afterwards: if current EI < mean(last 10 EI) - 2*std(last 10 EI) -> EN, else EI.
%
% Inputs:
%   design_ini : n_ini×dim initial design
%   y_ini      : n_ini×1 initial response
%   m          : number of sequential experiments
%   dim        : dimension
%   lb, ub     : parameter bounds (1×dim)
%   yagidesign, fc, BW, ang, Z0, constraints : parameters required by the objective function
%
% Outputs:
%   y_min_EI, y_min_AELG : m×1 historical best value after each iteration
%   TIME_EI, TIME_AELG   : m×1 cumulative time per iteration
%   x_best_EI, x_best_AELG : 1×(dim+1) final optimal parameters and objective value
%   EI_history_AELG      : m×1 EI value computed at each iteration for the AELG branch
%   explore_flag_AELG    : m×1 logical vector, true when EN is used, false otherwise

% Copy initial design for independent branches
design_EI = design_ini;
y_EI = y_ini;
design_AELG = design_ini;
y_AELG = y_ini;

% Preallocate outputs
y_min_EI = NaN(m,1);
y_min_AELG = NaN(m,1);
TIME_EI = NaN(m,1);
TIME_AELG = NaN(m,1);
EI_history_AELG = NaN(m,1);
explore_flag_AELG = false(m,1);

total_time_EI = 0;
total_time_AELG = 0;

% Options for simulated annealing
options = saoptimset('Display','off','MaxIter',1000,'TemperatureFcn',@temperaturefast);

% Helper: random feasible initial point for SA
    function x0 = random_start()
        x0 = lb + (ub - lb) .* rand(1, dim);
    end

% AELG specific parameters
beta = 0.001;               % relaxation factor for LCB threshold (first half)
kappa_lcb = norminv(0.99);  % LCB quantile (approx 2.326)
half_m = floor(m/2);        % number of iterations for the first phase

% Sequential design loop (k = 0...m-1)
for k = 0:m-1
    
    % ================== EI Branch (always use EI) ==================
    tic;
    GP_EI = fitrgp(design_EI, y_EI, ...
        'Basis','constant','KernelFunction','matern52',...
        'ConstantSigma', true, 'Sigma', 1e-6);
    y_best_EI = min(y_EI);
    obj_fun_EI = @(x) NEI_value(x, GP_EI, y_best_EI);
    x_next_EI = simulannealbnd(obj_fun_EI, random_start(), lb, ub, options);
    y_next_EI = yagi_objective_function_surrogate(yagidesign, x_next_EI, fc, BW, ang, Z0, constraints);
    design_EI = [design_EI; x_next_EI];
    y_EI = [y_EI; y_next_EI];
    total_time_EI = total_time_EI + toc;
    
    % ================== AELG Branch ==================
    tic;
    % Fit GP for AELG
    try
        GP_AELG = fitrgp(design_AELG, y_AELG, ...
            'Basis','constant','KernelFunction','matern52',...
            'ConstantSigma', true, 'Sigma', 1e-6);
    catch
        fprintf('GP model fitting failed for AELG at iteration %d.\n', k);
        break;
    end
    y_best_AELG = min(y_AELG);
    
    % Get EI candidate point and its EI value
    obj_fun_EI_AELG = @(x) NEI_value(x, GP_AELG, y_best_AELG);
    x_cand = simulannealbnd(obj_fun_EI_AELG, random_start(), lb, ub, options);
    ei_candidate = -obj_fun_EI_AELG(x_cand);   % NEI_value returns -EI
    
    % Decide which point to use based on the current phase
    if k < half_m
        % ----- First half: LCB-based switching -----
        lcb_val = LCB_value(x_cand, GP_AELG, kappa_lcb);
        if lcb_val < y_best_AELG - beta * abs(y_best_AELG)
            % High potential: use EI candidate
            x_new = x_cand;
            ei_new = ei_candidate;
            explore_now = false;
        else
            % Low potential: switch to EN (explore)
            theta_seq = GP_AELG.KernelInformation.KernelParameters;
            theta_seq = theta_seq(1:end-1)';   % remove sigma parameter
            K = K_matrix_matern52(design_AELG, theta_seq);
            if rcond(K) < 1e-12   % if nearly singular, regularize
                K = K + 1e-6 * eye(size(K));
            end
            obj_fun_EN = @(x) EN_value_matern52(x, design_AELG, K, theta_seq);
            x_new = simulannealbnd(obj_fun_EN, random_start(), lb, ub, options);
            ei_new = EI_value(x_new, GP_AELG, y_best_AELG);
            explore_now = true;
        end
    else
        % ----- Second half: sliding window EI statistics -----
        local_k = k - half_m;   % iteration count within second half (0-based)
        if local_k < 10
            % First 10 iterations of second half always use EI
            x_new = x_cand;
            ei_new = ei_candidate;
            explore_now = false;
        else
            % Compute statistics on last 10 recorded EI values
            recent_EI = EI_history_AELG((k-9):k);   % last 10 entries (k is already past)
            mu_EI = mean(recent_EI);
            sigma_EI = std(recent_EI);
            if ei_candidate < mu_EI - 2 * sigma_EI
                % EI significantly low -> switch to EN (explore)
                theta_seq = GP_AELG.KernelInformation.KernelParameters;
                theta_seq = theta_seq(1:end-1)';
                K = K_matrix_matern52(design_AELG, theta_seq);
                if rcond(K) < 1e-12
                    K = K + 1e-6 * eye(size(K));
                end
                obj_fun_EN = @(x) EN_value_matern52(x, design_AELG, K, theta_seq);
                x_new = simulannealbnd(obj_fun_EN, random_start(), lb, ub, options);
                ei_new = EI_value(x_new, GP_AELG, y_best_AELG);
                explore_now = true;
            else
                % Normal: keep EI candidate
                x_new = x_cand;
                ei_new = ei_candidate;
                explore_now = false;
            end
        end
    end
    
    % Evaluate the chosen point and update AELG data
    y_new = yagi_objective_function_surrogate(yagidesign, x_new, fc, BW, ang, Z0, constraints);
    design_AELG = [design_AELG; x_new];
    y_AELG = [y_AELG; y_new];
    
    % Record EI value and exploration flag
    EI_history_AELG(k+1) = ei_new;
    explore_flag_AELG(k+1) = explore_now;
    total_time_AELG = total_time_AELG + toc;
    
    % Record current best values
    y_min_EI(k+1) = min(y_EI);
    y_min_AELG(k+1) = min(y_AELG);
    TIME_EI(k+1) = total_time_EI;
    TIME_AELG(k+1) = total_time_AELG;
end

% Extract final optimal points
[~, idx_EI] = min(y_EI);
x_best_EI = [design_EI(idx_EI,:), y_EI(idx_EI)];
[~, idx_AELG] = min(y_AELG);
x_best_AELG = [design_AELG(idx_AELG,:), y_AELG(idx_AELG)];

end

% ================== Local helper functions ==================

function lcb = LCB_value(x, gp_model, kappa)
    % Compute the lower confidence bound at point x
    [mu, sigma] = predict(gp_model, x);
    lcb = mu - kappa * sigma;
end

function ei = EI_value(x, gp_model, y_best)
    % Expected Improvement at point x
    [mu, sigma] = predict(gp_model, x);
    imp = y_best - mu;
    if sigma == 0
        ei = max(imp, 0);
    else
        z = imp / sigma;
        ei = imp * normcdf(z) + sigma * normpdf(z);
    end
end