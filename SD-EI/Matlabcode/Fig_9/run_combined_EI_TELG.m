function [y_min_EI, y_min_TELG, TIME_EI, TIME_TELG, x_best_EI, x_best_TELG, EI_history_TELG, explore_flag_TELG] = ...
    run_combined_EI_TELG(design_ini, y_ini, m, dim, lb, ub, yagidesign, fc, BW, ang, Z0, constraints)
% Combined execution of EI and TELG optimization.
%   - First m/3 iterations: both branches share the same dataset (EI criterion).
%   - From iteration m/3 + 1 onward: branches become independent.
%   - TELG branch uses a sliding window of the last 10 EI values to decide between EI and EN:
%       if current EI < mean(window) - 2*std(window) -> use EN, otherwise use EI.
%
% Inputs:
%   design_ini : n_ini×dim initial design
%   y_ini      : n_ini×1 initial response
%   m          : number of sequential experiments
%   dim        : dimension
%   lb, ub     : parameter bounds
%   yagidesign, fc, BW, ang, Z0, constraints : parameters required by the objective function
%   ei_threshold : (unused, kept for compatibility)
%
% Outputs:
%   y_min_EI, y_min_TELG : m×1 historical best value after each iteration
%   TIME_EI, TIME_TELG   : m×1 cumulative time per iteration
%   x_best_EI, x_best_TELG : 1×(dim+1) final optimal parameters and objective value
%   EI_history_TELG      : m×1 EI value computed at each iteration for the TELG branch
%   explore_flag_TELG    : m×1 logical vector, true when EN is used, false otherwise

% Initialize datasets (identical at start)
design_EI = design_ini;
y_EI = y_ini;
design_TELG = design_ini;
y_TELG = y_ini;

% Common dataset for the shared phase (first 19 steps)
design_common = design_ini;
y_common = y_ini;

% Preallocate outputs
y_min_EI = NaN(m,1);
y_min_TELG = NaN(m,1);
TIME_EI = NaN(m,1);
TIME_TELG = NaN(m,1);
EI_history_TELG = NaN(m,1);
explore_flag_TELG = false(m,1);   % new logical output

total_time_EI = 0;
total_time_TELG = 0;

% Options for simulated annealing
options = saoptimset('Display','off','MaxIter',1000,'TemperatureFcn',@temperaturefast);

% Helper: random feasible initial point
    function x0 = random_start()
        x0 = lb + (ub - lb) .* rand(1, dim);
    end

% Sequential design loop (k = 0...m-1)
for k = 0:m-1
    if k < max(10,m/2)
        % ===== Shared phase (first 10 sequential points) =====
        try
            GP_common = fitrgp(design_common, y_common, ...
                'Basis','constant','KernelFunction','matern52',...
                'ConstantSigma', true, 'Sigma', 1e-6);
        catch
            fprintf('GP model fitting failed at iteration %d.\n', k);
            break;
        end
        
        y_best_common = min(y_common);
        obj_fun = @(x) NEI_value(x, GP_common, y_best_common);
        
        tic;
        x0 = random_start();
        out = simulannealbnd(obj_fun, x0, lb, ub, options);
        current_EI = -obj_fun(out);
        elapsed = toc;
        
        % Record EI value (used later for the sliding window)
        EI_history_TELG(k+1) = current_EI;
        % In shared phase, no EN is used
        explore_flag_TELG(k+1) = false;
        
        % Evaluate the chosen point (real experiment)
        x_next = out;
        y_next = yagi_objective_function_surrogate(yagidesign, x_next, fc, BW, ang, Z0, constraints);
        
        % Update common dataset and synchronize both branches
        design_common = [design_common; x_next];
        y_common = [y_common; y_next];
        design_EI = design_common;
        y_EI = y_common;
        design_TELG = design_common;
        y_TELG = y_common;
        
        total_time_EI = total_time_EI + elapsed;
        total_time_TELG = total_time_EI;   % equal time during shared phase
        
    else
        % ===== Independent phase (from 11th point onward) =====
        
        % ---------- EI branch (always uses EI) ----------
        tic;
        GP_EI = fitrgp(design_EI, y_EI, ...
            'Basis','constant','KernelFunction','matern52',...
            'ConstantSigma', true, 'Sigma', 1e-6);
        obj_fun_EI = @(x) NEI_value(x, GP_EI, min(y_EI));
        x_next_EI = simulannealbnd(obj_fun_EI, random_start(), lb, ub, options);
        y_next_EI = yagi_objective_function_surrogate(yagidesign, x_next_EI, fc, BW, ang, Z0, constraints);
        design_EI = [design_EI; x_next_EI];
        y_EI = [y_EI; y_next_EI];
        total_time_EI = total_time_EI + toc;
        
        % ---------- TELG branch (adaptive EI/EN) ----------
        tic;
        GP_TELG = fitrgp(design_TELG, y_TELG, ...
            'Basis','constant','KernelFunction','matern52',...
            'ConstantSigma', true, 'Sigma', 1e-6);
        
        % Current EI candidate
        y_best_TELG = min(y_TELG);
        obj_fun_EI_temp = @(x) NEI_value(x, GP_TELG, y_best_TELG);
        x0_TELG = random_start();
        out_TELG = simulannealbnd(obj_fun_EI_temp, x0_TELG, lb, ub, options);
        current_EI_TELG = -obj_fun_EI_temp(out_TELG);
        
        % Sliding window: last 10 recorded EI values
        win_start = k - 9;   % k >= 19 => win_start >= 1
        hist_EI = EI_history_TELG(win_start : k);
        mu_EI = mean(hist_EI);
        sigma_EI = std(hist_EI);
        
        % Decision rule
        if current_EI_TELG < mu_EI - 2 * sigma_EI
            % Use EN (explore)
            kernel_params = GP_TELG.KernelInformation.KernelParameters;
            theta_seq = kernel_params(1:end-1)';
            K = K_matrix_matern52(design_TELG, theta_seq);
            K = K + eye(size(K)) * 1e-6;
            obj_fun_EN = @(x) EN_value_matern52(x, design_TELG, K, theta_seq);
            x_best_TELG_next = simulannealbnd(obj_fun_EN, random_start(), lb, ub, options);
            explore_flag_TELG(k+1) = true;   % EN was used
        else
            % Use EI (exploit)
            x_best_TELG_next = out_TELG;
            explore_flag_TELG(k+1) = false;  % EI was used
        end
        
        % Record current EI value for future windows
        EI_history_TELG(k+1) = current_EI_TELG;
        
        % Evaluate and update TELG dataset
        y_next_TELG = yagi_objective_function_surrogate(yagidesign, x_best_TELG_next, fc, BW, ang, Z0, constraints);
        design_TELG = [design_TELG; x_best_TELG_next];
        y_TELG = [y_TELG; y_next_TELG];
        total_time_TELG = total_time_TELG + toc;
    end
    
    % Record best observed values after this iteration
    y_min_EI(k+1) = min(y_EI);
    y_min_TELG(k+1) = min(y_TELG);
    TIME_EI(k+1) = total_time_EI;
    TIME_TELG(k+1) = total_time_TELG;
end

% Extract final optimal points
[~, idx_EI] = min(y_EI);
x_best_EI = [design_EI(idx_EI,:), y_EI(idx_EI)];
[~, idx_TELG] = min(y_TELG);
x_best_TELG = [design_TELG(idx_TELG,:), y_TELG(idx_TELG)];

end