function [y_min_EI, y_min_TELG, TIME_EI, TIME_TELG, x_best_EI, x_best_TELG, EI_history_TELG, explore_flag_TELG] = ...
    run_combined_EI_TELG(design_ini, y_ini, m, dim, lb, ub, test_function)
% Combined execution of EI and TELG optimization.
%   - First 10 iterations: both branches share the same dataset (EI criterion).
%   - From iteration 11 onward: branches become independent.
%   - TELG branch uses sliding window of last 10 EI values to decide:
%       if current EI < mean(window) - 2*std(window) -> EN, else EI.
% Inputs:
%   design_ini  : n_ini×dim initial design
%   y_ini       : n_ini×1 initial response
%   m           : number of sequential experiments
%   dim         : dimension
%   lb, ub      : parameter bounds
%   test_function : objective function handle
%
% Outputs:
%   y_min_EI, y_min_TELG : m×1 historical best value after each iteration
%   TIME_EI, TIME_TELG   : m×1 cumulative time per iteration
%   x_best_EI, x_best_TELG : 1×(dim+1) final optimal parameters and objective value
%   EI_history_TELG      : m×1 EI value computed at each iteration for TELG branch
%   explore_flag_TELG    : m×1 logical, true if EN was used, false otherwise

% Initialize datasets
design_EI = design_ini;
y_EI = y_ini;
design_TELG = design_ini;
y_TELG = y_ini;

design_common = design_ini;
y_common = y_ini;

% Preallocate
y_min_EI = NaN(m,1);
y_min_TELG = NaN(m,1);
TIME_EI = NaN(m,1);
TIME_TELG = NaN(m,1);
EI_history_TELG = NaN(m,1);
explore_flag_TELG = false(m,1);

total_time_EI = 0;
total_time_TELG = 0;

% Options for simulated annealing
options = saoptimset('Display','off','MaxIter',1000,'TemperatureFcn',@temperaturefast);

for k = 0:m-1
    if k < max(10, m/2)
        % ===== Shared phase (first 10 points) =====
        try
            GP_common = fitrgp(design_common, y_common, ...
                'Basis','constant','KernelFunction','matern52',...
                'ConstantSigma', true, 'Sigma', 1e-6);
        catch
            fprintf('GP fitting failed at iteration %d.\n', k);
            break;
        end
        
        y_best_common = min(y_common);
        obj_fun = @(x) NEI_value(x, GP_common, y_best_common);
        
        tic;
        x0 = lb + (ub-lb).*rand(1,dim);
        out = simulannealbnd(obj_fun, x0, lb, ub, options);
        current_EI = -obj_fun(out);
        elapsed = toc;
        
        % Record EI and flag (no EN in shared phase)
        EI_history_TELG(k+1) = current_EI;
        explore_flag_TELG(k+1) = false;
        
        x_next = out;
        y_next = test_function(x_next);
        
        % Update common dataset and sync branches
        design_common = [design_common; x_next];
        y_common = [y_common; y_next];
        design_EI = design_common;
        y_EI = y_common;
        design_TELG = design_common;
        y_TELG = y_common;
        
        total_time_EI = total_time_EI + elapsed;
        total_time_TELG = total_time_EI;  % same time in shared phase
        
    else
        % ===== Independent phase (from 10th point) =====
        
        % --- EI branch (always EI) ---
        tic;
        GP_EI = fitrgp(design_EI, y_EI, ...
            'Basis','constant','KernelFunction','matern52',...
            'ConstantSigma', true, 'Sigma', 1e-6);
        obj_fun_EI = @(x) NEI_value(x, GP_EI, min(y_EI));
        x0 = lb + (ub-lb).*rand(1,dim);
        x_next_EI = simulannealbnd(obj_fun_EI, x0, lb, ub, options);
        y_next_EI = test_function(x_next_EI);
        design_EI = [design_EI; x_next_EI];
        y_EI = [y_EI; y_next_EI];
        total_time_EI = total_time_EI + toc;
        
        % --- TELG branch (adaptive) ---
        tic;
        GP_TELG = fitrgp(design_TELG, y_TELG, ...
            'Basis','constant','KernelFunction','matern52',...
            'ConstantSigma', true, 'Sigma', 1e-6);
        
        % Current EI candidate
        y_best_TELG = min(y_TELG);
        obj_fun_EI_temp = @(x) NEI_value(x, GP_TELG, y_best_TELG);
        x0_TELG = lb + (ub-lb).*rand(1,dim);
        out_TELG = simulannealbnd(obj_fun_EI_temp, x0_TELG, lb, ub, options);
        current_EI_TELG = -obj_fun_EI_temp(out_TELG);
        
        % Sliding window: last 10 EI values
        win_start = k - 9;   
        hist_EI = EI_history_TELG(win_start : k);
        mu_EI = mean(hist_EI);
        sigma_EI = std(hist_EI);
        
        if current_EI_TELG < mu_EI - 2 * sigma_EI
            % Use EN
            kernel_params = GP_TELG.KernelInformation.KernelParameters;
            theta_seq = kernel_params(1:end-1)';
            K = K_matrix_matern52(design_TELG, theta_seq);
            K = K + eye(size(K))*1e-6;
            obj_fun_EN = @(x) EN_value_matern52(x, design_TELG, K, theta_seq);
            x_best_TELG_next = simulannealbnd(obj_fun_EN, x0_TELG, lb, ub, options);
            explore_flag_TELG(k+1) = true;
        else
            % Use EI
            x_best_TELG_next = out_TELG;
            explore_flag_TELG(k+1) = false;
        end
        
        % Record current EI for future windows
        EI_history_TELG(k+1) = current_EI_TELG;
        
        y_next_TELG = test_function(x_best_TELG_next);
        design_TELG = [design_TELG; x_best_TELG_next];
        y_TELG = [y_TELG; y_next_TELG];
        total_time_TELG = total_time_TELG + toc;
    end
    
    y_min_EI(k+1) = min(y_EI);
    y_min_TELG(k+1) = min(y_TELG);
    TIME_EI(k+1) = total_time_EI;
    TIME_TELG(k+1) = total_time_TELG;
end

% Final best points (original method, may return multiple rows if ties exist)
x_best_EI = [design_EI(find(y_EI == min(y_EI)),:), min(y_EI)];
x_best_TELG = [design_TELG(find(y_TELG == min(y_TELG)),:), min(y_TELG)];

end