function [y_min, TIME_vector, Matrix_x_best_greed] = greed_method(design_ini, y_ini, m, dim, lb, ub, prob_fixed_greedy, yagidesign,fc,BW,ang,Z0,constraints)
    % This function implements the Greedy-EGO method.
    % Now uses Particle Swarm Optimization (PSO) for the EI optimization step.
    % Inputs:
    %   design_ini : n_ini×dim initial design
    %   y_ini      : n_ini×1 initial response
    %   m          : number of sequential experiments
    %   dim        : dimension
    %   lb, ub     : parameter bounds
    %   prob_fixed_greedy: extra exploration probability
    %   yagidesign, fc, BW, ang, Z0, constraints : parameters required by the objective function
    % Outputs:
    %   y_min: m×1 historical best value after each iteration
    %   TIME_vector   : m×1 cumulative time per iteration
    %   Matrix_x_best_greed : 1×(dim+1) final optimal parameters and objective value

    design_seq = design_ini;
    y_seq = y_ini;
    TIME_vector = zeros(m, 1);
    y_min = zeros(m, 1);
    
    % Particle swarm options suitable for 6-dimensional problems
    ps_options = optimoptions('particleswarm', ...
        'SwarmSize', 100, ...         % larger swarm for better global search
        'MaxIterations', 500, ...     % more iterations for thorough exploration
        'FunctionTolerance', 1e-8, ...
        'Display', 'off');
    
    for k = 0:m-1
        tic;
        try
            GP_seq = fitrgp(design_seq, y_seq, 'Basis', 'constant', 'KernelFunction', 'matern52', ...
            'Sigma', 1e-6, 'SigmaLowerBound', 1e-7, ...
            'Standardize', false);
        catch
            fprintf('GP_seq model fitting failed, skipping this iteration.\n');
            break;
        end
        
        u = prob_fixed_greedy;
        prob = rand(1);
        
        if prob < u
            x_best_GSA = (ub - lb).*rand(1, dim) + lb;
            y_best_GSA = yagi_objective_function_surrogate(yagidesign,x_best_GSA,fc,BW,ang,Z0,constraints);
        else
            obj_fun = @(x) NEI_value(x, GP_seq, min(y_seq));
            x_best_GSA = particleswarm(obj_fun, dim, lb, ub, ps_options);   % replace SA with PSO
            y_best_GSA = yagi_objective_function_surrogate(yagidesign,x_best_GSA,fc,BW,ang,Z0,constraints);
        end
        
        design_seq = [design_seq; x_best_GSA];
        y_seq = [y_seq; y_best_GSA];
        y_min(k+1) = min(y_seq);
        TIME_vector(k+1) = toc;
    end
    Matrix_x_best_greed = [design_seq(find(y_seq == min(y_seq)),:), min(y_seq)];
end
