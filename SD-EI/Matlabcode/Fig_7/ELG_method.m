function [y_min, EMSPE_vector, TIME_vector, Matrix_x_best_entropygreed] = ELG_method(design_ini, y_ini, m, dim, lb, ub, lr_max, lr_min, epoch, test_function)
    % This function implements the ELG-EGO algorithm based on a probabilistic switching mechanism,
    % now using Particle Swarm Optimization (PSO) for acquisition function optimization.
    % Inputs:
    %   design_ini    : n_ini×dim initial design
    %   y_ini         : n_ini×1 initial response
    %   m             : number of sequential experiments
    %   dim           : dimension
    %   lb, ub        : parameter bounds
    %   lr_max, lr_min：Upper and lower bounds of cosine annealing probability
    %   epoch         ：Annealing period
    % Outputs:
    %   y_min: m×1 historical best value after each iteration
    %   TIME_vector   : m×1 cumulative time per iteration
    %   Matrix_x_best_entropygreed : 1×(dim+1) final optimal parameters and objective value

    design_seq = design_ini;
    y_seq = y_ini;
    EMSPE_vector = zeros(m, 1);
    TIME_vector = zeros(m, 1);
    y_min = zeros(m, 1);
    
    % Particle swarm options (can be tuned as needed)
    ps_options = optimoptions('particleswarm', ...
        'SwarmSize', 50, ...          % number of particles
        'MaxIterations', 200, ...     % maximum iterations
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
        
        u = cosine_annealing_warm_restarts(k, lr_max, lr_min, m/epoch, 1);
        prob = rand(1);
        
        kernel_params = GP_seq.KernelInformation.KernelParameters;
        theta_seq = kernel_params(1:end-1)';
        
        if prob < u
            % Optimize EN criterion using PSO
            K = K_matrix_matern52(design_seq, theta_seq);
            K = K + eye(size(K)) * 1e-6;
            obj_fun = @(x) EN_value_matern52(x, design_seq, K, theta_seq);
            x_best_GSA = particleswarm(obj_fun, dim, lb, ub, ps_options);
        else
            % Optimize (negative) EI using PSO
            obj_fun = @(x) NEI_value(x, GP_seq, min(y_seq));
            x_best_GSA = particleswarm(obj_fun, dim, lb, ub, ps_options);
        end
        
        y_best_GSA = test_function(x_best_GSA);
        
        design_seq = [design_seq; x_best_GSA];
        y_seq = [y_seq; y_best_GSA];
        y_min(k+1) = min(y_seq);
        TIME_vector(k+1) = toc;
    end
    Matrix_x_best_entropygreed = [design_seq(find(y_seq == min(y_seq)),:), min(y_seq)];
end