function X = maxent(n_ini, dim, theta, g, T)
% MAXENT Maximum entropy sampling function
% Inputs:
%   n_ini - number of initial samples
%   dim   - dimension
%   theta - parameter (scalar or vector), default 0.1
%   g     - parameter, default 0.01
%   T     - number of iterations, default 100000
% Output:
%   X     - sampling result matrix

    % Set default parameters
    if nargin < 5
        T = 100000;
    end
    if nargin < 4
        g = 0.01;
    end
    if nargin < 3
        theta = 0.1;
    end
    
    % If theta is a scalar, expand to a vector
    if length(theta) == 1
        theta = repmat(theta, 1, dim);
    end
    
    % Initialize X matrix
    X = rand(n_ini, dim);
    
    % Compute initial covariance matrix and log determinant
    K = covar_sep(X, theta, g);
    ldetK = log(det(K));
    
    % Iteration process
    for t = 1:T
        row = randi(n_ini);
        xold = X(row, :);
        X(row, :) = rand(1, dim);
        Kprime = covar_sep(X, theta, g);
        ldetKprime = log(det(Kprime));
        if ldetKprime > ldetK
            ldetK = ldetKprime;
        else
            X(row, :) = xold;
        end
    end
end

function K = covar_sep(X, theta, g)
% COVAR_SEP Separable covariance function (needs to be refined according to your specific implementation)
    [n, m] = size(X);
    K = zeros(n, n);
    for i = 1:n
        for j = 1:n
            dist_sq = sum(((X(i, :) - X(j, :)) ./ theta).^2);
            K(i, j) = exp(-0.5 * dist_sq);
        end
    end
    K = K + g * eye(n);
end