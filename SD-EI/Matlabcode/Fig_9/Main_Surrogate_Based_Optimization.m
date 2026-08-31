% Experiment parameter settings
clear all;
warning('off', 'all'); 

% ==============  1.Parameter settings ================
a = 100;                  % Number of independent experiments
dim = 6;                  % Dimension
n_ini = 10 * dim;         % Number of initial experiments
m = 200;                  % Number of sequential experiments
epoch = 20;               % Number of warm starts
prob_fixed_greedy = 0.1;  % Extra exploration probability for Greedy-EGO algorithm
lrmax = 0.2;              % Upper bound of cosine annealing probability
lrmin = 0;                % Lower bound of cosine annealing probability


% Generate seeds
rng('shuffle', 'twister');          
current_rng = rng;                  
master_seed = current_rng.Seed;     
rng(master_seed, 'twister');        
seeds = randi([0, 2^32-1], a, 1);  

% Basic antenna parameter settings
fc = 144.5e6;
wirediameter = 12e-3;
c = physconst("lightspeed");
lambda = c/fc;
Z0 = 50;
BW = 0.015*fc;
fmin = fc - 2*(BW);
fmax = fc + 2*(BW);
Nf = 101;
freq = linspace(fmin,fmax,Nf);

% Generate initial antenna design
d = dipole;
d.Length = 0.982.*(lambda/2);
d.Width = cylinder2strip(wirediameter/2);
d.Tilt = 90;
d.TiltAxis = "Y";

Numdirs = 4;
refLength = 0.25; 
dirLength = [0.940 0.910 0.850 0.830]; 
refSpacing = 0.35;
dirSpacing = [0.15 0.2 0.3 0.3 ];
initialdesign = [refLength refSpacing dirSpacing].*lambda;
yagidesign = yagiUda;
yagidesign.Exciter = d;
yagidesign.NumDirectors = Numdirs;
yagidesign.ReflectorLength = refLength; 
yagidesign.DirectorLength = dirLength; 
yagidesign.ReflectorSpacing = refSpacing*lambda;
yagidesign.DirectorSpacing = dirSpacing*lambda;

refLengthBounds = [0.1; 0.6];
dirLengthBounds = [0.3 0.3 0.3 0.3; 0.7 0.7 0.7 0.7];
refSpacingBounds = [0.25; 0.65];
dirSpacingBounds = [0.01 0.1 0.1 0.1; 0.2 0.25 0.35 0.35];
exciterLengthBounds = [0.45; 0.6];
exciterSpacingBounds = [0.004; 0.008];
lb = [refLengthBounds(1) refSpacingBounds(1) dirSpacingBounds(1,:)].*lambda;
ub = [refLengthBounds(2) refSpacingBounds(2) dirSpacingBounds(2,:)].*lambda;
parameterBounds.LB = lb;
parameterBounds.UB = ub;
ang = [0 0; 90 -90]; % azimuth,elevation angles for main lobe and back lobe [az;el]

% Antenna design parameters
designparams.Antenna = yagidesign;
designparams.Bounds = parameterBounds;

% Analysis parameters
analysisparams.CenterFrequency = fc;
analysisparams.Bandwidth = BW;
analysisparams.ReferenceImpedance = Z0;
analysisparams.MainLobeDirection = ang(:,1);
analysisparams.BackLobeDirection = ang(:,2);

% Set constraints
constraints.S11min = -15;
constraints.Gmin = 10;
constraints.Gdeviation = 0.1;
constraints.FBmin = 20;
constraints.Penalty = 50;

% Define test function
test_function = @(x) yagi_objective_function_surrogate(yagidesign, x, fc, BW, ang, Z0, constraints);




% ========== 2. Create batch jobs ==========
fprintf('Starting to create batch jobs...\n');
jobs = cell(1, a);
results = cell(1, a);


for j = 1:a
    fprintf('Creating job %d/%d...\n', j, a);
    
    % Prepare job input data
    job_data.j = j;
    job_data.seed = seeds(j);         
    job_data.dim = dim;
    job_data.n_ini = n_ini;
    job_data.m = m;
    job_data.epoch = epoch;
    job_data.prob_fixed_greedy = prob_fixed_greedy;
    job_data.lrmax = lrmax;
    job_data.lrmin = lrmin;
    job_data.lb = lb;
    job_data.ub = ub;
    job_data.yagidesign = yagidesign;
    job_data.fc = fc;
    job_data.BW = BW;
    job_data.ang = ang;
    job_data.Z0 = Z0;
    job_data.constraints = constraints;
    
    % Create batch job
    jobs{j} = batch(@run_single_experiment, 1, {job_data}, ...
        'Pool', 1, ...
        'CurrentFolder', '.', ...
        'AttachedFiles', {'yagi_objective_function_surrogate.m','cosine_annealing_warm_restarts.m','maxent.m',...
                          'EI_value.m','EN_value_matern52.m','LCB_value.m','K_matrix_matern52.m','NEI_value.m','RS_value_matern52.m',...
                          'EI_method.m','ELG_method.m','greed_method.m','RLG_method.m','AELG_method.m',}, ...
        'AutoAddClientPath', false);
end

% ========== 3. Wait for all jobs to finish and collect results ==========
fprintf('Waiting for jobs to finish...\n');

% Preallocate result matrices
Matrix_y_min_EI = NaN(m, a);
Matrix_x_best_EI = NaN(a, dim+1);
Matrix_y_TIME_EI = NaN(m, a);
Matrix_y_min_greed = NaN(m, a);
Matrix_x_best_greed = NaN(a, dim+1);
Matrix_y_TIME_greed = NaN(m, a);
Matrix_y_min_entropygreed = NaN(m, a);
Matrix_x_best_entropygreed = NaN(a, dim+1);
Matrix_y_TIME_entropygreed = NaN(m, a);
Matrix_y_min_RS = NaN(m, a);
Matrix_x_best_RS = NaN(a, dim+1);
Matrix_y_TIME_RS = NaN(m, a);
Matrix_y_min_entropygreed_impove = NaN(m, a);
Matrix_x_best_entropygreed_impove = NaN(a, dim+1);
Matrix_y_TIME_entropygreed_impove = NaN(m, a);
EI_history_AELG = NaN(m, a);
explore_flag_AELG = false(m, a);   
% Collect results
for j = 1:a
    fprintf('Collecting result for job %d/%d...\n', j, a);
    wait(jobs{j});
    
    try
        results{j} = fetchOutputs(jobs{j});
        single_result = results{j}{1};
        
        Matrix_y_min_EI(:,j) = single_result.Matrix_y_min_EI;
        Matrix_x_best_EI(j,:) = single_result.Matrix_x_best_EI;
        Matrix_y_TIME_EI(:,j) = single_result.Matrix_y_TIME_EI;
        
        Matrix_y_min_greed(:,j) = single_result.Matrix_y_min_greed;
        Matrix_x_best_greed(j,:) = single_result.Matrix_x_best_greed;
        Matrix_y_TIME_greed(:,j) = single_result.Matrix_y_TIME_greed;
        
        Matrix_y_min_entropygreed(:,j) = single_result.Matrix_y_min_entropygreed;
        Matrix_x_best_entropygreed(j,:) = single_result.Matrix_x_best_entropygreed;
        Matrix_y_TIME_entropygreed(:,j) = single_result.Matrix_y_TIME_entropygreed;
        
        Matrix_y_min_RS(:,j) = single_result.Matrix_y_min_RS;
        Matrix_x_best_RS(j,:) = single_result.Matrix_x_best_RS;
        Matrix_y_TIME_RS(:,j) = single_result.Matrix_y_TIME_RS;
        
        Matrix_y_min_entropygreed_impove(:,j) = single_result.Matrix_y_min_entropygreed_impove;
        Matrix_x_best_entropygreed_impove(j,:) = single_result.Matrix_x_best_entropygreed_impove;
        Matrix_y_TIME_entropygreed_impove(:,j) = single_result.Matrix_y_TIME_entropygreed_impove;
        EI_history_AELG(:,j) = single_result.EI_history_AELG;
        explore_flag_AELG(:,j) = single_result.explore_flag_AELG;
        fprintf('Job %d completed\n', j);
    catch ME
        fprintf('Job %d error: %s\n', j, ME.message);
    end
    
    delete(jobs{j});
end


fprintf('All jobs completed! Results saved, including seed information.\n');

% ==========  Subfunction definition ==========
function result = run_single_experiment(job_data)
    % Unpack data
    j = job_data.j;
    seed = job_data.seed;         
    dim = job_data.dim;
    n_ini = job_data.n_ini;
    m = job_data.m;
    epoch = job_data.epoch;
    prob_fixed_greedy = job_data.prob_fixed_greedy;
    lrmax = job_data.lrmax;
    lrmin = job_data.lrmin;
    lb = job_data.lb;
    ub = job_data.ub;
    yagidesign = job_data.yagidesign;
    fc = job_data.fc;
    BW = job_data.BW;
    ang = job_data.ang;
    Z0 = job_data.Z0;
    constraints = job_data.constraints;
    
    
    
    rng(seed, 'twister');   % Set random seed for this job

    Matrix_y_min_EI_single = NaN(m, 1);
    Matrix_x_best_EI_single = NaN(1, dim+1);
    Matrix_y_TIME_EI_single = NaN(m, 1);
    Matrix_y_min_greed_single = NaN(m, 1);
    Matrix_x_best_greed_single = NaN(1, dim+1);
    Matrix_y_TIME_greed_single = NaN(m, 1);
    Matrix_y_min_entropygreed_single = NaN(m, 1);
    Matrix_x_best_entropygreed_single = NaN(1, dim+1);
    Matrix_y_TIME_entropygreed_single = NaN(m, 1);
    Matrix_y_min_RS_single = NaN(m, 1);
    Matrix_x_best_RS_single = NaN(1, dim+1);
    Matrix_y_TIME_RS_single = NaN(m, 1);
    Matrix_y_min_entropygreed_impove_single = NaN(m, 1);
    Matrix_x_best_entropygreed_impove_single = NaN(1, dim+1);
    Matrix_y_TIME_entropygreed_impove_single = NaN(m, 1);
    EI_history_AELG_single = NaN(m, 1);
    explore_flag_AELG_single = false(m, 1);

    % Generate initial design
    theta = 0.1;
    g = 0.01;
    T = 50000;
    design_ini = maxent(n_ini, dim, theta, g, T);
    for i = 1:dim
        design_ini(:, i) = lb(i) + design_ini(:, i) * (ub(i) - lb(i));
    end
    y_ini = arrayfun(@(i) yagi_objective_function_surrogate(yagidesign, design_ini(i,:), fc, BW, ang, Z0, constraints), 1:n_ini)';
    
    % Comparison of five optimization methods
    % EI methods
    rng(seed, 'twister');
    [Matrix_y_min_EI_single, Matrix_y_TIME_EI_single, Matrix_x_best_EI_single] = ...
        EI_method(design_ini, y_ini, m, dim, lb, ub, yagidesign, fc, BW, ang, Z0, constraints);
    
    
    % Greed methods
    rng(seed, 'twister');
    [Matrix_y_min_greed_single, Matrix_y_TIME_greed_single, Matrix_x_best_greed_single] = ...
        greed_method(design_ini, y_ini, m, dim, lb, ub, prob_fixed_greedy, yagidesign, fc, BW, ang, Z0, constraints);
    
    % ELG methods
    rng(seed, 'twister');
    [Matrix_y_min_entropygreed_single, Matrix_y_TIME_entropygreed_single, Matrix_x_best_entropygreed_single] = ...
        ELG_method(design_ini, y_ini, m, dim, lb, ub, lrmax, lrmin, epoch, yagidesign, fc, BW, ang, Z0, constraints);
    
    % RLG methods
    rng(seed, 'twister');
    [Matrix_y_min_RS_single, Matrix_y_TIME_RS_single, Matrix_x_best_RS_single] = ...
        RLG_method(design_ini, y_ini, m, dim, lb, ub, lrmax, lrmin, epoch, yagidesign, fc, BW, ang, Z0, constraints);
    
    %AELG methods
    rng(seed, 'twister');
    [Matrix_y_min_entropygreed_impove_single, Matrix_y_TIME_entropygreed_impove_single, ...
     EI_history_AELG_single, explore_flag_AELG_single, Matrix_x_best_entropygreed_impove_single] = ...
        AELG_method(design_ini, y_ini, m, dim, lb, ub, yagidesign, fc, BW, ang, Z0, constraints);
    


    % Pack results
    result = struct();
    result.Matrix_y_min_EI = Matrix_y_min_EI_single;
    result.Matrix_x_best_EI = Matrix_x_best_EI_single;
    result.Matrix_y_TIME_EI = Matrix_y_TIME_EI_single;
    
    result.Matrix_y_min_greed = Matrix_y_min_greed_single;
    result.Matrix_x_best_greed = Matrix_x_best_greed_single;
    result.Matrix_y_TIME_greed = Matrix_y_TIME_greed_single;
    
    result.Matrix_y_min_entropygreed = Matrix_y_min_entropygreed_single;
    result.Matrix_x_best_entropygreed = Matrix_x_best_entropygreed_single;
    result.Matrix_y_TIME_entropygreed = Matrix_y_TIME_entropygreed_single;
    
    result.Matrix_y_min_RS = Matrix_y_min_RS_single;
    result.Matrix_x_best_RS = Matrix_x_best_RS_single;
    result.Matrix_y_TIME_RS = Matrix_y_TIME_RS_single;
    
    result.Matrix_y_min_entropygreed_impove = Matrix_y_min_entropygreed_impove_single;
    result.Matrix_x_best_entropygreed_impove = Matrix_x_best_entropygreed_impove_single;
    result.Matrix_y_TIME_entropygreed_impove = Matrix_y_TIME_entropygreed_impove_single;
    result.EI_history_AELG = EI_history_AELG_single;
    result.explore_flag_AELG = explore_flag_AELG_single;

    fprintf('Experiment %d completed\n', j);
end


%===============  4.Visualization  ==================
% Draw BFOV
Mean_y_min_EI = mean(Matrix_y_min_EI, 2);
Mean_y_min_greed = mean(Matrix_y_min_greed, 2);
Mean_y_min_entropygreed = mean(Matrix_y_min_entropygreed, 2);
Mean_y_min_entropygreed_impove = mean(Matrix_y_min_entropygreed_impove, 2);
Mean_y_min_RS = mean(Matrix_y_min_RS, 2);

figure;
color1 = [0.1725, 0.2431, 0.3137];   
color2 = [0.1529, 0.6824, 0.3765];   
color3 = [0.9059, 0.2980, 0.2353];   

plot(1:m, Mean_y_min_EI, 'Color', color1, 'LineStyle', '-', 'LineWidth', 2, 'MarkerSize', 3);
hold on;
plot(1:m, Mean_y_min_greed, 'Color', color2, 'LineStyle', '-', 'LineWidth', 2, 'MarkerSize', 3);
plot(1:m, Mean_y_min_entropygreed, 'Color', color3, 'LineStyle', '-.', 'LineWidth', 2, 'MarkerSize', 3);
plot(1:m, Mean_y_min_RS, 'Color', color3, 'LineStyle', ':', 'LineWidth', 2, 'MarkerSize', 3);
plot(1:m, Mean_y_min_entropygreed_impove, 'Color', color3, 'LineStyle', '-', 'LineWidth', 2, 'MarkerSize', 3);
hold off;
title('Average Progress');
xlabel('Number of Function Evaluations');
ylabel('Average BFOV');
legend('EGO', 'Greedy-EGO', 'ELG-EGO', 'RLG-EGO', 'AELG-EGO', 'Location', 'best');
grid on;



% Draw boxplot
y_EI            = Matrix_y_min_EI(end, :);
y_greed         = Matrix_y_min_greed(end, :);
y_entropygreed  = Matrix_y_min_entropygreed(end, :);
y_entropy_imp   = Matrix_y_min_entropygreed_impove(end, :);
y_RS            = Matrix_y_min_RS(end, :);

data = [y_EI(:), y_greed(:), y_entropygreed(:), y_entropy_imp(:), y_RS(:)];
group_labels = {'EGO', 'Greedy-EGO', 'ELG-EGO', 'AELG-EGO', 'RLG-EGO'};

color1 = [0.1725, 0.2431, 0.3137];
color2 = [0.1529, 0.6824, 0.3765];
color3 = [0.9059, 0.2980, 0.2353];
boxColors = [color1; color2; color3; color3; color3];

figure;
h = boxplot(data, 'Labels', group_labels, 'Colors', boxColors, 'Whisker', 1.5, 'Symbol', '');
ylim([-8 58])
boxLines = findobj(gca, 'Tag', 'Box');
set(boxLines, 'LineWidth', 2);
medianLines = findobj(gca, 'Tag', 'Median');
set(medianLines, 'LineWidth', 2);
medians = median(data, 1);
for i = 1:length(medians)
    text(i, medians(i), sprintf('%.2f', medians(i)), ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'FontSize', 8, 'Color', 'k');
end
title('Final Evaluation Performance Comparison (Best Value)');
ylabel('Average BFOV');
grid on;