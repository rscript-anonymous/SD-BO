function performance = evaluate_rrt_star_params(params, test_maps, test_scenarios)
    % Evaluate RRT* parameter performance across multiple test scenarios
    % params: [MaxIterations, MaxConnectionDistance, GoalBias]
    total_performance = 0;
    num_runs = 10;
    num_scenarios = length(test_scenarios);
    
    for i = 1:num_scenarios
        scenario = test_scenarios{i};
        map_data = occupancyMatrix(test_maps{i});
        run_performances = zeros(1, num_runs);
        for run = 1:num_runs
            try
                % Run RRT* algorithm
                [path, tree_data, success, computation_time, path_length] = ...
                    run_rrt_star_with_params(map_data, scenario.start, scenario.goal, params);
            
                if success
                    % Calculate performance metric (lower is better)
                    % Combine path length, computation time, and search efficiency
                    path_quality = path_length;
                    time_penalty = computation_time; 
                    exploration_efficiency = size(tree_data, 1) / params(1); 
                
                    scenario_performance = 0.4 * path_quality + 0.4 * time_penalty + 0.2 * exploration_efficiency;
                else
                    % Planning failed, apply a large penalty
                    scenario_performance = 1000 + computation_time;
                end
            catch
                % Algorithm error, apply a large penalty
                scenario_performance = 1000;
            end
        run_performances(run) = scenario_performance;   
        end
        scenario_avg = mean(run_performances);
        total_performance = total_performance + scenario_avg;
    end
    performance = total_performance / num_scenarios;
end