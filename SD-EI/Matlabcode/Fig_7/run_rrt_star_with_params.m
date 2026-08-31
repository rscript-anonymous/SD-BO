function [path, tree_data, success, computation_time, path_length] = run_rrt_star_with_params(map_data, start_pose, goal_pose, params)
    % Run RRT* algorithm with given parameters
    
    max_iterations = round(params(1)); % Ensure number of iterations is integer
    max_connection_distance = params(2);
    goal_bias = params(3);
    
    % Create occupancy grid map
    omap = occupancyMap(map_data);
    
    % Create state space
    state_space = stateSpaceSE2;
    state_space.StateBounds = [omap.XWorldLimits; omap.YWorldLimits; [-pi, pi]];
    
    % Create state validator
    state_validator = validatorOccupancyMap(state_space, 'Map', omap);
    state_validator.ValidationDistance = 0.01;
    
    % Create RRT* planner
    planner = plannerRRTStar(state_space, state_validator, ...
        'ContinueAfterGoalReached', true, ...
        'MaxIterations', max_iterations, ...
        'MaxConnectionDistance', max_connection_distance, ...
        'GoalBias', goal_bias);
    
    % Perform path planning
    tic;
    try
        [path_obj, sol_info] = plan(planner, start_pose, goal_pose);
        computation_time = toc;
        
        if ~isempty(path_obj.States)
            path = path_obj.States;
            tree_data = sol_info.TreeData;
            success = true;
            
            if size(path, 1) > 1
                diff_path = diff(path(:, 1:2));
                path_length = sum(sqrt(sum(diff_path.^2, 2)));
            else
                path_length = 0;
            end
        else
            path = [];
            tree_data = [];
            success = false;
            path_length = inf;
        end
        
    catch
        computation_time = toc;
        path = [];
        tree_data = [];
        success = false;
        path_length = inf;
    end
end
