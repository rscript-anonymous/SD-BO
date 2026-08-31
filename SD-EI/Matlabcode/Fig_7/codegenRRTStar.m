function [path,TreeData] = codegenRRTStar(mapData,startPose,goalPose)
    % Create occupancy grid map
    omap = occupancyMap(mapData);
    
    % Create state space (SE2: position and orientation on 2D plane)
    stateSpace = stateSpaceSE2;
    
    % Set state space bounds consistent with map bounds
    stateSpace.StateBounds = [omap.XWorldLimits; omap.YWorldLimits; [-pi pi]];
    
    % Create state validator for collision checking
    stateValidator = validatorOccupancyMap(stateSpace, 'Map', omap);
    stateValidator.ValidationDistance = 0.01;
    
    % Create RRT* planner
    planner = plannerRRTStar(stateSpace, stateValidator, ...
        'ContinueAfterGoalReached', true, ...
        'MaxIterations', 2500, ...
        'MaxConnectionDistance', 1);
    
    % Perform path planning
    [pathObj, solInfo] = plan(planner, startPose, goalPose);
    
    % Extract path and tree data
    path = pathObj.States;
    TreeData = solInfo.TreeData;
end