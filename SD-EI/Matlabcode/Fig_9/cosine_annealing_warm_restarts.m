function lr = cosine_annealing_warm_restarts(step, lr_max, lr_min, T_0, T_mult)
% step: current step number, lr_max: maximum annealing value, lr_min: minimum annealing value, T_0: single cycle length, T_mult: cycle growth factor (choose 1 if desired)
    start_step = 0;
    current_T = T_0;
    cycle_index = 0;
    
    while start_step <= step
        if step < start_step + current_T
            steps_in_cycle = step - start_step;
            cos_value = cos(pi * steps_in_cycle / current_T);
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos_value);
            return;
        end
        
        start_step = start_step + current_T;
        cycle_index = cycle_index + 1;
        current_T = T_0 * (T_mult)^cycle_index;
    end
    lr = lr_min;
end