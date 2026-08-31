function lcb = LCB_value(x, gp_model, kappa)
    % Compute the lower confidence bound at point x
    [mu, sigma] = predict(gp_model, x);
    lcb = mu - kappa * sigma;
end