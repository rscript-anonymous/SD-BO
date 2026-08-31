function lcb = LCB_value(x, gp, kappa)
    [mu, sigma] = predict(gp, x);
    lcb = mu - kappa * sigma;
end