function ei = EI_value(x, model, y_best)
    [mu, sigma] = predict(model, x);
    imp = y_best - mu;
    ei = imp * normcdf(imp/sigma) + sigma * normpdf(imp/sigma);
end

