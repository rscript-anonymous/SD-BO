function nei = NEI_value(x, model, y_best)
    nei = -EI_value(x, model, y_best);
end
