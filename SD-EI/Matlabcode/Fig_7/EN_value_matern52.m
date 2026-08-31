function en = EN_value_matern52(x, design_seq, K, theta)
    n_points = size(design_seq, 1);
    k_vector = zeros(n_points, 1);
    for i = 1:n_points
        r = sqrt(sum(((x - design_seq(i,:))./theta).^2));
        k_vector(i) = (1 + sqrt(5)*r + (5/3)*r^2) * exp(-sqrt(5)*r);
    end
    en = k_vector' * (K \ k_vector);
end

