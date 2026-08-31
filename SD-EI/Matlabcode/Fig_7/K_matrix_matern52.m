function K = K_matrix_matern52(design, theta)
    n = size(design, 1);
    K = zeros(n);
    for i = 1:n
        for j = 1:n
            r = sqrt(sum(((design(i,:) - design(j,:))./theta).^2));
            K(i,j) = (1 + sqrt(5)*r + (5/3)*r^2) * exp(-sqrt(5)*r);
        end
    end
end

