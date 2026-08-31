function rs = RS_value_matern52(x, design_seq, theta)
    rs = 0;
    for i = 1:size(design_seq, 1)
        r = sqrt(sum(((x - design_seq(i,:))./theta).^2));
        k_value = (1 + sqrt(5)*r + (5/3)*r^2) * exp(-sqrt(5)*r);
        rs = rs + k_value^2;
    end
end

