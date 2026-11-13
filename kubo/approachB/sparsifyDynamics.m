function Xi = sparsifyDynamics(Theta, F, lambda, d, max_iter)
% Sequential thresholded least squares for SINDy.
%
% Inputs:
%   Theta    : library matrix
%   F        : target matrix
%   lambda   : sparsity threshold
%   d        : number of output components
%   max_iter : maximum number of sparsification iterations
%
% Output:
%   Xi       : sparse coefficient matrix

Xi = Theta \ F;

for k = 1:max_iter

    small = abs(Xi) < lambda;
    Xi(small) = 0;

    for ind = 1:d

        big = ~small(:, ind);

        if any(big)
            Xi(big, ind) = Theta(:, big) \ F(:, ind);
        end

    end
end

end