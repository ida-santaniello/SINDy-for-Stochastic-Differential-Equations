function Xi = sindyNormalEquations(A, B, lambda, d, max_iter)
% Sequentially thresholded solution of a square normal-equation system
%
%       A * Xi = B,
%
% as produced by the instrumental-variable formulations of the CD and TR
% estimators, i.e. equations (30), (31) and (32) of Section 3.2.
%
% Differently from STLSQ applied to an overdetermined library system, here
% the unknown coefficients and the instruments share the same index set.
% At each iteration the entries of Xi below the threshold are set to zero
% and the system is restricted to the active index set I,
%
%       A(I,I) * Xi(I) = B(I),
%
% which is solved again, for a fixed number of iterations.
%
% Inputs:
%   A        : p x p normal-equation matrix (not necessarily symmetric)
%   B        : p x d right-hand side
%   lambda   : sparsity threshold
%   d        : number of identified components (columns of B)
%   max_iter : number of sparsification iterations
%
% Output:
%   Xi       : p x d sparse coefficient matrix

p = size(A, 1);

if size(A, 2) ~= p
    error('sindyNormalEquations: the matrix A must be square.');
end

if size(B, 1) ~= p
    error('sindyNormalEquations: A and B have inconsistent sizes.');
end

Xi = zeros(p, d);

for ind = 1:d
    Xi(:, ind) = solveRestricted(A, B(:, ind), true(p, 1));
end

for k = 1:max_iter

    small = abs(Xi) < lambda;
    Xi(small) = 0;

    for ind = 1:d

        active = ~small(:, ind);

        if any(active)
            Xi(active, ind) = solveRestricted(A, B(:, ind), active);
        end

    end

end

end


function xi = solveRestricted(A, b, active)
% Solves the system restricted to the active index set, A(I,I)*xi(I) = b(I).

Aa = full(A(active, active));
ba = b(active);

if isempty(Aa)
    xi = [];
    return
end

if ~all(isfinite(Aa(:))) || rcond(Aa) < 1e-12
    xi = pinv(Aa) * ba;
else
    xi = Aa \ ba;
end

end
