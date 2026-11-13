function [Xi, rankA] = sindyNormalEquations(A, B, lambda, d, max_iter)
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
% Every restricted system is solved after a two-sided equilibration of
% A(I,I) and by a rank-revealing QR factorization.  When the library is
% rank deficient the basic solution is returned, i.e. the solution
% supported on the leading independent columns selected by the pivoting,
% consistently with the behaviour of the backslash operator used by
% stochasticsindy for the KM and FD estimators.  Equilibration matters
% because forming the normal equations squares the condition number of
% the library.
%
% Inputs:
%   A        : p x p normal-equation matrix (not necessarily symmetric)
%   B        : p x d right-hand side
%   lambda   : sparsity threshold
%   d        : number of identified components (columns of B)
%   max_iter : number of sparsification iterations
%
% Outputs:
%   Xi       : p x d sparse coefficient matrix
%   rankA    : numerical rank of A.  A value smaller than p means that the
%              library is degenerate on the data, so the identified
%              coefficients are only one of several equivalent
%              representations of the same function.

p = size(A, 1);

if size(A, 2) ~= p
    error('sindyNormalEquations: the matrix A must be square.');
end

if size(B, 1) ~= p
    error('sindyNormalEquations: A and B have inconsistent sizes.');
end

Xi = zeros(p, d);
rankA = p;

for ind = 1:d
    [Xi(:, ind), rankA] = solveRestricted(A, B(:, ind), true(p, 1));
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


function [xi, rankAa] = solveRestricted(A, b, active)
% Solves the system restricted to the active index set, A(I,I)*xi(I) = b(I),
% after two-sided equilibration and by rank-revealing QR.

Aa = full(A(active, active));
ba = b(active);

n = size(Aa, 1);

if n == 0
    xi = [];
    rankAa = 0;
    return
end

if ~all(isfinite(Aa(:))) || ~all(isfinite(ba))
    xi = zeros(n, 1);
    rankAa = 0;
    return
end

% Two-sided equilibration: As = Rs^-1 * Aa * Cs^-1, bs = Rs^-1 * ba,
% so that Aa*xi = ba becomes As*(Cs*xi) = bs.

rs = max(abs(Aa), [], 2);
rs(rs == 0) = 1;

As = Aa ./ rs;
bs = ba ./ rs;

cs = max(abs(As), [], 1);
cs(cs == 0) = 1;

As = As ./ cs;

% Rank-revealing QR with column pivoting: As*Pm = Q*Rq

[Q, Rq, Pm] = qr(As);

diagR = abs(diag(Rq));

if isempty(diagR) || diagR(1) == 0
    xi = zeros(n, 1);
    rankAa = 0;
    return
end

tol = n * eps * diagR(1);

rankAa = sum(diagR > tol);

% Basic solution supported on the leading rankAa pivoted columns

z = zeros(n, 1);

rhs = Q(:, 1:rankAa)' * bs;

z(1:rankAa) = Rq(1:rankAa, 1:rankAa) \ rhs;

y = Pm * z;

xi = y ./ cs(:);

end
