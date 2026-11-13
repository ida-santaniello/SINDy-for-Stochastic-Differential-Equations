function [driftTrueCoeff, diffTrueCoeff, missingTrueTerms] = buildTrueCoefficientsSDE(Alpha, Beta, params)
% Constructs the analytical drift and diffusion coefficients of the selected SDE model.
%
% Inputs:
%   Alpha, Beta - Estimated drift and diffusion coefficients
%   params      - Model parameters and polynomial library orders
%
% Outputs:
%   driftTrueCoeff  - Analytical drift coefficients
%   diffTrueCoeff   - Analytical diffusion coefficients
%   missingTrueTerms - Terms not included in the selected libraries

sdeModel = params.sdeModel;
d = params.stateDim;

drift_polyorder = params.drift_polyorder;
diffusion_polyorder = params.diffusion_polyorder;

driftExponents = poolDataExponents(d, drift_polyorder);
diffusionExponents = poolDataExponents(d, diffusion_polyorder);

driftTrueCoeff = zeros(size(Alpha));

diffTrueCoeff = cell(d, 1);

for k = 1:d
    diffTrueCoeff{k} = zeros(size(Beta{k}));
end

missingTrueTerms = strings(0, 1);

switch sdeModel

    case 'Kubo'

        alpha = params.alphaK;
        gamma = params.gammaK;

        idx_x1 = findExponent(driftExponents, [1 0], 'x1 in drift');
        idx_x2 = findExponent(driftExponents, [0 1], 'x2 in drift');

        if ~isempty(idx_x1)
            driftTrueCoeff(idx_x1, 1) = -0.5 * gamma^2;
            driftTrueCoeff(idx_x1, 2) =  alpha;
        end

        if ~isempty(idx_x2)
            driftTrueCoeff(idx_x2, 1) = -alpha;
            driftTrueCoeff(idx_x2, 2) = -0.5 * gamma^2;
        end

        coeff = 0.5 * gamma^2;

        idx_x1_sq = findExponent(diffusionExponents, [2 0], 'x1^2 in diffusion');
        idx_x1x2  = findExponent(diffusionExponents, [1 1], 'x1*x2 in diffusion');
        idx_x2_sq = findExponent(diffusionExponents, [0 2], 'x2^2 in diffusion');

        if ~isempty(idx_x2_sq)
            diffTrueCoeff{1}(idx_x2_sq, 1) = coeff;
        end

        if ~isempty(idx_x1x2)
            diffTrueCoeff{1}(idx_x1x2, 2) = -coeff;
            diffTrueCoeff{2}(idx_x1x2, 1) = -coeff;
        end

        if ~isempty(idx_x1_sq)
            diffTrueCoeff{2}(idx_x1_sq, 2) = coeff;
        end

    case 'SIR'

        beta  = params.beta;
        gamma = params.gamma;
        sigma = params.sigma;

        idx_x2   = findExponent(driftExponents, [0 1 0], 'x2 in drift');
        idx_x1x2 = findExponent(driftExponents, [1 1 0], 'x1*x2 in drift');

        if ~isempty(idx_x2)
            driftTrueCoeff(idx_x2, 2) = -gamma;
            driftTrueCoeff(idx_x2, 3) =  gamma;
        end

        if ~isempty(idx_x1x2)
            driftTrueCoeff(idx_x1x2, 1) = -beta;
            driftTrueCoeff(idx_x1x2, 2) =  beta;
        end

        coeff = 0.5 * sigma^2;

        idx_x1_sq_x2_sq = findExponent(diffusionExponents, [2 2 0], 'x1^2*x2^2 in diffusion');

        if ~isempty(idx_x1_sq_x2_sq)
            diffTrueCoeff{1}(idx_x1_sq_x2_sq, 1) =  coeff;
            diffTrueCoeff{1}(idx_x1_sq_x2_sq, 2) = -coeff;
            diffTrueCoeff{2}(idx_x1_sq_x2_sq, 1) = -coeff;
            diffTrueCoeff{2}(idx_x1_sq_x2_sq, 2) =  coeff;
        end

    otherwise

        error('Unknown SDE model selected.');

end

if ~isempty(missingTrueTerms)
    warning('Some true terms are not contained in the selected polynomial library.');
    disp(missingTrueTerms);
end


    function idx = findExponent(exponents, target, label)
    % Finds the index of a monomial in the polynomial library.
        idx = find(all(exponents == target, 2), 1);

        if isempty(idx)
            missingTrueTerms(end+1, 1) = string(label);
        end

    end

end

function exponents = poolDataExponents(d, polyorder)
% Generates exponent vectors for all monomials up to polyorder.
exponents = zeros(1, d);

for p = 1:polyorder
    exponents = [exponents; degreeExponents(d, p)];
end

end

function E = degreeExponents(d, p)
% Generates exponent vectors for monomials of degree p.
E = [];
counts = zeros(1, d);

recursion(1, 1, counts);

    function recursion(pos, startVar, currentCounts)

        if pos > p
            E = [E; currentCounts];
            return
        end

        for varIdx = startVar:d
            newCounts = currentCounts;
            newCounts(varIdx) = newCounts(varIdx) + 1;
            recursion(pos + 1, varIdx, newCounts);
        end

    end

end