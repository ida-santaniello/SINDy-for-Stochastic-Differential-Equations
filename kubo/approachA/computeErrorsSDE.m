
function errors = computeErrorsSDE(Alpha, Beta, driftTrueCoeff, diffTrueCoeff)
% Compute absolute errors on the active coefficients of the analytical SDE model.
%
% Inputs:
%   Alpha, Beta                   - Identified drift and diffusion coefficients
%   driftTrueCoeff, diffTrueCoeff - Analytical coefficients
%
% Output:
%   errors - Structure containing errors on the true active coefficients

d = numel(Beta);
errors = struct();

% Compute errors on the active drift coefficients
idxAlphaTrue = driftTrueCoeff ~= 0;

[rowAlpha, colAlpha] = find(idxAlphaTrue);

errors.trueActiveDrift_indices = [rowAlpha, colAlpha];
errors.trueActiveDrift_trueValues = driftTrueCoeff(idxAlphaTrue);
errors.trueActiveDrift_identifiedValues = Alpha(idxAlphaTrue);

errors.trueActiveDrift_absErrors = abs(Alpha(idxAlphaTrue) - driftTrueCoeff(idxAlphaTrue));

% Compute errors on the active diffusion coefficients
errors.trueActiveDiffusion_indices = cell(d, 1);
errors.trueActiveDiffusion_trueValues = cell(d, 1);
errors.trueActiveDiffusion_identifiedValues = cell(d, 1);
errors.trueActiveDiffusion_absErrors = cell(d, 1);

for k = 1:d

    idxBetaTrue = diffTrueCoeff{k} ~= 0;

    [rowBeta, colBeta] = find(idxBetaTrue);

    errors.trueActiveDiffusion_indices{k} = [rowBeta, colBeta];
    errors.trueActiveDiffusion_trueValues{k} = diffTrueCoeff{k}(idxBetaTrue);
    errors.trueActiveDiffusion_identifiedValues{k} = Beta{k}(idxBetaTrue);

    errors.trueActiveDiffusion_absErrors{k} = abs(Beta{k}(idxBetaTrue) - diffTrueCoeff{k}(idxBetaTrue));

end

end
